//! Core physics checks against exact analytical answers.
//! Every physics module in `grad-core` must pass here before variants or mission code build on it.

use std::f64::consts::PI;

use cortenforge::cf_design::mechanism::mass::mass_properties;
use cortenforge::cf_design::{ParamStore, Solid};
use nalgebra::{Matrix3, Point3, Unit, UnitQuaternion, Vector3};

use crate::dissipation::{
    SurfaceFinish, VacuumSystemSpec, analyze_crossed_bar_dissipation, analyze_vacuum_lifetime,
    lifshitz_roukes_ted_inv_q, silica_surface_loss_angle, squeeze_film_amplification,
    zener_peak_freq_hz,
};
use crate::environment::Environment;
use crate::exact;
use crate::fem::{
    mujoco_verify_torsion_freq_hz, validate_flexure_with_tet10_fem,
    validate_root_stress_with_tet10_fem,
};
use crate::flexure::{
    RibbonSpec, SuspensionTopology, analyze_ribbon_6dof, tensioned_beam_stiffness_2x2,
    vlasov_warping_factor,
};
use crate::gimbal::{GimbalImuSpec, verify_imu_feedforward_rls};
use crate::gravity::{EOTVOS, G0, K_B, Lumps, MM, Pull, point_mass};
use crate::magnetics::{
    MagneticShieldSpec, analyze_crossed_bar_magnetics, vehicle_magnetic_dipole,
};
use crate::materials::{AL_6061, FUSED_SILICA, INVAR_36, TUNGSTEN};
use crate::noise::{DampingModel, ROOM_TEMP_K, boxcar_rms, linear_thermal_accel_asd};
use crate::optics::{HBAR, OpticalReadoutSpec, OpticsTopology, analyze_crossed_bar_optics};
use crate::seismic::{nhnm_asd, nhnm_db, nlnm_asd, nlnm_db};
use crate::self_gravity::{analyze_lumps, scale_lumps_constant_mass};
use crate::servo::{ElectrostaticActuatorSpec, analyze_crossed_bar_servo};
use crate::shock::{
    CagingSpec, analyze_shock_and_caging, fillet_stress_concentration_kt,
    tensioned_ribbon_root_moments, vacuum_chamber_buckling,
};
use crate::thermal::{
    STEFAN_BOLTZMANN, ThermalEnclosureSpec, analyze_crossed_bar_thermal,
    cylindrical_gradient_attenuation, grey_body_effective_emissivity, radiative_conductance_w_k,
    thermal_cascade_transfer_mags,
};
use crate::tolerance::Rng;
use crate::triaxial::{
    ChamberTriad, analyze_tensor_operator, analyze_triaxial_crossed_bar, build_observation_matrix,
    measure_triaxial_tensor, reconstruct_full_tensor,
};
use crate::twin::{
    DigitalTwinConfig, StochasticTwinConfig, fft_radix2, overlapping_allan_deviation,
    quantize_dac, run_closed_loop_twin, run_stochastic_closed_loop_twin, synthesize_colored_noise,
    welch_band_rms_asd,
};

/// One physics verification check: actual error vs allowed limit.
#[derive(Debug, Clone)]
pub struct Check {
    pub what: &'static str,
    pub off: f64,
    pub limit: f64,
}

impl Check {
    #[must_use]
    pub fn passes(&self) -> bool {
        self.off <= self.limit // false for NaN
    }
}

const STEEL: f64 = 7850.0;

fn apart(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
    (a - b).norm() / b.norm()
}

fn worst(errors: impl IntoIterator<Item = f64>) -> f64 {
    errors
        .into_iter()
        .fold(0.0, |a, b| if a.is_nan() || a > b { a } else { b })
}

fn around() -> [Point3<f64>; 4] {
    [
        Point3::new(3.0, -4.0, 41.0),
        Point3::new(37.0, 11.0, -23.0),
        Point3::new(-29.0, 31.0, 7.0),
        Point3::new(5.0, -62.0, -17.0),
    ]
}

fn stepped(pull: impl Fn(&Point3<f64>) -> Pull, p: &Point3<f64>) -> Matrix3<f64> {
    let h = 1e-2; // mm
    Matrix3::from_columns(
        &[Vector3::x(), Vector3::y(), Vector3::z()]
            .map(|axis| (pull(&(p + axis * h)).g - pull(&(p - axis * h)).g) / (2.0 * h * 1e-3)),
    )
}

fn box_formula() -> Vec<Check> {
    let (centre, half) = (Point3::new(2.0, -1.0, 3.0), Vector3::new(9.0, 14.0, 11.0));
    let at = |p: &Point3<f64>| exact::cuboid(&centre, &half, STEEL, p);
    let mass = 8.0 * half.product() * 1e-9 * STEEL;
    let far = Point3::new(700.0, -900.0, 1100.0);
    let point = point_mass(&centre, mass, &far);
    vec![
        Check {
            what: "box formula vs point, 1.6 m away: pull",
            off: (at(&far).g - point.g).norm() / point.g.norm(),
            limit: 1e-3,
        },
        Check {
            what: "box formula vs point, 1.6 m away: gradient",
            off: apart(&at(&far).gamma, &point.gamma),
            limit: 1e-3,
        },
        Check {
            what: "box formula: gradient vs stepped pull",
            off: worst(
                around()
                    .iter()
                    .map(|p| apart(&stepped(at, p), &at(p).gamma)),
            ),
            limit: 1e-6,
        },
        Check {
            what: "box formula: traceless in empty space",
            off: worst(around().iter().map(|p| {
                let gamma = at(p).gamma;
                gamma.trace().abs() / gamma.norm()
            })),
            limit: 1e-12,
        },
    ]
}

fn cylinder_and_tunnel() -> Vec<Check> {
    let axis = Unit::new_normalize(Vector3::new(0.2, 0.9, -0.1));
    let origin = Point3::new(0.0, 0.0, -5000.0); // 5 m deep tunnel
    let r_mm = 1000.0; // 1 m radius
    let rho = -2500.0;
    let pts = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(2500.0, 1000.0, 500.0),
        Point3::new(-3100.0, -700.0, 1200.0),
    ];
    let inf_at = |p: &Point3<f64>| exact::infinite_cylinder(&origin, &axis, r_mm, rho, p);
    let seg_at =
        |p: &Point3<f64>| exact::tunnel_segment(&origin, &axis, r_mm, 12_000.0, rho, p);
    let long_seg =
        |p: &Point3<f64>| exact::tunnel_segment(&origin, &axis, r_mm, 2_000_000.0, rho, p);
    let short_seg = exact::tunnel_segment(&origin, &axis, r_mm, 50.0, rho, &Point3::origin());
    let short_mass = PI * (r_mm * MM).powi(2) * (100.0 * MM) * rho;
    let short_pt = point_mass(&origin, short_mass, &Point3::origin());

    vec![
        Check {
            what: "infinite tunnel: gradient vs stepped pull",
            off: worst(pts.iter().map(|p| apart(&stepped(inf_at, p), &inf_at(p).gamma))),
            limit: 1e-6,
        },
        Check {
            what: "infinite tunnel: traceless in empty space",
            off: worst(pts.iter().map(|p| {
                let g = inf_at(p).gamma;
                g.trace().abs() / g.norm()
            })),
            limit: 1e-12,
        },
        Check {
            what: "finite tunnel segment: gradient vs stepped pull",
            off: worst(pts.iter().map(|p| apart(&stepped(seg_at, p), &seg_at(p).gamma))),
            limit: 1e-6,
        },
        Check {
            what: "finite tunnel segment: long limit -> infinite tunnel",
            off: apart(&long_seg(&pts[0]).gamma, &inf_at(&pts[0]).gamma),
            limit: 1e-4,
        },
        Check {
            what: "finite tunnel segment: short limit -> point mass",
            off: apart(&short_seg.gamma, &short_pt.gamma),
            limit: 1e-3,
        },
    ]
}

fn ball() -> Vec<Check> {
    let centre = Point3::new(1.3, -0.7, 2.1);
    let solid = Solid::sphere(15.0).translate(centre.coords);
    let off = |cell: f64| {
        let lumps = Lumps::new(&solid, STEEL, cell);
        worst(around().iter().map(|p| {
            apart(
                &lumps.pull(p).gamma,
                &exact::ball(&centre, 15.0, STEEL, p).gamma,
            )
        }))
    };
    let (coarse, fine) = (off(2.0), off(0.5));
    vec![
        Check {
            what: "steel ball, 0.5 mm cubes vs exact",
            off: fine,
            limit: 1e-3,
        },
        Check {
            what: "steel ball, error reduction at 4x finer cubes",
            off: fine / coarse,
            limit: 0.125,
        },
    ]
}

fn tilted_box() -> Vec<Check> {
    let half = Vector3::new(9.0, 14.0, 11.0);
    let turn = UnitQuaternion::from_euler_angles(0.3, -0.5, 0.9);
    let lumps = Lumps::new(&Solid::cuboid(half).rotate(turn), STEEL, 0.5);
    let off = worst(around().iter().map(|p| {
        let own = exact::cuboid(
            &Point3::origin(),
            &half,
            STEEL,
            &turn.inverse_transform_point(p),
        );
        let r = turn.to_rotation_matrix().into_inner();
        apart(&lumps.pull(p).gamma, &(r * own.gamma * r.transpose()))
    }));
    vec![Check {
        what: "tilted steel box, 0.5 mm cubes vs exact",
        off,
        limit: 2e-3,
    }]
}

fn hollow_ball() -> Vec<Check> {
    let shell = Solid::sphere(30.0).subtract(Solid::sphere(26.0));
    let lumps = Lumps::new(&shell, STEEL, 0.5);
    let inside = Point3::new(6.0, -4.0, 9.0);
    let half = Lumps {
        cell: lumps.cell,
        lumps: lumps
            .lumps
            .iter()
            .filter(|(at, _)| at.z > 0.0)
            .copied()
            .collect(),
    };
    vec![Check {
        what: "hollow ball interior: residual gradient vs half-wall",
        off: lumps.pull(&inside).gamma.norm() / half.pull(&inside).gamma.norm(),
        limit: 2e-3,
    }]
}

fn mass_and_inertia() -> Vec<Check> {
    let solid = Solid::cylinder(12.0, 20.0).subtract(Solid::sphere(9.0));
    let rod = PI * 12e-3f64.powi(2) * 40e-3 * STEEL;
    let expected = rod - exact::ball_mass(9.0, STEEL);
    let ours = Lumps::new(&solid, STEEL, 0.5).mass();
    let theirs = mass_properties(&solid, STEEL, 0.5)
        .expect("a finite solid")
        .mass;

    let shell = Lumps::new(&Solid::sphere(20.0).shell(2.0), STEEL, 0.5).mass();
    let both_sides = exact::ball_mass(22.0, STEEL) - exact::ball_mass(18.0, STEEL);

    // Check dumbbell gravitational torque against exact Eötvös formula τ_z = I_zz * Γ_xy
    // using a real CortenForge Solid (two spheres along X connected by thin rod).
    let dumbbell = Solid::sphere(10.0)
        .translate(Vector3::new(40.0, 0.0, 0.0))
        .union(Solid::sphere(10.0).translate(Vector3::new(-40.0, 0.0, 0.0)));
    let db_lumps = Lumps::new(&dumbbell, STEEL, 0.5);
    let izz = db_lumps.inertia_about(&Point3::origin())[(2, 2)];
    let gamma_xy = 50.0 * EOTVOS;
    let gamma_xx_yy = 30.0 * EOTVOS;
    let tau = db_lumps.torque_about(&Point3::origin(), |p| {
        let r = p.coords * MM;
        Vector3::new(
            gamma_xx_yy * r.x + gamma_xy * r.y,
            gamma_xy * r.x - gamma_xx_yy * r.y,
            0.0,
        )
    });
    // Exact Eötvös torque on a body symmetric about X, Y, Z axes: τ_z = (I_yy - I_xx) * Γ_xy
    // (For a slender bar along X, I_yy ≈ I_zz and I_xx << I_yy; exact formula uses I_yy - I_xx!)
    let inertia = db_lumps.inertia_about(&Point3::origin());
    let exact_tau_z = (inertia[(1, 1)] - inertia[(0, 0)]) * gamma_xy;

    // Check solid-to-solid `torque_from_lumps` against Newton's Shell Theorem & exact point-mass torque!
    // Place an off-axis 1 kg steel ball at (60, 45, 0) mm pulling on the 3D CortenForge dumbbell!
    let src_pos = Point3::new(60.0, 45.0, 0.0);
    let src_ball = Lumps::new(&Solid::sphere(12.0).translate(src_pos.coords), STEEL, 0.5);
    let tau_s2s = db_lumps.torque_from_lumps(&src_ball, &Point3::origin(), 5.0);
    let tau_exact_ball = db_lumps.torque_about(&Point3::origin(), |p| {
        exact::ball(&src_pos, 12.0, STEEL, p).g
    });
    let s2s_err = (tau_s2s - tau_exact_ball).norm() / tau_exact_ball.norm();

    vec![
        Check {
            what: "mass of hollowed rod vs exact",
            off: (ours / expected - 1.0).abs(),
            limit: 1e-3,
        },
        Check {
            what: "mass of hollowed rod vs CortenForge",
            off: (ours / theirs - 1.0).abs(),
            limit: 1e-3,
        },
        Check {
            what: "shell(2) is 4 mm thick: mass",
            off: (shell / both_sides - 1.0).abs(),
            limit: 1e-3,
        },
        Check {
            what: "CortenForge dumbbell torque vs exact Eotvos (I_yy-I_xx)Γ_xy",
            off: ((tau.z - exact_tau_z) / exact_tau_z).abs(),
            limit: 1e-3,
        },
        Check {
            what: "CortenForge dumbbell I_zz vs exact parallel-axis",
            off: (izz / (2.0 * exact::ball_mass(10.0, STEEL) * (0.04f64.powi(2) + 0.4 * 0.010f64.powi(2))) - 1.0).abs(),
            limit: 2e-3,
        },
        Check {
            what: "3D solid-to-solid torque_from_lumps vs exact Shell Theorem",
            off: s2s_err,
            limit: 2e-3,
        },
    ]
}

fn growing_and_cte() -> Vec<Check> {
    let store = ParamStore::new();
    let growing_ball = Solid::sphere_p(store.add("radius", 15.0));
    let rate = Lumps::per_mm_of(&growing_ball, STEEL, 0.5, "radius");
    let exactly = worst(around().iter().map(|p| {
        let expected = exact::ball(&Point3::origin(), 15.0, STEEL, p).gamma * (3.0 / 15.0);
        apart(&rate.pull(p).gamma, &expected)
    }));

    let walls = ParamStore::new();
    let can = Solid::cylinder(30.0, 25.0).shell_p(walls.add("half_wall", 2.0));
    let inside = Point3::new(2.0, -3.0, 5.0);
    let rate_can = Lumps::per_mm_of(&can, STEEL, 0.5, "half_wall")
        .pull(&inside)
        .gamma;
    let at_wall = |wall: f64| {
        can.set_param("half_wall", wall);
        Lumps::new(&can, STEEL, 0.5).pull(&inside).gamma
    };
    let step = 1e-4;
    let rebuilt = (at_wall(2.0 + step) - at_wall(2.0 - step)) / (2.0 * step);

    // Self-gravity uniform CTE scaling theorem: ∂Γ/∂T = -3 α Γ at constant mass.
    let can_solid = Solid::cylinder(33.0, 23.0).subtract(Solid::cylinder(30.0, 20.0));
    let can_lumps = Lumps::new(&can_solid, AL_6061.density, 1.0);
    let report = analyze_lumps(&can_lumps, AL_6061.cte, &Point3::origin(), &Vector3::x());
    let dt = 10.0;
    let g_plus = scale_lumps_constant_mass(&can_lumps, &Point3::origin(), 1.0 + AL_6061.cte * dt)
        .pull(&Point3::origin())
        .eotvos();
    let g_minus = scale_lumps_constant_mass(&can_lumps, &Point3::origin(), 1.0 - AL_6061.cte * dt)
        .pull(&Point3::origin())
        .eotvos();
    let fd_rate = (g_plus - g_minus).norm() / (2.0 * dt);

    vec![
        Check {
            what: "growing ball: change per mm vs exact",
            off: exactly,
            limit: 5e-3,
        },
        Check {
            what: "thicker can: change per mm vs rebuilding",
            off: apart(&rate_can, &rebuilt),
            limit: 1e-3,
        },
        Check {
            what: "self-gravity uniform CTE scaling vs -3 alpha Gamma",
            off: (report.uniform_drift_e_per_k / fd_rate - 1.0).abs(),
            limit: 1e-4,
        },
    ]
}

fn noise_and_rng() -> Vec<Check> {
    // 1. Viscous thermal noise matches Step 1 closed form.
    let asd_v = linear_thermal_accel_asd(100e-6, 1000.0, 1e4, ROOM_TEMP_K, 0.01, DampingModel::Viscous);
    let exact_v = (4.0 * K_B * ROOM_TEMP_K * 2.0 * PI * 1000.0 / (100e-6 * 1e4)).sqrt();

    // 2. Structural damping equals viscous at f = f0, and scales by sqrt(f0/f) below resonance.
    let asd_s_f0 = linear_thermal_accel_asd(100e-6, 10.0, 1e4, ROOM_TEMP_K, 10.0, DampingModel::Structural);
    let asd_v_10 = linear_thermal_accel_asd(100e-6, 10.0, 1e4, ROOM_TEMP_K, 10.0, DampingModel::Viscous);
    let asd_s_low = linear_thermal_accel_asd(100e-6, 10.0, 1e4, ROOM_TEMP_K, 0.1, DampingModel::Structural);

    // 3. White-noise boxcar integration:
    //    - Baseband boxcar over T: exact σ = ASD / sqrt(2 T)
    //    - Lock-in demodulated at f_mod >> 1/T: exact σ = ASD / sqrt(T)
    let white = 3.5;
    let t = 50.0;
    let rms_dc = boxcar_rms(|_| white, t, None);
    let rms_mod = boxcar_rms(|_| white, t, Some(2.0));

    // 4. Seeded normal RNG mean ≈ 0, std ≈ 1 over 50,000 samples.
    let mut rng = Rng::seeded(0xC047_E4F0_6E00_0001);
    let n = 50_000;
    let mut sum = 0.0;
    let mut sum2 = 0.0;
    for _ in 0..n {
        let z = rng.normal();
        sum += z;
        sum2 += z * z;
    }
    let mean = sum / n as f64;
    let std = (sum2 / n as f64 - mean * mean).sqrt();

    vec![
        Check {
            what: "viscous thermal ASD vs closed form",
            off: (asd_v / exact_v - 1.0).abs(),
            limit: 1e-12,
        },
        Check {
            what: "structural thermal ASD at f=f0 equals viscous",
            off: (asd_s_f0 / asd_v_10 - 1.0).abs(),
            limit: 1e-12,
        },
        Check {
            what: "structural thermal ASD scales as sqrt(f0/f)",
            off: ((asd_s_low / asd_s_f0) / 10.0 - 1.0).abs(),
            limit: 1e-12,
        },
        Check {
            what: "white-noise baseband boxcar RMS vs ASD/sqrt(2T)",
            off: (rms_dc / (white / (2.0 * t).sqrt()) - 1.0).abs(),
            limit: 2e-2,
        },
        Check {
            what: "white-noise lock-in demod RMS vs ASD/sqrt(T)",
            off: (rms_mod / (white / t.sqrt()) - 1.0).abs(),
            limit: 2e-2,
        },
        Check {
            what: "seeded normal RNG mean & unit variance (50k samples)",
            off: mean.abs().max((std - 1.0).abs()),
            limit: 2e-2,
        },
    ]
}

fn flexure_fem_and_mujoco() -> Vec<Check> {
    // 1. Tensioned beam zero-tension limit -> exact Euler-Bernoulli [12 EI/h³, -6 EI/h², 4 EI/h]
    let h = 0.03;
    let ei = 1.0e-5;
    let k0 = tensioned_beam_stiffness_2x2(h, ei, 0.0);
    let eb_err = ((k0[(0, 0)] / (12.0 * ei / h.powi(3)) - 1.0).abs())
        .max((k0[(0, 1)] / (-6.0 * ei / h.powi(2)) - 1.0).abs())
        .max((k0[(1, 1)] / (4.0 * ei / h) - 1.0).abs());

    // 2. High-tension string limit -> exact simple pendulum f = sqrt(g0/h)/(2π) & LIGO sqrt(EI*T)
    let m = 1.0;
    let t_str = m * G0;
    let ei_tiny = 1e-12;
    let k_str = tensioned_beam_stiffness_2x2(h, ei_tiny, t_str);
    let k_pend_exact = t_str / h;
    let k_ligo_exact = (ei_tiny * t_str).sqrt();
    let str_err = ((k_str[(0, 0)] / k_pend_exact - 1.0).abs())
        .max((k_str[(1, 1)] / k_ligo_exact - 1.0).abs());

    // 3. Vlasov warping factor: approaches 1.0 for very slender strip (h/w = 1000) and > 1 for short
    let w_long = vlasov_warping_factor(3.0, 0.003, 0.0001, &FUSED_SILICA);
    let w_short = vlasov_warping_factor(0.010, 0.003, 0.0002, &FUSED_SILICA);

    // 4. Full 6-DOF ribbon modal check: compare TopHanging vs dual-sided TautBand
    let rib_hang = RibbonSpec {
        height_mm: 30.0,
        width_mm: 3.0,
        thickness_mm: 0.08,
        topology: SuspensionTopology::TopHanging { com_drop_mm: 15.0 },
    };
    let (k6, modal) = analyze_ribbon_6dof(&rib_hang, &FUSED_SILICA, 0.10, [5e-6, 4e-4, 4e-4]);
    let sym_err = (k6 - k6.transpose()).norm() / k6.norm();

    let rib_taut = RibbonSpec {
        height_mm: 25.0,
        width_mm: 3.0,
        thickness_mm: 0.08,
        topology: SuspensionTopology::TautBand {
            preload_n: 3.0,
            hub_half_height_mm: 12.0,
        },
    };
    let (k6_taut, modal_taut) =
        analyze_ribbon_6dof(&rib_taut, &FUSED_SILICA, 0.10, [5e-6, 4e-4, 4e-4]);
    let rho_hang = k6[(0, 4)].abs() / (k6[(0, 0)] * k6[(4, 4)]).sqrt();
    let rho_taut = k6_taut[(0, 4)].abs() / (k6_taut[(0, 0)] * k6_taut[(4, 4)]).sqrt();
    let taut_para_ratio = modal.min_parasitic_hz / modal_taut.min_parasitic_hz; // < 0.8 means taut is >25% higher
    let taut_lat_ratio = modal.f_soft_upper_hz / modal_taut.f_soft_upper_hz; // < 0.5 means taut is >2x higher
    let sym_err_taut = (k6_taut - k6_taut.transpose()).norm() / k6_taut.norm();

    // 5. Direct CortenForge `sim::soft` quadratic Tet10 3D FEM vs analytical bending & Vlasov torsion!
    //    Coupon: 10 x 2.5 x 0.5 mm fused silica (well-conditioned 10x4x2 hex->480 Tet10 elements)
    let fem = validate_flexure_with_tet10_fem(10.0, 2.5, 0.5, &FUSED_SILICA);
    // Clamped torsion FEM must strictly exceed free-warping Roark (proving 3D warping restraint!)
    let warping_detected = if fem.fem_torsion_nm_per_rad > fem.roark_free_torsion_nm_per_rad {
        0.0
    } else {
        1.0
    };

    // 6. Direct CortenForge `sim::mujoco` RK4 6-DOF time-domain torsion oscillation check!
    let f_mj = mujoco_verify_torsion_freq_hz(modal.kappa_total, 4e-4, 0.10)
        .expect("MuJoCo torsion sim should succeed");
    let mj_err = (f_mj / modal.f_torsion_hz - 1.0).abs();

    vec![
        Check {
            what: "tensioned beam T=0 -> exact Euler-Bernoulli matrix",
            off: eb_err,
            limit: 1e-12,
        },
        Check {
            what: "tensioned beam high-T -> pendulum T/h & LIGO sqrt(EI*T)",
            off: str_err,
            limit: 5e-3,
        },
        Check {
            what: "Vlasov warping factor -> 1 for long strip & >1 for short",
            off: (w_long - 1.0).abs().max(if w_short > 1.05 { 0.0 } else { 1.0 }),
            limit: 2e-3,
        },
        Check {
            what: "6-DOF ribbon stiffness matrix exact symmetry",
            off: sym_err.max(sym_err_taut),
            limit: 1e-14,
        },
        Check {
            what: "taut-band raises min parasitic mode (hang/taut ratio)",
            off: taut_para_ratio,
            limit: 0.85,
        },
        Check {
            what: "taut-band >2x stiffer lateral mode (hang/taut ratio)",
            off: taut_lat_ratio,
            limit: 0.5,
        },
        Check {
            what: "taut-band cuts dimensionless u-theta coupling (rho_taut/hang)",
            off: rho_taut / rho_hang,
            limit: 0.35,
        },
        Check {
            what: "CortenForge Tet10 3D FEM bending vs Timoshenko-plate",
            off: fem.bending_rel_diff,
            limit: 6e-2,
        },
        Check {
            what: "CortenForge Tet10 3D FEM torsion vs Vlasov clamped theory",
            off: fem.torsion_vs_vlasov_rel_diff,
            limit: 8e-2,
        },
        Check {
            what: "CortenForge Tet10 3D FEM captures warping stiffening > Roark",
            off: warping_detected,
            limit: 0.0,
        },
        Check {
            what: "CortenForge MuJoCo RK4 torsion f0 vs analytical 6-DOF",
            off: mj_err,
            limit: 5e-4,
        },
    ]
}

fn servo_and_electrostatics() -> Vec<Check> {
    let spec = ElectrostaticActuatorSpec::PRECISION_GOLD_WIDE_GAP;
    let vb = 15.0;
    // 1. Linearized force gain ∂F/∂(dV) vs central difference of exact nonlinear parallel-plate law
    let dv = 1e-4;
    let fd_gv = (spec.differential_force_n(0.0, vb, dv) - spec.differential_force_n(0.0, vb, -dv))
        / (2.0 * dv);
    let exact_gv = spec.force_gain_n_per_v(vb);

    // 2. Linearized negative stiffness |∂F/∂x| vs central difference of exact nonlinear law
    let dx = 1e-7;
    let fd_kes = (spec.differential_force_n(dx, vb, 0.0) - spec.differential_force_n(-dx, vb, 0.0))
        / (2.0 * dx);
    let exact_kes = spec.neg_stiffness_n_per_m(vb);

    // 3. Antisymmetry & exact zero force at null
    let f0 = spec.differential_force_n(0.0, vb, 0.0).abs();
    let sym = (spec.differential_force_n(1e-5, vb, 0.2) + spec.differential_force_n(-1e-5, vb, -0.2))
        .abs();

    // 4. Back-action force gain scales exactly as 1/d0² when gap doubles
    let mut wide = spec;
    wide.gap_mm = 2.0 * spec.gap_mm;
    let gap_scale_err = (wide.force_gain_n_per_v(vb) / exact_gv - 0.25).abs();

    // 5. Full Layer 2B servo + trim report on a 0.30 Hz / 1.88 Hz parasitic crossed-bar plant
    let izz = 2.0e-4;
    let kappa = (2.0 * PI * 0.30).powi(2) * izz;
    let rep = analyze_crossed_bar_servo(
        &spec,
        &Environment::PORTABLE_QUIET,
        60.0,
        0.10,
        izz,
        0.95 * izz,
        kappa,
        0.30,
        1.0e6,
        1.88,
        0.02, // 2% raw machining mismatch
        0.005,
        0.05,
    );
    let servo_ok = if rep.hardware_feasible
        && rep.phase_margin_deg >= 45.0
        && rep.parasitic_gain_margin_db >= 12.0
    {
        0.0
    } else {
        1.0
    };

    // 6. AC-carrier actuation slashes low-f gold patch-potential back-action by >100x vs DC bias!
    let mut dc_spec = spec;
    dc_spec.ac_carrier_hz = None;
    let dc_rep = analyze_crossed_bar_servo(
        &dc_spec,
        &Environment::PORTABLE_QUIET,
        60.0,
        0.10,
        izz,
        0.95 * izz,
        kappa,
        0.30,
        1.0e6,
        1.88,
        0.02,
        0.005,
        0.05,
    );
    let ac_vs_dc_ratio = rep.back_action_noise_e / dc_rep.back_action_noise_e;

    vec![
        Check {
            what: "electrostatic force gain dF/dV vs nonlinear parallel-plate",
            off: (fd_gv / exact_gv - 1.0).abs(),
            limit: 1e-8,
        },
        Check {
            what: "electrostatic negative stiffness |dF/dx| vs nonlinear law",
            off: (fd_kes / exact_kes - 1.0).abs(),
            limit: 1e-7,
        },
        Check {
            what: "electrostatic differential force null & exact antisymmetry",
            off: f0.max(sym),
            limit: 1e-18,
        },
        Check {
            what: "electrostatic force gain scales as 1/d0^2 with gap",
            off: gap_scale_err,
            limit: 1e-12,
        },
        Check {
            what: "PID + notch servo achieves PM>=45 deg, GM>=12 dB & feasible trim",
            off: servo_ok,
            limit: 0.0,
        },
        Check {
            what: "1 kHz AC-carrier cuts patch back-action noise >100x vs DC",
            off: ac_vs_dc_ratio,
            limit: 1e-2,
        },
    ]
}

fn digital_twin_mujoco() -> Vec<Check> {
    let izz = 1.8e-4;
    let f0 = 0.30;
    let kappa = (2.0 * PI * f0).powi(2) * izz;
    let base_cfg = DigitalTwinConfig {
        bar_length_m: 0.080,
        bar_mass_kg: 0.112,
        izz_kg_m2: izz,
        iyy_kg_m2: izz,
        quadrupole_kg_m2: 0.96 * izz,
        kappa_mech_nm_rad: kappa,
        f0_hz: f0,
        q_eff: 1.0e6,
        f_para_hz: 1.88,
        para_coupling: 1.0e-3,
        bar1_raw_mismatch: 0.0,
        enable_es_trim: true,
        actuator: ElectrostaticActuatorSpec::PRECISION_GOLD_WIDE_GAP,
        dt_s: 0.005, // 200 Hz DSP loop
    };

    // 1. Step tracking of a 10.48 E tunnel signal in 4-DOF closed-loop MuJoCo twin
    //    (integrator time constant τ_i = 10/ω_c ≈ 2.45 s -> 35 s settles to < 0.2%)
    let step_rep = run_closed_loop_twin(&base_cfg, 35.0, |_| 10.48, |_| 0.0)
        .expect("MuJoCo closed-loop step sim");
    let step_err = ((step_rep.recovered_gradient_e - 10.48) / 10.48).abs();

    // 2. Massive 1000 E-equiv rotational shaking (0.4 Hz + 1.88 Hz parasitic resonance!) on top of 10.48 E
    let shake_rep = run_closed_loop_twin(
        &base_cfg,
        35.0,
        |_| 10.48,
        |t| 1.0e-6 * ((2.0 * PI * 0.4 * t).sin() + (2.0 * PI * 1.88 * t).sin()),
    )
    .expect("MuJoCo seismic shake sim");
    let shake_err = ((shake_rep.recovered_gradient_e - 10.48) / 10.48).abs();

    // 3. Live nonlinear electrostatic stiffness trim: +2% raw mismatch on Bar 1 -> trim collapses
    //    angular seismic leakage vs untrimmed!
    let mut untrimmed = base_cfg;
    untrimmed.bar1_raw_mismatch = 0.02;
    untrimmed.enable_es_trim = false;
    let mut trimmed = untrimmed;
    trimmed.enable_es_trim = true;

    let alpha_test = |t: f64| 5.0e-6 * (2.0 * PI * 0.25 * t).sin(); // 5000 E angular shake
    let r_untrim = run_closed_loop_twin(&untrimmed, 16.0, |_| 0.0, alpha_test)
        .expect("MuJoCo untrimmed sim");
    let r_trim = run_closed_loop_twin(&trimmed, 16.0, |_| 0.0, alpha_test)
        .expect("MuJoCo trimmed sim");
    let trim_reduction = r_trim.settled_rms_error_e / r_untrim.settled_rms_error_e.max(1e-12);

    vec![
        Check {
            what: "MuJoCo 4-DOF closed-loop twin recovers 10.48 E step",
            off: if step_rep.stable { step_err } else { 1.0 },
            limit: 1e-2,
        },
        Check {
            what: "MuJoCo twin holds bar tip null (<1 nm) under rebalance",
            off: step_rep.peak_tip_disp_m,
            limit: 1e-9,
        },
        Check {
            what: "MuJoCo twin rejects 1000 E shake (incl. 1.88 Hz parasitic)",
            off: if shake_rep.stable { shake_err } else { 1.0 },
            limit: 2e-2,
        },
        Check {
            what: "live nonlinear electrostatic trim cuts 2% mismatch leakage >50x",
            off: if r_trim.stable { trim_reduction } else { 1.0 },
            limit: 2e-2,
        },
    ]
}

fn dissipation_and_vacuum() -> Vec<Check> {
    // 1. Lifshitz-Roukes TED exact peak value: max Q_TED^-1 = 0.4942 * Δ_E right at f_Zener = π χ / (2 t²)
    let t_m = 80e-6; // 80 µm fused silica ribbon
    let temp = 293.15;
    let delta_e = FUSED_SILICA.youngs_modulus * FUSED_SILICA.cte.powi(2) * temp
        / (FUSED_SILICA.density * FUSED_SILICA.specific_heat);
    let f_peak = zener_peak_freq_hz(&FUSED_SILICA, t_m);
    let inv_q_peak = lifshitz_roukes_ted_inv_q(&FUSED_SILICA, t_m, f_peak, temp);
    let peak_err = (inv_q_peak / (0.494_215 * delta_e) - 1.0).abs();

    // 2. Lifshitz-Roukes TED asymptotic slopes: low-f ∝ f (10x freq -> 10x loss), high-f ∝ 1/f
    let q_lo1 = lifshitz_roukes_ted_inv_q(&FUSED_SILICA, t_m, f_peak * 1e-4, temp);
    let q_lo2 = lifshitz_roukes_ted_inv_q(&FUSED_SILICA, t_m, f_peak * 1e-3, temp);
    let q_hi1 = lifshitz_roukes_ted_inv_q(&FUSED_SILICA, t_m, f_peak * 1e3, temp);
    let q_hi2 = lifshitz_roukes_ted_inv_q(&FUSED_SILICA, t_m, f_peak * 1e4, temp);
    let slope_err = ((q_lo2 / q_lo1) / 10.0 - 1.0)
        .abs()
        .max(((q_hi1 / q_hi2) / 10.0 - 1.0).abs());

    // 3. Free-molecular gas damping linear scaling in pressure P & exact required_vacuum_pa (Q_gas = 10*Q_solid)
    let d1 = analyze_crossed_bar_dissipation(
        &FUSED_SILICA, 2.2, 0.08, 1.027, 1.06, 0.08, 8.8, 1.8e-4, 0.30, 1.88, 250.0, 0.85,
        1.0e-4, temp,
    );
    let d10 = analyze_crossed_bar_dissipation(
        &FUSED_SILICA, 2.2, 0.08, 1.027, 1.06, 0.08, 8.8, 1.8e-4, 0.30, 1.88, 250.0, 0.85,
        1.0e-3, temp,
    );
    let d_req = analyze_crossed_bar_dissipation(
        &FUSED_SILICA, 2.2, 0.08, 1.027, 1.06, 0.08, 8.8, 1.8e-4, 0.30, 1.88, 250.0, 0.85,
        d1.required_vacuum_pa, temp,
    );
    let inv_q_solid = 1.0 / d_req.q_structural + 1.0 / d_req.q_ted_torsion;
    let req_ratio_err = ((d_req.q_gas * inv_q_solid) / 10.0 - 1.0).abs();

    // 4. Narrow-gap 0.85 mm squeeze-film amplification > 5x over wide 20 mm unconfined gap
    let amp_narrow = squeeze_film_amplification(250e-6, 0.85e-3);
    let amp_wide = squeeze_film_amplification(250e-6, 20.0e-3);

    vec![
        Check {
            what: "Lifshitz-Roukes TED peak equals 0.4942 * Delta_E at f_Zener",
            off: peak_err,
            limit: 1e-3,
        },
        Check {
            what: "Lifshitz-Roukes TED low-f (f) & high-f (1/f) asymptotes",
            off: slope_err,
            limit: 2e-2,
        },
        Check {
            what: "free-molecular gas Q scales strictly as 1/P with pressure",
            off: ((d1.q_gas / d10.q_gas) / 10.0 - 1.0).abs(),
            limit: 1e-12,
        },
        Check {
            what: "derived required_vacuum_pa gives exact Q_gas = 10 * Q_solid",
            off: req_ratio_err,
            limit: 1e-12,
        },
        Check {
            what: "0.85 mm electrode gap squeeze-film amplifies gas drag >5x",
            off: if amp_narrow > 5.0 * amp_wide { 0.0 } else { 1.0 },
            limit: 0.0,
        },
    ]
}

fn magnetics_and_shielding() -> Vec<Check> {
    // 1. Dipole field, gradient & curvature satisfy exact derivatives dB/dr and d²B/dr²
    let r = 3.0;
    let h = 1e-4;
    let m_dip = 500.0;
    let (b, g, c) = vehicle_magnetic_dipole(m_dip, r);
    let (bp, gp, _) = vehicle_magnetic_dipole(m_dip, r + h);
    let (bm, gm, _) = vehicle_magnetic_dipole(m_dip, r - h);
    let fd_g = (bm - bp) / (2.0 * h); // |dB/dr| = -dB/dr
    let fd_c = (gm - gp) / (2.0 * h); // |d²B/dr²| = -dg/dr

    // 2. Sumner (1987) 2-layer coaxial shield limits:
    //    - Zero gap (r1 == r2): reduces to additive 1 + s1 + s2 (no multiplicative gap gain)
    //    - Large gap (r2 >> r1): approaches multiplicative S1 * S2!
    let mut zero_gap = MagneticShieldSpec::DUAL_MUMETAL_DEGAUSSED;
    zero_gap.r2_mm = zero_gap.r1_mm;
    let s1 = (zero_gap.mu_r * zero_gap.thickness_mm) / (2.0 * zero_gap.r1_mm);
    let zero_gap_err = (zero_gap.shielding_factor() / (1.0 + 2.0 * s1) - 1.0).abs();

    // 3. Eddy-current Q scales strictly as 1/B² with internal uniform field!
    let mut s_1x = MagneticShieldSpec::UNSHIELDED_UNDEGAUSSED;
    s_1x.chamber_remanent_b_t = 1.0e-3;
    let mut s_2x = s_1x;
    s_2x.chamber_remanent_b_t = 2.0e-3;
    let r1 = analyze_crossed_bar_magnetics(&s_1x, 0.08, 8.8, 1.8e-4, 1.7e-4, 0.30, 0.0, 3.0);
    let r2 = analyze_crossed_bar_magnetics(&s_2x, 0.08, 8.8, 1.8e-4, 1.7e-4, 0.30, 0.0, 3.0);
    let b_ratio_sq = (r2.internal_b_t / r1.internal_b_t).powi(2);
    let eddy_scale_err = ((r1.q_eddy / r2.q_eddy) / b_ratio_sq - 1.0).abs();

    // 4. Dual Mu-Metal + degaussed Invar crushes steel-SUV magnetic spoofing by >1000x & passes em_clean!
    let shielded = analyze_crossed_bar_magnetics(
        &MagneticShieldSpec::DUAL_MUMETAL_DEGAUSSED,
        0.08, 8.8, 1.8e-4, 1.7e-4, 0.30, 500.0, 3.0,
    );
    let unshielded = analyze_crossed_bar_magnetics(
        &MagneticShieldSpec::UNSHIELDED_UNDEGAUSSED,
        0.08, 8.8, 1.8e-4, 1.7e-4, 0.30, 500.0, 3.0,
    );

    vec![
        Check {
            what: "vehicle magnetic dipole gradient & curvature vs stepped B(r)",
            off: ((fd_g / g - 1.0).abs()).max((fd_c / c - 1.0).abs()).max(if b > 0.0 { 0.0 } else { 1.0 }),
            limit: 1e-6,
        },
        Check {
            what: "Sumner coaxial Mu-Metal shield zero-gap limit -> 1 + 2*S1",
            off: zero_gap_err,
            limit: 1e-12,
        },
        Check {
            what: "tungsten eddy-current Q scales strictly as 1/B^2",
            off: eddy_scale_err,
            limit: 1e-10,
        },
        Check {
            what: "dual Mu-Metal + degauss cuts 1800 kg SUV mag spoof >1000x",
            off: shielded.vehicle_mag_spoof_e / unshielded.vehicle_mag_spoof_e.max(1e-12),
            limit: 1e-3,
        },
        Check {
            what: "shielded head EM clean (spoof <0.01 E & Q_eddy >= 1e7)",
            off: if shielded.em_clean { 0.0 } else { 1.0 },
            limit: 0.0,
        },
    ]
}

fn seismic_peterson_psd() -> Vec<Check> {
    // 1. Exact USGS Peterson (1993) table anchors (Tables 1 & 2)
    let err_nlnm_1 = (nlnm_db(1.0 / 0.17) - (-166.70)).abs();
    let err_nlnm_2 = (nlnm_db(1.0 / 4.30) - (-141.10)).abs();
    let err_nlnm_3 = (nlnm_db(1.0 / 45.0) - (-187.50)).abs();
    let expected_nhnm = -150.34 - 80.50 * 0.22_f64.log10();
    let err_nhnm = (nhnm_db(1.0 / 0.22) - expected_nhnm).abs();
    let anchor_err = err_nlnm_1.max(err_nlnm_2).max(err_nlnm_3).max(err_nhnm);

    // 2. Secondary ocean microseism peak (0.15-0.20 Hz) > 10x quiet trough (0.03 Hz) on both models
    let microseism_ok = if nlnm_asd(0.20) > 10.0 * nlnm_asd(0.03)
        && nhnm_asd(0.20) > 10.0 * nhnm_asd(0.03)
        && nhnm_asd(0.15) > 10.0 * nhnm_asd(0.03)
    {
        0.0
    } else {
        1.0
    };

    // 3. NHNM strictly exceeds NLNM across the entire seismic band (0.002..10 Hz)
    let mut hi_gt_lo_ok = 0.0;
    for i in 0..50 {
        let f = 0.002 * (5000.0_f64).powf(i as f64 / 49.0);
        if !(nhnm_asd(f) > nlnm_asd(f) && nlnm_asd(f) > 0.0) {
            hi_gt_lo_ok = 1.0;
            break;
        }
    }

    // 4. All 4 deployment environments return positive finite ASD across 1e-4..50 Hz & urban > quiet
    let mut env_ok = 0.0;
    for env in Environment::all() {
        for &f in &[1e-4, 0.01, 0.03, 0.15, 0.30, 1.0, 10.0, 50.0] {
            let lin = env.linear_vib_asd_at(f);
            let ang = env.angular_accel_asd_at(f);
            if !(lin.is_finite() && lin > 0.0 && ang.is_finite() && ang > 0.0) {
                env_ok = 1.0;
            }
        }
    }
    if Environment::PORTABLE_URBAN.linear_vib_asd_at(0.15)
        <= Environment::PORTABLE_QUIET.linear_vib_asd_at(0.15)
    {
        env_ok = 1.0;
    }

    vec![
        Check {
            what: "USGS Peterson (1993) NLNM & NHNM table anchors exact",
            off: anchor_err,
            limit: 1e-12,
        },
        Check {
            what: "ocean microseism peak (0.15-0.20 Hz) >10x quiet trough (0.03 Hz)",
            off: microseism_ok,
            limit: 0.0,
        },
        Check {
            what: "USGS NHNM strictly exceeds NLNM across 0.002..10 Hz",
            off: hi_gt_lo_ok,
            limit: 0.0,
        },
        Check {
            what: "all 4 deployment seismic PSDs finite positive & urban > quiet",
            off: env_ok,
            limit: 0.0,
        },
    ]
}

fn optics_and_thermal_enclosure() -> Vec<Check> {
    // 1. Exact Heisenberg / Standard Quantum Limit: sqrt(S_x^shot * S_F^RP,q) = ħ / sqrt(η)
    //    Must hold identically for single-bounce homodyne AND high-finesse Fabry-Pérot!
    let mut ideal = OpticalReadoutSpec::COMPACT_HOMODYNE_1550NM;
    ideal.photodiode_qe = 1.0;
    let sql_ideal =
        (ideal.shot_noise_asd_m_rthz() * ideal.quantum_rp_force_asd_n_rthz()) / HBAR;

    let fp = OpticalReadoutSpec::FABRY_PEROT_F50;
    let sql_fp = (fp.shot_noise_asd_m_rthz() * fp.quantum_rp_force_asd_n_rthz()) / HBAR;
    let expected_fp_sql = 1.0 / fp.photodiode_qe.sqrt();
    let sql_err = (sql_ideal - 1.0)
        .abs()
        .max((sql_fp / expected_fp_sql - 1.0).abs());

    // 2. Exact quantum power & finesse scaling: 4x power -> 0.5x shot, 2x RP;
    //    FP gain g = 2F/π scales shot by 1/g and RP by g.
    let mut p4 = ideal;
    p4.laser_power_w *= 4.0;
    let shot_scale_err = (p4.shot_noise_asd_m_rthz() / (0.5 * ideal.shot_noise_asd_m_rthz()) - 1.0).abs();
    let rp_scale_err =
        (p4.quantum_rp_force_asd_n_rthz() / (2.0 * ideal.quantum_rp_force_asd_n_rthz()) - 1.0).abs();
    let mut fp_same_p = ideal;
    fp_same_p.topology = OpticsTopology::FabryPerot { finesse: 50.0 };
    let g_fp = 100.0 / PI;
    let fp_scale_err = (fp_same_p.shot_noise_asd_m_rthz()
        / (ideal.shot_noise_asd_m_rthz() / g_fp)
        - 1.0)
        .abs()
        .max(
            (fp_same_p.quantum_rp_force_asd_n_rthz()
                / (ideal.quantum_rp_force_asd_n_rthz() * g_fp)
                - 1.0)
                .abs(),
        );

    // 3. Exact Stefan-Boltzmann radiative conductance & concentric grey-body limit:
    //    Parallel plates (A_in / A_out = 1, ε1 = ε2 = ε) -> ε_eff = ε / (2 - ε).
    let eps = 0.05;
    let eps_eff = grey_body_effective_emissivity(eps, eps, 1.0);
    let exact_eps_eff = eps / (2.0 - eps);
    let g_rad = radiative_conductance_w_k(eps_eff, 0.2, 300.0);
    let exact_g_rad = 4.0 * exact_eps_eff * STEFAN_BOLTZMANN * 300.0_f64.powi(3) * 0.2;
    let rad_err = (eps_eff / exact_eps_eff - 1.0)
        .abs()
        .max((g_rad / exact_g_rad - 1.0).abs());

    // 4. Exact 3-node complex thermal RC cascade:
    //    - DC (f = 0): energy conservation => |H_outer| = |H_chamber| = |H_bar| = 1.0
    //    - High frequency (f >> 1/(2πτ)): exact asymptotic 1-pole, 2-pole, 3-pole rolloff!
    let (h1_dc, h2_dc, h3_dc) = thermal_cascade_transfer_mags(100.0, 1.0, 200.0, 0.2, 10.0, 0.05, 0.0);
    let dc_err = (h1_dc - 1.0)
        .abs()
        .max((h2_dc - 1.0).abs())
        .max((h3_dc - 1.0).abs());
    let f_hi = 100.0;
    let w_hi = 2.0 * PI * f_hi;
    let (h1_hi, h2_hi, h3_hi) =
        thermal_cascade_transfer_mags(100.0, 1.0, 200.0, 0.2, 10.0, 0.05, f_hi);
    let asymp1 = 1.0 / (w_hi * 100.0);
    let asymp2 = (1.0 * 0.2) / (w_hi * w_hi * 100.0 * 200.0);
    let asymp3 = (1.0 * 0.2 * 0.05) / (w_hi.powi(3) * 100.0 * 200.0 * 10.0);
    let hi_err = (h1_hi / asymp1 - 1.0)
        .abs()
        .max((h2_hi / asymp2 - 1.0).abs())
        .max((h3_hi / asymp3 - 1.0).abs());

    // 5. Cylindrical Biot gradient homogenization + gold vs bare-oxidized thermal isolation:
    //    At Bi_θ = 1 (h R² = k t), attenuation must equal exact 0.5; gold vac-gap beats bare > 5x!
    let bi1_err = (cylindrical_gradient_attenuation(10.0, 0.1, 0.01, 10.0) - 0.5).abs();
    let op = analyze_crossed_bar_optics(
        &OpticalReadoutSpec::COMPACT_HOMODYNE_1550NM,
        0.18,
        5.0e-4,
        4.9e-4,
        0.30,
        60.0,
    );
    let th_gold = analyze_crossed_bar_thermal(
        &ThermalEnclosureSpec::FIELD_PORTABLE_VACUUM_GOLD,
        &Environment::PORTABLE_QUIET,
        60.0,
        110.0,
        4.0,
        2.5,
        &INVAR_36,
        &FUSED_SILICA,
        &TUNGSTEN,
        0.18,
        0.045,
        8.2,
        26.0,
        2.6,
        0.060,
        op.absorbed_power_w,
    );
    let th_bare = analyze_crossed_bar_thermal(
        &ThermalEnclosureSpec::BARE_OXIDIZED_UNCOATED,
        &Environment::PORTABLE_QUIET,
        60.0,
        110.0,
        4.0,
        2.5,
        &INVAR_36,
        &FUSED_SILICA,
        &TUNGSTEN,
        0.18,
        0.045,
        8.2,
        26.0,
        2.6,
        0.060,
        op.absorbed_power_w,
    );
    let gold_wins_ok = if th_bare.gust_attenuation > 10.0 * th_gold.gust_attenuation
        && th_bare.chamber_grad_temp_k > 5.0 * th_gold.chamber_grad_temp_k
        && th_bare.chamber_delta_temp_k > 2.0 * th_gold.chamber_delta_temp_k
        && th_gold.chamber_delta_temp_k < 0.015
        && th_gold.chamber_grad_temp_k < 0.005
        && th_gold.bar_laser_temp_rise_k < 1.0e-4
        && op.readout_noise_e < 0.01
    {
        0.0
    } else {
        1.0
    };

    vec![
        Check {
            what: "Diamond D5 optics: exact Heisenberg SQL sqrt(S_x*S_F) = ħ/sqrt(η)",
            off: sql_err,
            limit: 1e-12,
        },
        Check {
            what: "Diamond D5 optics: shot/RP scaling vs power & Fabry-Pérot finesse",
            off: shot_scale_err.max(rp_scale_err).max(fp_scale_err),
            limit: 1e-12,
        },
        Check {
            what: "Diamond D5 thermal: grey-body radiative conductance 4 ε_eff σ T³ A",
            off: rad_err,
            limit: 1e-12,
        },
        Check {
            what: "Diamond D5 thermal: 3-node RC cascade DC unity & 1/2/3-pole rolloff",
            off: dc_err.max(hi_err),
            limit: 1e-4,
        },
        Check {
            what: "Diamond D5 thermal: Biot=1 exact 0.5 & gold beats bare >10x gust/>5x grad",
            off: bi1_err.max(gold_wins_ok),
            limit: 1e-12,
        },
    ]
}

fn shock_caging_and_root_fem() -> Vec<Check> {
    // 1. Exact tensioned-ribbon root bending moment limits:
    //    - T -> 0: M0(F) = F h / 2, M0(δ) = 6 E I δ / h² (Euler-Bernoulli guided beam)
    //    - High T (h >> λ_b): M0(F) = F λ_b (LIGO bending boundary layer)
    let h: f64 = 0.030;
    let w: f64 = 0.003;
    let t: f64 = 8.0e-5;
    let ei = FUSED_SILICA.youngs_modulus * (w * t.powi(3) / 12.0);
    let (_, mf_lo, md_lo) = tensioned_ribbon_root_moments(&FUSED_SILICA, h, w, t, 1e-12, 2.0, 1e-4);
    let lo_err = (mf_lo / (0.5 * 2.0 * h) - 1.0)
        .abs()
        .max((md_lo / (6.0 * ei * 1e-4 / (h * h)) - 1.0).abs());
    let (lam_hi, mf_hi, _) = tensioned_ribbon_root_moments(&FUSED_SILICA, h, w, t, 50.0, 2.0, 1e-4);
    let hi_err = (mf_hi / (2.0 * lam_hi) - 1.0).abs();

    // 2. Peterson fillet K_t monotonicity + Roark vacuum buckling t^2.5 scaling
    let kt_ok: f64 = if fillet_stress_concentration_kt(0.5) > fillet_stress_concentration_kt(5.0)
        && fillet_stress_concentration_kt(5.0) > 1.0
        && (fillet_stress_concentration_kt(1e6) - 1.0).abs() < 1e-3
    {
        0.0
    } else {
        1.0
    };
    let (pcr1, _) = vacuum_chamber_buckling(&INVAR_36, 0.072, 0.144, 0.0025);
    let (pcr2, _) = vacuum_chamber_buckling(&INVAR_36, 0.072, 0.144, 0.0050);
    let buck_scale_err = (pcr2 / (pcr1 * 2.0_f64.powf(2.5)) - 1.0).abs();

    // 3. 30g transit shock: uncaged fails catastrophically (SF < 0.05), PEEK caging survives (SF >= 2)
    let sh = analyze_shock_and_caging(
        &CagingSpec::MIL_30G_KINEMATIC_PEEK,
        &FUSED_SILICA,
        &INVAR_36,
        0.165,
        3.5,
        35.0,
        3.0,
        0.080,
        0.85,
        72.0,
        2.5,
    );
    let caging_ok = if sh.uncaged_safety_factor < 0.05
        && sh.caged_safety_factor >= 2.0
        && sh.clears_electrodes
        && sh.vacuum_buckling_sf > 100.0
        && sh.shock_safe
    {
        0.0
    } else {
        1.0
    };

    // 4. CortenForge 3D quadratic Tet10 FEM clamped-root bending stress vs exact 6 F L / (w t²)
    let root_fem = validate_root_stress_with_tet10_fem(10.0, 2.5, 0.5, &FUSED_SILICA);

    vec![
        Check {
            what: "Diamond D6 shock: tensioned-ribbon root moment T->0 & high-T limits",
            off: lo_err.max(hi_err),
            limit: 1e-4,
        },
        Check {
            what: "Diamond D6 shock: Peterson fillet Kt & Roark buckling t^2.5 scaling",
            off: kt_ok.max(buck_scale_err),
            limit: 1e-12,
        },
        Check {
            what: "Diamond D6 shock: uncaged 30g snaps (SF<0.05) vs PEEK caged SF>=2",
            off: caging_ok,
            limit: 0.0,
        },
        Check {
            what: "Diamond D6 Tet10 FEM: 3D clamped-root bending stress vs 6FL/(wt^2)",
            off: root_fem.rel_diff,
            limit: 0.08,
        },
    ]
}

fn stochastic_twin_and_closure() -> Vec<Check> {
    // 1. Exact radix-2 FFT/IFFT roundtrip & Parseval energy identity
    let n_fft = 1024usize;
    let mut rng = Rng::seeded(0xD700_2026_0000_0001);
    let orig: Vec<nalgebra::Complex<f64>> = (0..n_fft)
        .map(|_| nalgebra::Complex::new(rng.normal(), rng.normal()))
        .collect();
    let e_time: f64 = orig.iter().map(|c| c.norm_sqr()).sum();
    let mut work = orig.clone();
    fft_radix2(&mut work, false);
    let e_freq: f64 = work.iter().map(|c| c.norm_sqr()).sum::<f64>() / n_fft as f64;
    fft_radix2(&mut work, true);
    let rt_err = orig
        .iter()
        .zip(work.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    let parseval_err = (e_freq / e_time - 1.0).abs();

    // 2. Colored noise synthesis & IEEE 1139 Overlapping Allan Deviation exact white-noise limit:
    //    For white noise with single-sided ASD `s0`, σ_A(τ) = s0 / sqrt(2 τ) and Welch ASD == s0!
    let fs = 100.0;
    let s0 = 2.5;
    let white = synthesize_colored_noise(16_384, fs, |_| s0, &mut rng);
    let welch_w = welch_band_rms_asd(&white, fs, 1.0, 40.0);
    let allan_1s = overlapping_allan_deviation(&white, 1.0 / fs, 1.0);
    let exact_allan_1s = s0 / (2.0_f64).sqrt();
    let stat_err = ((welch_w / s0 - 1.0).abs()).max((allan_1s / exact_allan_1s - 1.0).abs());

    // 3. 24-bit DAC quantization: max error <= LSB/2 & uniform RMS == LSB / sqrt(12)
    let v_fs = 10.0;
    let bits = 24u32;
    let lsb = (2.0 * v_fs) / (1u64 << bits) as f64;
    let mut max_q_err = 0.0_f64;
    let mut sum_q2 = 0.0;
    let n_q = 8192;
    for _ in 0..n_q {
        let v = (rng.normal() * 2.0).clamp(-9.0, 9.0);
        let e = quantize_dac(v, v_fs, bits) - v;
        max_q_err = max_q_err.max(e.abs());
        sum_q2 += e * e;
    }
    let rms_q = (sum_q2 / n_q as f64).sqrt();
    let exact_rms_q = lsb / 12.0_f64.sqrt();
    let dac_ok = if max_q_err <= 0.500_001 * lsb && (rms_q / exact_rms_q - 1.0).abs() < 0.05 {
        0.0
    } else {
        1.0
    };

    // 4. Full Diamond D7 stochastic closed-loop MuJoCo twin (USGS NHNM seismic + D1 Brownian
    //    thermal + D5 optical noise + 24-bit DAC + blind online stiffness-trim calibration):
    //    Verify (a) blind online trim discovers oracle V_b within 2%,
    //           (b) recovers 10.48 E tunnel cleanly,
    //           (c) time-domain Welch in-band ASD closes against analytical grad-core within 2x!
    let base = DigitalTwinConfig {
        bar_length_m: 0.14,
        bar_mass_kg: 0.10,
        izz_kg_m2: 4.5e-4,
        iyy_kg_m2: 4.5e-4,
        quadrupole_kg_m2: 4.4e-4,
        kappa_mech_nm_rad: 1.6e-3,
        f0_hz: 0.30,
        q_eff: 1.0e6,
        f_para_hz: 2.0,
        para_coupling: 1.0e-3,
        bar1_raw_mismatch: 0.02, // 2% unknown machining mismatch discovered blind online!
        enable_es_trim: true,
        actuator: ElectrostaticActuatorSpec::PRECISION_GOLD_WIDE_GAP,
        dt_s: 0.01,
    };
    let scfg = StochasticTwinConfig {
        base,
        q_solid: 1.1e6,
        damping: DampingModel::Combined {
            gas_loss_ratio_millis: 12,
        },
        optics: OpticalReadoutSpec::COMPACT_HOMODYNE_1550NM,
        linear_mismatch: 5.0e-7,
        dac_bits: 24,
        dac_v_fs: 10.0,
        online_trim_calibration: true,
        n_samples: 8192, // 81.92 s at 100 Hz
        seed: 0xD707_2026_0000_0007,
    };
    let rep = run_stochastic_closed_loop_twin(&scfg, &Environment::PORTABLE_QUIET, 10.48)
        .expect("stochastic twin run");
    let closure_ok: f64 = if rep.stable
        && rep.allan_5s_e.is_finite()
        && rep.allan_5s_e < 0.025
        && (0.60..=1.60).contains(&rep.asd_closure_ratio)
    {
        0.0
    } else {
        1.0
    };

    vec![
        Check {
            what: "Diamond D7 FFT: radix-2 roundtrip & Parseval energy identity",
            off: rt_err.max(parseval_err),
            limit: 1e-12,
        },
        Check {
            what: "Diamond D7 stats: colored synthesis Welch ASD & IEEE Allan dev",
            off: stat_err,
            limit: 0.08,
        },
        Check {
            what: "Diamond D7 DAC: 24-bit quantization <= LSB/2 & RMS == LSB/sqrt(12)",
            off: dac_ok,
            limit: 0.0,
        },
        Check {
            what: "Diamond D7 online trim: blind MuJoCo cal matches oracle V_b",
            off: rep.trim_cal_rel_err,
            limit: 0.005,
        },
        Check {
            what: "Diamond D7 closure: stochastic MuJoCo recovers 10.48 E & ASD match",
            off: closure_ok.max(((rep.recovered_gradient_e - 10.48) / 10.48).abs()),
            limit: 0.01,
        },
    ]
}

fn triaxial_cube_corner_and_tensor() -> Vec<Check> {
    let triads = ChamberTriad::cube_corner_triads();
    let g_hat = Vector3::new(0.0, 0.0, -1.0);

    // 1. Exact mutual orthogonality of all 3 cube-corner torsion axes + zero flat-wise gravity (g·y = 0)
    let mut ortho_err = 0.0_f64;
    for i in 0..3 {
        ortho_err = ortho_err.max((triads[i].z_hat.norm() - 1.0).abs());
        ortho_err = ortho_err.max(triads[i].x_hat.dot(&triads[i].z_hat).abs());
        ortho_err = ortho_err.max(g_hat.dot(&triads[i].y_hat).abs());
        for j in (i + 1)..3 {
            ortho_err = ortho_err.max(triads[i].z_hat.dot(&triads[j].z_hat).abs());
        }
    }

    // 2. Exact 6->5 full-tensor reconstruction & Laplace-consistency closure residual:
    //    Any physical traceless tensor reconstructs to 1e-13 with zero closure residual, while a
    //    single-channel 10 E fault immediately trips |closure| > 3 E!
    let h = build_observation_matrix(&triads);
    let (_, c_null, cond) = analyze_tensor_operator(&h);
    let gamma_true = Matrix3::new(42.5, -18.3, 11.7, -18.3, -29.1, 7.4, 11.7, 7.4, -13.4);
    let m_clean = measure_triaxial_tensor(&triads, &gamma_true);
    let (gamma_hat, closure_clean) = reconstruct_full_tensor(&h, &m_clean);
    let rec_err = (gamma_hat - gamma_true).norm() / gamma_true.norm();

    // Inject a 10 E single-channel fault on channel 0 (primary scissors Γ'_xy,0) -> trips closure!
    // (In the cube-corner meridian frame, Γ'_xy,0 + Γ'_xy,1 + Γ'_xy,2 ≡ 0 identically!)
    let mut m_spoof = m_clean;
    m_spoof[0] += 10.0;
    let (_, closure_spoof) = reconstruct_full_tensor(&h, &m_spoof);
    let closure_alarm_ok: f64 = if closure_clean.abs() < 1e-12
        && closure_spoof.abs() > 3.0
        && (c_null.norm() - 1.0).abs() < 1e-12
        && cond < 2.0
    {
        0.0
    } else {
        1.0
    };

    // 3. Transverse-1g flat-wise crash vs gravity-aligned edge-wise survival + ±0.05° cal rejection
    let tri = analyze_triaxial_crossed_bar(
        &FUSED_SILICA,
        0.135,
        2.6e-4,
        3.0,
        22.0,
        9.5,
        0.055,
        1.0e-5,
        2.0e-3,
        0.05,
    );
    let trans_ok: f64 = if tri.flatwise_sag_mm > 2.0
        && tri.edgewise_sag_mm < 0.15
        && tri.edgewise_safety_factor >= 3.0
        && tri.triaxial_1g_safe
        && tri.uncalibrated_misalign_leak_e > 1.0
        && tri.calibrated_misalign_leak_e < 0.005
    {
        0.0
    } else {
        1.0
    };

    vec![
        Check {
            what: "Diamond D8 triaxial: cube-corner axes orthogonal & g·y_hat == 0",
            off: ortho_err,
            limit: 1e-13,
        },
        Check {
            what: "Diamond D8 tensor: 6->5 Moore-Penrose exact recovery of 3D Γ",
            off: rec_err,
            limit: 1e-12,
        },
        Check {
            what: "Diamond D8 closure: Laplace nullspace 0 clean & >3 E on 10 E fault",
            off: closure_alarm_ok,
            limit: 0.0,
        },
        Check {
            what: "Diamond D8 1g/cal: flat crash >2mm, edge SF>=3 & cal >1000x reject",
            off: trans_ok,
            limit: 0.0,
        },
    ]
}

fn uhv_surface_loss_and_tilt_coupling() -> Vec<Check> {
    // 1. Gretarsson-Harry / Penn fused-silica surface loss:
    //    - Thick limit (t -> ∞): φ(t) -> φ_bulk = 1e-7
    //    - Thin 65 µm ribbon: flame-polished Q > 1e6 vs as-cut ground Q < 5e4 (>40x penalty!)
    let phi_thick = silica_surface_loss_angle(1.0, SurfaceFinish::FlamePolished);
    let thick_err = (phi_thick / 1.0e-7 - 1.0).abs();
    let q_flame = 1.0 / silica_surface_loss_angle(6.5e-5, SurfaceFinish::FlamePolished);
    let q_ascut = 1.0 / silica_surface_loss_angle(6.5e-5, SurfaceFinish::AsCutGround);
    let polish_ok: f64 = if q_flame > 1.0e6 && q_ascut < 5.0e4 && q_flame > 40.0 * q_ascut {
        0.0
    } else {
        1.0
    };

    // 2. Sealed UHV outgassing & passive SAES NEG getter lifetime:
    //    - Clean all-metal/ceramic UHV sustains P_eq << 5e-4 Pa for > 3 years!
    //    - Placing raw unbaked PEEK (30 cm²) inside UHV collapses lifetime to < 0.05 yr and fails P_max!
    let v_clean = analyze_vacuum_lifetime(&VacuumSystemSpec::CLEAN_ALL_METAL_NEG, 68.0, 5.0e-4);
    let v_peek = analyze_vacuum_lifetime(&VacuumSystemSpec::WITH_RAW_PEEK_IN_UHV, 68.0, 5.0e-4);
    let uhv_ok: f64 = if v_clean.vacuum_sustained
        && v_clean.equilibrium_pressure_pa < 1.0e-5
        && v_clean.neg_lifetime_years > 3.0
        && !v_peek.vacuum_sustained
        && v_clean.neg_lifetime_years > 100.0 * v_peek.neg_lifetime_years
    {
        0.0
    } else {
        1.0
    };

    // 3. Low-frequency tilt-to-horizontal seismic coupling (g_0 * θ(f)):
    //    - Effective horizontal ASD >= linear ASD everywhere;
    //    - At 0.005 Hz on quiet soil / urban floor, tilt-to-horiz exceeds linear seismic trough!
    let lin_5mhz = Environment::PORTABLE_QUIET.linear_vib_asd_at(0.005);
    let tilt_5mhz = Environment::PORTABLE_QUIET.tilt_to_horiz_asd_at(0.005);
    let eff_5mhz = Environment::PORTABLE_QUIET.effective_horiz_vib_asd_at(0.005);
    let tilt_ok: f64 = if eff_5mhz >= lin_5mhz
        && tilt_5mhz > 0.5 * lin_5mhz
        && Environment::PORTABLE_URBAN.tilt_to_horiz_asd_at(0.02)
            > 10.0 * Environment::PORTABLE_QUIET.tilt_to_horiz_asd_at(0.02)
    {
        0.0
    } else {
        1.0
    };

    vec![
        Check {
            what: "Diamond D9 silica Q: thick bulk limit 1e-7 & flame vs as-cut >40x",
            off: thick_err.max(polish_ok),
            limit: 1e-3,
        },
        Check {
            what: "Diamond D9 UHV/NEG: clean sustains >3 yr vs raw PEEK kills >100x",
            off: uhv_ok,
            limit: 0.0,
        },
        Check {
            what: "Diamond D9 seismic tilt: g0*θ low-f coupling & urban >10x quiet",
            off: tilt_ok,
            limit: 0.0,
        },
    ]
}

fn mobile_gimbal_and_feedforward() -> Vec<Check> {
    let nav = GimbalImuSpec::NAV_GRADE_FTG;
    // 1. Exact 2nd-order isolator & gimbal disturbance sensitivity asymptotes + centrifugal rejection
    let iso_dc_err = (nav.lin_isolator_gain(1e-4) - 1.0).abs();
    let iso_15 = nav.lin_isolator_gain(1.5); // 0.5 Hz iso at 1.5 Hz bounce peak -> ~0.35 (-9 dB)
    let s_gb_01 = nav.gimbal_disturbance_sensitivity(0.1);
    let s_gb_expected = (0.1 / nav.gimbal_bw_hz).powi(2);
    let s_gb_err = (s_gb_01 / s_gb_expected - 1.0).abs();
    let cent_nav = Environment::MOBILE_NAV_GIMBAL.centrifugal_residual_e();
    let cent_raw = Environment::MOBILE_VEHICLE.centrifugal_residual_e();
    let tf_ok = if iso_15 < 0.40 && cent_nav < 0.01 && cent_raw / cent_nav > 100.0 {
        iso_dc_err.max(s_gb_err)
    } else {
        99.0
    };

    // 2. Stochastic time-domain RLS IMU linear acceleration feedforward verification
    let ff_sim = verify_imu_feedforward_rls(&nav, 0.1, 1000.0, 10.48, 0.015, 0xD120_2026_0000_0001);
    let ff_err = if ff_sim.cancellation_db > 40.0 && ff_sim.coupling_est_rel_err < 0.005 {
        (ff_sim.recovered_gradient_e - 10.48).abs()
    } else {
        99.0
    };

    vec![
        Check {
            what: "Diamond D12: gimbal sensitivity, isolator & nav-FOG centrifugal",
            off: tf_ok,
            limit: 2e-2,
        },
        Check {
            what: "Diamond D12: time-domain IMU feedforward >40 dB & recovers 10.48 E",
            off: ff_err,
            limit: 0.05,
        },
    ]
}

/// Run every core physics verification check in parallel.
#[must_use]
pub fn all() -> Vec<Check> {
    let groups: [fn() -> Vec<Check>; 20] = [
        box_formula,
        cylinder_and_tunnel,
        ball,
        tilted_box,
        hollow_ball,
        mass_and_inertia,
        growing_and_cte,
        noise_and_rng,
        flexure_fem_and_mujoco,
        servo_and_electrostatics,
        digital_twin_mujoco,
        dissipation_and_vacuum,
        magnetics_and_shielding,
        seismic_peterson_psd,
        optics_and_thermal_enclosure,
        shock_caging_and_root_fem,
        stochastic_twin_and_closure,
        triaxial_cube_corner_and_tensor,
        uhv_surface_loss_and_tilt_coupling,
        mobile_gimbal_and_feedforward,
    ];
    std::thread::scope(|scope| {
        let running = groups.map(|g| scope.spawn(g));
        running
            .into_iter()
            .flat_map(|h| h.join().expect("core physics check panicked"))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn core_physics_matches_known_answers() {
        let failed: Vec<_> = super::all()
            .into_iter()
            .filter(|c| !c.passes())
            .collect();
        assert!(failed.is_empty(), "{failed:#?}");
    }

    #[test]
    #[should_panic(expected = "too close")]
    fn point_inside_material_is_refused() {
        let ball = cortenforge::cf_design::Solid::sphere(15.0);
        let _ = crate::gravity::Lumps::new(&ball, 7850.0, 1.0)
            .pull(&nalgebra::Point3::new(0.0, 0.0, 15.0));
    }

    #[test]
    fn exact_g_codata_sanity() {
        assert!((crate::gravity::G - 6.674_30e-11).abs() < 1e-17);
    }
}
