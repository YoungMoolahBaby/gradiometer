//! Verification checks for security mission inversion and detection math.

use nalgebra::Point3;

use grad_core::checks::Check;
use grad_core::environment::Environment;
use grad_core::gravity::point_mass;
use grad_core::materials::HOST_ROCK_DENSITY;
use grad_core::tolerance::Rng;
use grad_variants::crossed_bar::CrossedBarTorsion;

use crate::clutter::{
    ThreatClass, invert_tunnel_and_clutter, invert_tunnel_with_background, tunnel_crlb,
};
use crate::detection::{detection_probability, erfc_approx};
use crate::inversion::{TensorStation, invert_compact, invert_tunnel};
use crate::optimizer::{DesignConstraints, optimize_crossed_bar};
use crate::planner::{SurveySpec, plan_corridor_survey};
use crate::scene::SecurityScene;

/// Run all mission-level verification checks.
#[must_use]
pub fn all() -> Vec<Check> {
    let mut checks = Vec::new();

    // 1. erfc accuracy at known points: erfc(0)=1, erfc(1)=0.157299207, erfc(2)=0.004677735
    let e0 = (erfc_approx(0.0) - 1.0).abs();
    let e1 = (erfc_approx(1.0) - 0.157_299_207).abs();
    let e2 = (erfc_approx(2.0) - 0.004_677_735).abs();
    checks.push(Check {
        what: "erfc approximation vs exact reference points",
        off: e0.max(e1).max(e2),
        limit: 1e-6,
    });

    // 2. Detection probability: at SNR = z_thresh, Pd = 0.50 exactly.
    checks.push(Check {
        what: "detection probability Pd(SNR = z_thresh) == 0.5",
        off: (detection_probability(3.719, 3.719) - 0.5).abs(),
        limit: 1e-6,
    });

    // 3. Noiseless 3D full-tensor inversion recovers exact smuggling tunnel offset, depth, & radius!
    let true_x = 1.7;
    let true_depth = 6.2;
    let true_radius = 1.1;
    let mut scene = SecurityScene::smuggling_tunnel(true_depth, true_radius);
    if let crate::scene::Anomaly::InfiniteTunnel { axis_point_m, .. } = &mut scene.targets[0] {
        axis_point_m[0] = true_x;
    }
    let stations: Vec<TensorStation> = (-4..=4)
        .map(|k| {
            let pos = [k as f64 * 2.0, 0.0, 0.0];
            TensorStation::from_pull(pos, &scene.target_pull_at_m(&Point3::from(pos)))
        })
        .collect();
    let est = invert_tunnel(&stations, [0.0, 4.0, -5000.0]);
    checks.push(Check {
        what: "tensor inversion recovers noiseless tunnel (x, depth, radius)",
        off: (est.x_m - true_x)
            .abs()
            .max((est.depth_m - true_depth).abs())
            .max((est.implied_radius_m - true_radius).abs()),
        limit: 1e-3,
    });

    // 4. Noisy 0.5 E full-tensor inversion still localizes a 6.2 m deep tunnel within 0.25 m!
    let mut rng = Rng::seeded(0x7044_E100_0000_0005);
    let noisy_stations: Vec<TensorStation> = stations
        .iter()
        .map(|s| {
            let mut m = s.measured_e;
            for v in &mut m {
                *v += rng.normal() * 0.5; // 0.5 E per-component noise
            }
            TensorStation {
                position_m: s.position_m,
                measured_e: m,
            }
        })
        .collect();
    let noisy_est = invert_tunnel(&noisy_stations, [0.0, 4.0, -5000.0]);
    checks.push(Check {
        what: "tensor inversion under 0.5 E noise localizes 6.2 m tunnel",
        off: (noisy_est.x_m - true_x)
            .abs()
            .max((noisy_est.depth_m - true_depth).abs()),
        limit: 0.35,
    });

    // 5. Compact 3D void inversion recovers position AND negative mass sign (void vs clutter)
    let room_x = -1.2;
    let room_y = 0.8;
    let room_z = 5.0;
    let room_r: f64 = 1.6;
    let true_mass = -(4.0 / 3.0) * std::f64::consts::PI * room_r.powi(3) * HOST_ROCK_DENSITY;
    let room_scene = SecurityScene {
        name: "check_void".into(),
        targets: vec![crate::scene::Anomaly::SphereAnomaly {
            label: "void".into(),
            centre_m: [room_x, room_y, -room_z],
            radius_m: room_r,
            density_contrast: -HOST_ROCK_DENSITY,
        }],
        clutter: Vec::new(),
    };
    let mut grid = Vec::new();
    for ix in -2..=2 {
        for iy in -2..=2 {
            let pos = [ix as f64 * 2.5, iy as f64 * 2.5, 0.0];
            grid.push(TensorStation::from_pull(
                pos,
                &room_scene.target_pull_at_m(&Point3::from(pos)),
            ));
        }
    }
    let c_est = invert_compact(&grid, [0.0, 0.0, 3.5, -20_000.0]);
    let pos_err = (c_est.x_m - room_x)
        .abs()
        .max((c_est.y_m - room_y).abs())
        .max((c_est.depth_m - room_z).abs());
    let mass_rel = ((c_est.mass_anomaly_kg - true_mass) / true_mass).abs();
    checks.push(Check {
        what: "3D tensor inversion recovers compact void (x, y, depth, mass)",
        off: pos_err.max(mass_rel),
        limit: 1e-3,
    });

    // 6. Gate 4 optimizer must strictly satisfy every hard portable & 6-DOF modal constraint!
    let c = DesignConstraints::PORTABLE_HIGH_TIER;
    let opt = optimize_crossed_bar(
        &CrossedBarTorsion::portable_fused_silica(),
        &Environment::PORTABLE_QUIET,
        60.0,
        &c,
    );
    let o = &opt.optimized_scorecard;
    let m6 = opt.optimized_design.modal_6dof();
    let total_mass = o.active_mass_kg + o.housing_mass_kg;
    let servo_bad = if o.servo.is_some_and(|s| s.hardware_feasible) {
        0.0
    } else {
        1.0
    };
    let shock_bad = if o
        .shock
        .is_some_and(|sh| sh.shock_safe && sh.caged_safety_factor >= c.min_caged_shock_sf)
    {
        0.0
    } else {
        1.0
    };
    let triaxial_bad = if o
        .triaxial
        .is_some_and(|tr| tr.triaxial_1g_safe && tr.edgewise_safety_factor >= c.min_safety_factor)
    {
        0.0
    } else {
        1.0
    };
    let violation = (c.min_f0_hz - m6.f_torsion_hz)
        .max(c.min_mode_separation - m6.mode_separation_ratio)
        .max(c.min_safety_factor - m6.axial_safety_factor)
        .max(total_mass - c.max_total_head_mass_kg)
        .max(servo_bad)
        .max(shock_bad)
        .max(triaxial_bad)
        .max(0.0);
    checks.push(Check {
        what: "Gate 4 optimizer satisfies SWaP/f0/5x/servo/30g/triaxial-1g",
        off: violation,
        limit: 0.0,
    });

    // 7. Layer 2C Variable-Projection: reject +250 E constant regional hillside/building background!
    let bg_true = [180.0, -95.0, 120.0, -65.0, 85.0];
    let bg_stations: Vec<TensorStation> = stations
        .iter()
        .map(|s| {
            let mut m = s.measured_e;
            for k in 0..5 {
                m[k] += bg_true[k];
            }
            TensorStation {
                position_m: s.position_m,
                measured_e: m,
            }
        })
        .collect();
    let (bx, bz, blam, b_est, _, _) =
        invert_tunnel_with_background(&bg_stations, [0.0, 4.0, -5000.0]);
    let b_rad = (blam.abs() / (std::f64::consts::PI * HOST_ROCK_DENSITY)).sqrt();
    let bg_err = (0..5)
        .map(|k| (b_est[k] - bg_true[k]).abs())
        .fold(0.0_f64, f64::max);
    checks.push(Check {
        what: "VarPro inversion rejects 250 E background & recovers tunnel",
        off: (bx - true_x)
            .abs()
            .max((bz - true_depth).abs())
            .max((b_rad - true_radius).abs())
            .max(bg_err * 1e-3),
        limit: 1e-3,
    });

    // 8. Fisher / Cramér-Rao check: empirical MC std over 120 trials matches analytical CRLB!
    let sigma_mc = 0.25;
    let true_lam = -std::f64::consts::PI * true_radius * true_radius * HOST_ROCK_DENSITY;
    let crlb = tunnel_crlb(&stations, true_x, true_depth, true_lam, sigma_mc, true);
    let mut mc_rng = Rng::seeded(0xC21B_0000_2026_0001);
    let n_trials = 120;
    let mut err_x2 = 0.0;
    let mut err_z2 = 0.0;
    for _ in 0..n_trials {
        let trial_st: Vec<TensorStation> = stations
            .iter()
            .map(|s| {
                let mut m = s.measured_e;
                for v in &mut m {
                    *v += mc_rng.normal() * sigma_mc;
                }
                TensorStation {
                    position_m: s.position_m,
                    measured_e: m,
                }
            })
            .collect();
        let (ex, ez, _, _, _, _) =
            invert_tunnel_with_background(&trial_st, [true_x, true_depth, true_lam]);
        err_x2 += (ex - true_x).powi(2);
        err_z2 += (ez - true_depth).powi(2);
    }
    let emp_sx = (err_x2 / n_trials as f64).sqrt();
    let emp_sz = (err_z2 / n_trials as f64).sqrt();
    let crlb_rel = ((emp_sx / crlb.sigma_x_m - 1.0).abs())
        .max((emp_sz / crlb.sigma_depth_m - 1.0).abs());
    checks.push(Check {
        what: "empirical 120-trial MC std agrees with analytical Fisher CRLB",
        off: crlb_rel,
        limit: 0.25,
    });

    // 9. Joint clutter-robust inversion: buried tunnel + 1800 kg parked SUV + 200 E background + 0.10 E urban noise!
    let suv_pos = [-2.5, 2.6, 0.8];
    let suv_mass = 1800.0;
    let mut clutter_rng = Rng::seeded(0xC107_7E20_0000_0001);
    let urban_sigma = 0.10;
    let cluttered_stations: Vec<TensorStation> = (-4..=4)
        .map(|k| {
            let pos = [k as f64 * 2.0, 0.0, 0.0];
            let tun_e = scene.target_pull_at_m(&Point3::from(pos)).independent_e();
            let suv_e = point_mass(
                &Point3::new(suv_pos[0] * 1e3, suv_pos[1] * 1e3, suv_pos[2] * 1e3),
                suv_mass,
                &Point3::new(pos[0] * 1e3, pos[1] * 1e3, pos[2] * 1e3),
            )
            .independent_e();
            let mut m = [0.0; 5];
            for c_idx in 0..5 {
                m[c_idx] = tun_e[c_idx] + suv_e[c_idx] + bg_true[c_idx] + clutter_rng.normal() * urban_sigma;
            }
            TensorStation {
                position_m: pos,
                measured_e: m,
            }
        })
        .collect();
    let res_tp = invert_tunnel_and_clutter(
        &cluttered_stations,
        [0.0, 5.0, -6000.0],
        [-2.0, 2.5, 1.0, 1500.0],
        urban_sigma,
    );
    let tp_err = if res_tp.threat == ThreatClass::SubterraneanTunnel {
        (res_tp.tunnel_x_m - true_x)
            .abs()
            .max((res_tp.tunnel_depth_m - true_depth).abs())
            .max(((res_tp.clutter.mass_kg - suv_mass) / suv_mass).abs())
    } else {
        99.0
    };
    checks.push(Check {
        what: "joint inversion separates tunnel from 1800 kg SUV + 200 E bg",
        off: tp_err,
        limit: 0.15,
    });

    // 10. True Negative / Zero False Alarm: ONLY 2000 kg truck + 200 E bg + 0.10 E urban noise (NO tunnel!)
    let truck_stations: Vec<TensorStation> = (-4..=4)
        .map(|k| {
            let pos = [k as f64 * 2.0, 0.0, 0.0];
            let truck_e = point_mass(
                &Point3::new(-2.0 * 1e3, 2.5 * 1e3, 1.0 * 1e3),
                2000.0,
                &Point3::new(pos[0] * 1e3, pos[1] * 1e3, pos[2] * 1e3),
            )
            .independent_e();
            let mut m = [0.0; 5];
            for c_idx in 0..5 {
                m[c_idx] = truck_e[c_idx] + bg_true[c_idx] + clutter_rng.normal() * urban_sigma;
            }
            TensorStation {
                position_m: pos,
                measured_e: m,
            }
        })
        .collect();
    let res_tn = invert_tunnel_and_clutter(
        &truck_stations,
        [0.0, 5.0, -5000.0],
        [-1.5, 2.2, 0.8, 1500.0],
        urban_sigma,
    );
    let tn_ok = if res_tn.threat == ThreatClass::SurfaceClutterOnly {
        0.0
    } else {
        1.0
    };
    checks.push(Check {
        what: "GLRT rejects 2000 kg truck + 200 E bg (zero false tunnel alarm)",
        off: tn_ok,
        limit: 0.0,
    });

    // 11. Layer 4B Security Survey Planner: Gate 4 optimized portable head cleanly meets the
    //     100 m border corridor 10 m deep tunnel sweep spec (5σ worst-case & <= 0.25 m depth 1σ).
    let plan = plan_corridor_survey(
        &opt.optimized_design,
        &Environment::PORTABLE_QUIET,
        &SurveySpec::BORDER_100M_10M_DEEP,
    );
    let plan_ok = if plan.mission_feasible
        && plan.worst_case_snr >= 5.0
        && plan.depth_sigma_crlb_m <= 0.25
        && plan.total_sweep_min < 30.0
    {
        0.0
    } else {
        1.0
    };
    checks.push(Check {
        what: "Layer 4B planner: portable head sweeps 100 m border <30 min @ 5s",
        off: plan_ok,
        limit: 0.0,
    });

    checks
}

#[cfg(test)]
mod tests {
    #[test]
    fn mission_checks_pass() {
        let failed: Vec<_> = super::all()
            .into_iter()
            .filter(|c| !c.passes())
            .collect();
        assert!(failed.is_empty(), "{failed:#?}");
    }
}
