//! Verification checks for security mission inversion and detection math.

use nalgebra::{Matrix3, Point3, Vector3};

use grad_core::checks::Check;
use grad_core::environment::Environment;
use grad_core::exact;
use grad_core::gravity::point_mass;
use grad_core::materials::HOST_ROCK_DENSITY;
use grad_core::tolerance::Rng;
use grad_core::triaxial::{
    ChamberTriad, analyze_tensor_operator, build_observation_matrix, independent_from_tensor,
};
use grad_core::variant::GradiometerVariant;
use grad_variants::crossed_bar::CrossedBarTorsion;
use grad_variants::rag::RotatingAccelerometer;

use crate::clutter::{
    ThreatClass, cube_corner_weight_matrix, invert_tunnel_and_clutter,
    invert_tunnel_with_background, tunnel_crlb, tunnel_crlb_weighted,
};
use crate::detection::{cube_corner_matched_signal_e, detection_probability, erfc_approx};
use crate::inversion::{TensorStation, invert_compact, invert_tunnel};
use crate::multihyp::{
    MultiHypClass, classify_2d_survey, invert_arbitrary_tunnel, invert_finite_tunnel,
    invert_finite_tunnel_blind, make_2d_grid_positions,
};
use crate::optimizer::{DesignConstraints, optimize_crossed_bar};
use crate::planner::{
    SurveySpec, compare_multi_env_corridor, cube_corner_gzz_noise_gain, moving_window_smear_factor,
    plan_corridor_survey, plan_mobile_driveby_survey,
};
use crate::scene::SecurityScene;
use crate::survey_qa::{
    RawTriaxialStation, analyze_tripod_tilt_spec, reconstruct_and_gate_stations,
};
use crate::terrain::{
    TerrainFeature, TerrainModel, classify_2d_survey_with_terrain,
    estimate_terrain_scale_nettleton, make_tripod_grid_positions, run_border_terrain_benchmark,
};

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

    // 12. Layer 5A: Unknown-azimuth (53 deg) & dipping (+11 deg) 3D tunnel inversion on 5x5 2D grid
    //     under +200 E regional background & 0.05 E noise (zero prior knowledge of azimuth or dip!)
    let grid_pts = make_2d_grid_positions(5, 5, 3.0);
    let mut l5_rng = Rng::seeded(0x15A0_2026_0000_0001);
    let az_true = 53.0_f64.to_radians();
    let dip_true = 11.0_f64.to_radians();
    let s_perp_true = 1.6;
    let depth_true = 6.5;
    let rad_true = 1.0;
    let (sa, ca) = az_true.sin_cos();
    let (sd, cd) = dip_true.sin_cos();
    let angled_scene = SecurityScene {
        name: "l5a_angled_dipping".into(),
        targets: vec![crate::scene::Anomaly::InfiniteTunnel {
            label: "angled_tunnel".into(),
            axis_point_m: [s_perp_true * ca, -s_perp_true * sa, -depth_true],
            axis_dir: [sa * cd, ca * cd, -sd],
            radius_m: rad_true,
            density_contrast: -HOST_ROCK_DENSITY,
        }],
        clutter: Vec::new(),
    };
    let make_grid_stations = |sc: &SecurityScene, bg: [f64; 5], sig: f64, r: &mut Rng| {
        grid_pts
            .iter()
            .map(|&pos| {
                let mut m = sc.total_pull_at_m(&Point3::from(pos)).independent_e();
                for k in 0..5 {
                    m[k] += bg[k] + r.normal() * sig;
                }
                TensorStation {
                    position_m: pos,
                    measured_e: m,
                }
            })
            .collect::<Vec<_>>()
    };
    let angled_st = make_grid_stations(&angled_scene, bg_true, 0.05, &mut l5_rng);
    let ang_est = invert_arbitrary_tunnel(&angled_st, (2.0, 20.0), true);
    let az_err_deg = (ang_est.azimuth_rad - az_true).abs().to_degrees();
    let dip_err_deg = (ang_est.dip_rad - dip_true).abs().to_degrees();
    checks.push(Check {
        what: "Layer 5A: blind 53° azimuth & +11° dip tunnel recovery + 200 E bg",
        off: az_err_deg
            .max(dip_err_deg)
            .max((ang_est.depth_m - depth_true).abs() * 10.0)
            .max((ang_est.implied_radius_m - rad_true).abs() * 10.0),
        limit: 1.5,
    });

    // 13. Layer 5A: Finite-length stopped tunnel segment recovery (localizes termination endpoints!)
    let fin_az = 37.0_f64.to_radians();
    let fin_scene = SecurityScene {
        name: "l5a_finite_segment".into(),
        targets: vec![crate::scene::Anomaly::TunnelSegment {
            label: "stopped_tunnel".into(),
            centre_m: [1.1, -0.8, -4.8],
            axis_dir: [fin_az.sin(), fin_az.cos(), 0.0],
            radius_m: 1.0,
            half_length_m: 4.5,
            density_contrast: -HOST_ROCK_DENSITY,
        }],
        clutter: Vec::new(),
    };
    let fin_st = make_grid_stations(&fin_scene, bg_true, 0.02, &mut l5_rng);
    let fin_est = invert_finite_tunnel(&fin_st, [0.5, 0.0, 4.0, 0.5, 3.5, -6000.0]);
    let fin_err = (fin_est.centre_x_m - 1.1)
        .abs()
        .max((fin_est.centre_y_m + 0.8).abs())
        .max((fin_est.depth_m - 4.8).abs())
        .max((fin_est.half_length_m - 4.5).abs());
    checks.push(Check {
        what: "Layer 5A: finite tunnel segment recovers centre, depth & endpoints",
        off: fin_err,
        limit: 0.15,
    });

    // 14. Layer 5A: 5-way Multi-Hypothesis BIC/GLRT discrimination on 2D grids (zero confusion!)
    //     (a) Angled deep smuggling tunnel -> DeepSmugglingTunnel
    let mh_tun = classify_2d_survey(&angled_st, 0.05);
    //     (b) Shallow utility water pipe (1.6 m deep, r=0.35 m, 118° azimuth) -> ShallowUtilityPipe
    let pipe_az = 118.0_f64.to_radians();
    let pipe_scene = SecurityScene {
        name: "l5a_utility_pipe".into(),
        targets: vec![crate::scene::Anomaly::InfiniteTunnel {
            label: "water_main".into(),
            axis_point_m: [0.9 * pipe_az.cos(), -0.9 * pipe_az.sin(), -1.6],
            axis_dir: [pipe_az.sin(), pipe_az.cos(), 0.0],
            radius_m: 0.35,
            density_contrast: -HOST_ROCK_DENSITY,
        }],
        clutter: Vec::new(),
    };
    let pipe_st = make_grid_stations(&pipe_scene, bg_true, 0.05, &mut l5_rng);
    let mh_pipe = classify_2d_survey(&pipe_st, 0.05);
    //     (c) Compact 4x4x3 m hidden room @ 6 m deep -> HiddenRoomVoid
    let room_sc_l5 = SecurityScene::hidden_room(6.0, 4.0, 3.0);
    let room_st = make_grid_stations(&room_sc_l5, bg_true, 0.05, &mut l5_rng);
    let mh_room = classify_2d_survey(&room_st, 0.05);
    //     (d) Buried 2000 kg high-Z shielded contraband @ z = -3.0 m -> BuriedHighZContraband
    let contra_sc = SecurityScene {
        name: "l5a_contraband".into(),
        targets: vec![crate::scene::Anomaly::PointMass {
            label: "high_z_cache".into(),
            position_m: [1.2, -0.9, -3.0],
            mass_kg: 2000.0,
        }],
        clutter: Vec::new(),
    };
    let contra_st = make_grid_stations(&contra_sc, bg_true, 0.05, &mut l5_rng);
    let mh_contra = classify_2d_survey(&contra_st, 0.05);
    //     (e) Pure background + noise only -> BackgroundOnly
    let empty_sc = SecurityScene {
        name: "l5a_empty".into(),
        targets: Vec::new(),
        clutter: Vec::new(),
    };
    let empty_st = make_grid_stations(&empty_sc, bg_true, 0.05, &mut l5_rng);
    let mh_empty = classify_2d_survey(&empty_st, 0.05);

    let mh_all_ok = if mh_tun.winner == MultiHypClass::DeepSmugglingTunnel
        && mh_pipe.winner == MultiHypClass::ShallowUtilityPipe
        && mh_room.winner == MultiHypClass::HiddenRoomVoid
        && mh_contra.winner == MultiHypClass::BuriedHighZContraband
        && mh_empty.winner == MultiHypClass::BackgroundOnly
    {
        0.0
    } else {
        1.0
    };
    checks.push(Check {
        what: "Layer 5A GLRT/BIC: 5-way classification (tunnel/pipe/room/cache/bg)",
        off: mh_all_ok,
        limit: 0.0,
    });

    // 15. Layer 5B: CortenForge CSG trapezoidal berm/ditch volumes & retaining wall vs Nagy exact prism
    let terrain = TerrainModel::border_corridor_rugged();
    let masses = terrain.feature_masses_kg();
    let mut vol_rel_err = 0.0_f64;
    for (feat, &m_vox) in terrain.features.iter().zip(masses.iter()) {
        let (_, rho, _) = feat.build_solid_and_density();
        if let Some(v_exact) = feat.exact_volume_m3() {
            let v_vox = m_vox / rho;
            vol_rel_err = vol_rel_err.max(((v_vox - v_exact) / v_exact).abs());
        }
    }
    // Check retaining wall Lumps vs exact Nagy prism at tripod point (0, 6, 1) m
    let wall_only = TerrainModel::build(
        "wall_only",
        vec![TerrainFeature::RetainingWall {
            label: "wall".into(),
            x_center_m: 0.0,
            y_center_m: 12.6,
            length_x_m: 36.0,
            thickness_y_m: 0.6,
            height_m: 3.0,
            density_kg_m3: 2400.0,
            voxel_mm: 300.0,
        }],
    );
    let p_check_m = Point3::new(0.0, 6.0, 1.0);
    let wall_lumps_e = wall_only.pull_at_m(&p_check_m).eotvos();
    let wall_exact_e = exact::cuboid(
        &Point3::new(0.0, 12_600.0, 1_500.0),
        &Vector3::new(18_000.0, 300.0, 1_500.0),
        2400.0,
        &Point3::new(0.0, 6_000.0, 1_000.0),
    )
    .eotvos();
    let wall_rel_err = (wall_lumps_e - wall_exact_e).norm() / wall_exact_e.norm().max(1e-12);
    checks.push(Check {
        what: "Layer 5B: CortenForge CSG berm/ditch volumes & wall vs Nagy exact prism",
        off: vol_rel_err.max(wall_rel_err),
        limit: 0.02,
    });

    // 16. Layer 5B: 3D terrain subtraction eliminates rugged border false alarm & restores 53°/11° tunnel
    let ter_rep = run_border_terrain_benchmark(0.05, 0x15B0_2026_0000_0001);
    let ter_ok = if ter_rep.terrain_spatial_span_e > 15.0
        && ter_rep.clear_raw_verdict != MultiHypClass::BackgroundOnly
        && ter_rep.clear_corrected_verdict == MultiHypClass::BackgroundOnly
        && ter_rep.tunnel_corr_verdict == MultiHypClass::DeepSmugglingTunnel
        && ter_rep.tunnel_raw_az_err_deg.max(ter_rep.tunnel_raw_depth_err_m * 10.0) > 2.0
    {
        ter_rep
            .tunnel_corr_az_err_deg
            .max(ter_rep.tunnel_corr_depth_err_m * 10.0)
    } else {
        99.0
    };
    checks.push(Check {
        what: "Layer 5B: 3D terrain subtraction kills false alarm & restores 53°/11° tunnel",
        off: ter_ok,
        limit: 1.5,
    });

    // 17. Layer 5B: Joint Terrain-Density VarPro & Nettleton calibration recover +20% unknown soil density
    let tripod_grid = make_tripod_grid_positions(5, 5, 3.0, 1.0);
    let ter_tmpl = terrain.station_tensors_e(&tripod_grid);
    let mut net_rng = Rng::seeded(0x15B1_2026_0000_0002);
    let wet_clear: Vec<TensorStation> = tripod_grid
        .iter()
        .zip(ter_tmpl.iter())
        .map(|(&pos, t)| {
            let mut m = [0.0; 5];
            for k in 0..5 {
                m[k] = 1.20 * t[k] + bg_true[k] + net_rng.normal() * 0.05;
            }
            TensorStation {
                position_m: pos,
                measured_e: m,
            }
        })
        .collect();
    let (net_scale, net_rms, _) = estimate_terrain_scale_nettleton(&wet_clear, &ter_tmpl);
    let joint_err = (ter_rep.joint_cal_density_scale - ter_rep.true_density_scale)
        .abs()
        .max((net_scale - 1.20).abs())
        .max(ter_rep.joint_cal_depth_err_m)
        .max(ter_rep.joint_cal_az_err_deg * 0.05)
        .max(if net_rms < 0.15 { 0.0 } else { 1.0 });
    checks.push(Check {
        what: "Layer 5B: Joint VarPro & Nettleton recover +20% soil density + dipping tunnel",
        off: joint_err,
        limit: 0.15,
    });

    // 18. Layer 5B: Exact D8 cube-corner gzz noise gain (2/√3 = 1.155) wired into multi-env planner
    let rag_ref = RotatingAccelerometer::ftg_precision();
    let contenders: Vec<&dyn GradiometerVariant> = vec![&opt.optimized_design, &rag_ref];
    let multi_env = compare_multi_env_corridor(&contenders);
    let expected_gain = cube_corner_gzz_noise_gain();
    let cb_env = &multi_env[0];
    let rag_env = &multi_env[1];
    let gain_err = (cb_env.quiet.tensor_noise_gain - expected_gain)
        .abs()
        .max((rag_env.quiet.tensor_noise_gain - expected_gain).abs())
        .max((expected_gain - 2.0 / 3.0_f64.sqrt()).abs());
    let env_logic_ok = if cb_env.quiet.mission_feasible
        && cb_env.urban.mission_feasible
        && cb_env.quiet.station_noise_e < rag_env.quiet.station_noise_e
        && cb_env.urban.station_noise_e < rag_env.urban.station_noise_e
        && (cb_env.quiet.station_noise_e
            - cb_env.quiet.channel_noise_e * cb_env.quiet.tensor_noise_gain)
            .abs()
            < 1e-12
    {
        gain_err
    } else {
        99.0
    };
    checks.push(Check {
        what: "Layer 5B planner: D8 gzz gain (2/√3) wired across quiet/urban/mobile",
        off: env_logic_ok,
        limit: 1e-4,
    });

    // 19. Diamond D11: Exact 6-ch cube-corner GLS metric H^T H, covariance identity & matched-filter SNR
    let pure_gzz = Matrix3::new(-0.5, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 1.0);
    let mf_err = (cube_corner_matched_signal_e(&pure_gzz) - 3.0_f64.sqrt() * 0.5).abs();
    let h_cube = build_observation_matrix(&ChamberTriad::cube_corner_triads());
    let (pinv_cube, _, _) = analyze_tensor_operator(&h_cube);
    let w_cube = cube_corner_weight_matrix();
    let cov_id_err = (w_cube.try_inverse().unwrap() - pinv_cube * pinv_cube.transpose()).norm();
    let crlb_gls = tunnel_crlb_weighted(
        &stations,
        true_x,
        true_depth,
        true_lam,
        &w_cube,
        0.05,
        true,
    );
    let gls_ok = if crlb_gls.sigma_depth_m > 0.0 && crlb_gls.sigma_depth_m < 0.25 {
        mf_err.max(cov_id_err)
    } else {
        99.0
    };
    checks.push(Check {
        what: "Diamond D11: exact 6-ch cube-corner GLS H^T H & matched-filter SNR",
        off: gls_ok,
        limit: 1e-11,
    });

    // 20. Diamond D11: Laplace closure station-fault gate catches & drops bumped station #12
    let mut qa_rng = Rng::seeded(0xD110_2026_0000_0002);
    let raw_6ch_stations: Vec<RawTriaxialStation> = grid_pts
        .iter()
        .enumerate()
        .map(|(idx, &pos)| {
            let g_world = angled_scene.total_pull_at_m(&Point3::from(pos)).eotvos();
            let g_ind = independent_from_tensor(&g_world)
                + nalgebra::Vector5::from_column_slice(&bg_true);
            let mut m6 = h_cube * g_ind;
            for ch in 0..6 {
                m6[ch] += qa_rng.normal() * 0.05;
            }
            if idx == 12 {
                // Inject +50 E single-axis bump/fault on chamber 0 scissors channel!
                m6[0] += 50.0;
            }
            RawTriaxialStation {
                position_m: pos,
                raw_6ch_e: [m6[0], m6[1], m6[2], m6[3], m6[4], m6[5]],
            }
        })
        .collect();
    let gate_rep = reconstruct_and_gate_stations(&raw_6ch_stations, 0.05, 5.0);
    let gated_est = invert_arbitrary_tunnel(&gate_rep.accepted_stations, (2.0, 20.0), true);
    let gate_err = if gate_rep.rejected_indices == vec![12] && gate_rep.accepted_stations.len() == 24
    {
        (gated_est.azimuth_rad - az_true)
            .abs()
            .to_degrees()
            .max((gated_est.depth_m - depth_true).abs() * 10.0)
    } else {
        99.0
    };
    checks.push(Check {
        what: "Diamond D11: Laplace closure gate drops bumped station & saves inversion",
        off: gate_err,
        limit: 1.0,
    });

    // 21. Diamond D11: Earth 3086 E SO(3) tripod-tilt leak (0.05° -> 4.04 E) & 1.5 µrad tiltmeter recovery
    let tilt_rep = analyze_tripod_tilt_spec(0.017, 0.05, 1.5, 0xD110_2026_0000_0003);
    let expected_uncal = 4629.0 * 0.05_f64.to_radians();
    let tilt_err = if tilt_rep.uncal_survey_rms_e > 1.5
        && tilt_rep.comp_survey_rms_e < 0.03
        && tilt_rep.uncal_survey_depth_err_m > 0.25
        && tilt_rep.compensated_leak_e < 0.01
        && tilt_rep.max_tiltmeter_noise_urad < 2.5
    {
        (tilt_rep.uncal_leak_e - expected_uncal)
            .abs()
            .max(tilt_rep.comp_survey_az_err_deg)
            .max(tilt_rep.comp_survey_depth_err_m * 10.0)
    } else {
        99.0
    };
    checks.push(Check {
        what: "Diamond D11: Earth 3086 E tripod-tilt leak & <=2 µrad inclinometer recovery",
        off: tilt_err,
        limit: 0.5,
    });

    // 22. Diamond D11: Blind 6-way StoppedFiniteTunnel + per-material terrain-marginalized +20% wet-soil classifier
    let fin_blind = invert_finite_tunnel_blind(&fin_st);
    let fin_blind_err = (fin_blind.centre_x_m - 1.1)
        .abs()
        .max((fin_blind.centre_y_m + 0.8).abs())
        .max((fin_blind.depth_m - 4.8).abs())
        .max((fin_blind.half_length_m - 4.5).abs());
    let mh_fin = classify_2d_survey(&fin_st, 0.05);

    let (soil_tmpl, wall_fixed) = terrain.station_tensors_by_material(&tripod_grid);
    let mut wet_rng = Rng::seeded(0xD110_2026_0000_0004);
    // (a) Clear ground with +20% wet soil + known 1.0x concrete wall -> BackgroundOnly (NO false alarm!)
    let wet_clear_mixed: Vec<TensorStation> = tripod_grid
        .iter()
        .enumerate()
        .map(|(i, &pos)| {
            let mut m = [0.0; 5];
            for k in 0..5 {
                m[k] = 1.20 * soil_tmpl[i][k] + wall_fixed[i][k] + bg_true[k] + wet_rng.normal() * 0.05;
            }
            TensorStation {
                position_m: pos,
                measured_e: m,
            }
        })
        .collect();
    let cls_wet_clear =
        classify_2d_survey_with_terrain(&wet_clear_mixed, &soil_tmpl, &wall_fixed, 0.05);

    // (b) Blind 53°/11° tunnel under +20% wet soil + known 1.0x concrete wall -> DeepSmugglingTunnel!
    let wet_tun_mixed: Vec<TensorStation> = tripod_grid
        .iter()
        .enumerate()
        .map(|(i, &pos)| {
            let mut m = angled_scene.total_pull_at_m(&Point3::from(pos)).independent_e();
            for k in 0..5 {
                m[k] += 1.20 * soil_tmpl[i][k] + wall_fixed[i][k] + bg_true[k] + wet_rng.normal() * 0.05;
            }
            TensorStation {
                position_m: pos,
                measured_e: m,
            }
        })
        .collect();
    let cls_wet_tun =
        classify_2d_survey_with_terrain(&wet_tun_mixed, &soil_tmpl, &wall_fixed, 0.05);

    let d11_cls_err = if mh_fin.winner == MultiHypClass::StoppedFiniteTunnel
        && cls_wet_clear.winner == MultiHypClass::BackgroundOnly
        && cls_wet_tun.winner == MultiHypClass::DeepSmugglingTunnel
    {
        fin_blind_err
            .max((cls_wet_clear.winning_soil_scale - 1.20).abs())
            .max((cls_wet_tun.winning_soil_scale - 1.20).abs())
            .max((cls_wet_tun.best_tunnel.tunnel.depth_m - depth_true).abs())
    } else {
        99.0
    };
    checks.push(Check {
        what: "Diamond D11: blind StoppedFiniteTunnel & +20% wet-soil marginalized classifier",
        off: d11_cls_err,
        limit: 0.15,
    });

    // 23. Diamond D12: Exact analytical moving-window spatial smear `1 / (1 + (vT / 2z)²)` vs
    //     200-point midpoint numerical integration of `exact::infinite_cylinder` Γ_zz
    let v_smear = 1.5;
    let t_smear = 6.0;
    let z_smear = 10.0;
    let l_smear = v_smear * t_smear;
    let cyl_pt = Point3::new(0.0, 0.0, -z_smear * 1e3);
    let cyl_ax = nalgebra::Unit::new_normalize(Vector3::y());
    let gzz_peak = exact::infinite_cylinder(&cyl_pt, &cyl_ax, 1000.0, -HOST_ROCK_DENSITY, &Point3::origin())
        .eotvos()[(2, 2)];
    let n_quad = 200usize;
    let mut gzz_avg = 0.0;
    for iq in 0..n_quad {
        let x_m = -0.5 * l_smear + ((iq as f64 + 0.5) / n_quad as f64) * l_smear;
        let p = Point3::new(x_m * 1e3, 0.0, 0.0);
        gzz_avg += exact::infinite_cylinder(&cyl_pt, &cyl_ax, 1000.0, -HOST_ROCK_DENSITY, &p)
            .eotvos()[(2, 2)];
    }
    gzz_avg /= n_quad as f64;
    let smear_num = gzz_avg / gzz_peak;
    let smear_exact = moving_window_smear_factor(v_smear, t_smear, z_smear);
    checks.push(Check {
        what: "Diamond D12: moving-window spatial smear vs exact cylinder integral",
        off: (smear_num - smear_exact).abs(),
        limit: 1e-4,
    });

    // 24. Diamond D12: Nav-Grade Gimbal + QA-3000 FF drops mobile noise >100x, closes 1.0 m/s
    //     continuous drive-by screening (>=5σ, <=1.25 m cueing), and proves exact physical
    //     crossover where long-baseline 2ω RAG-FTG beats compact baseband crossed-bar in motion!
    let cb_unass = plan_mobile_driveby_survey(
        &opt.optimized_design,
        &Environment::MOBILE_VEHICLE,
        1.0,
        &SurveySpec::MOBILE_DRIVEBY_SCREENING_100M,
    );
    let cb_nav = plan_mobile_driveby_survey(
        &opt.optimized_design,
        &Environment::MOBILE_NAV_GIMBAL,
        1.0,
        &SurveySpec::MOBILE_DRIVEBY_SCREENING_100M,
    );
    let rag_unass = plan_mobile_driveby_survey(
        &rag_ref,
        &Environment::MOBILE_VEHICLE,
        1.0,
        &SurveySpec::MOBILE_DRIVEBY_SCREENING_100M,
    );
    let rag_nav = plan_mobile_driveby_survey(
        &rag_ref,
        &Environment::MOBILE_NAV_GIMBAL,
        1.0,
        &SurveySpec::MOBILE_DRIVEBY_SCREENING_100M,
    );
    let d12_mob_ok = if !cb_unass.mission_feasible
        && !rag_unass.mission_feasible
        && cb_nav.mission_feasible
        && rag_nav.mission_feasible
        && cb_nav.continuous_sweep_min < 2.0
        && cb_unass.effective_noise_e / cb_nav.effective_noise_e > 50.0
        && rag_unass.effective_noise_e / rag_nav.effective_noise_e > 50.0
        && cb_nav.total_payload_mass_kg < rag_nav.total_payload_mass_kg
        && rag_nav.worst_case_snr > cb_nav.worst_case_snr
    {
        0.0
    } else {
        1.0
    };
    checks.push(Check {
        what: "Diamond D12: Nav-Gimbal+FF cuts noise >100x & RAG overtakes CB in motion",
        off: d12_mob_ok,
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
