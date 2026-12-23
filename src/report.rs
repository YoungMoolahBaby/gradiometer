//! Track C: Complete machine-readable JSON engineering report (`FullEngineeringReport`)
//! and one-command deliverable bundle writer (`report.json` + 4 SVG plots + `SUMMARY.md`).

use std::fmt::Write as _;
use std::path::Path;

use nalgebra::Point3;
use serde::Serialize;

use grad_core::environment::Environment;
use grad_core::gimbal::{GimbalImuSpec, ImuFeedforwardSimReport, verify_imu_feedforward_rls};
use grad_core::tolerance::Rng;
use grad_core::triaxial::{ChamberTriad, build_observation_matrix, independent_from_tensor};
use grad_core::twin::{
    DigitalTwinConfig, DigitalTwinReport, StochasticTwinConfig, StochasticTwinReport,
    run_closed_loop_twin, run_stochastic_closed_loop_twin,
};
use grad_core::variant::{GradiometerVariant, Scorecard};
use grad_mission::inversion::TensorStation;
use grad_mission::multihyp::{
    FiniteTunnelEstimate, MultiHypResult, classify_2d_survey, invert_finite_tunnel_blind,
    make_2d_grid_positions,
};
use grad_mission::optimizer::{DesignConstraints, OptimizationResult, optimize_crossed_bar};
use grad_mission::planner::{
    MobileDrivebyPlan, MultiEnvSurveyComparison, SurveySpec, compare_multi_env_corridor,
    plan_mobile_driveby_survey,
};
use grad_mission::scene::{Anomaly, SecurityScene};
use grad_mission::survey_qa::{
    RawTriaxialStation, StationGateReport, TripodTiltReport, analyze_tripod_tilt_spec,
    reconstruct_and_gate_stations,
};
use grad_mission::terrain::{
    TerrainAwareMultiHypResult, TerrainCorrectionReport, TerrainModel,
    classify_2d_survey_with_terrain, make_tripod_grid_positions, run_border_terrain_benchmark,
};
use grad_variants::crossed_bar::CrossedBarTorsion;
use grad_variants::fabrication::{
    AssemblySelfGravityReport, FabricationReport, InterChamberGravityReport, RagSelfGravityReport,
    analyze_assembly_self_gravity, analyze_rag_assembly_self_gravity,
    analyze_triaxial_inter_chamber_gravity, build_fabrication_package,
    build_rag_fabrication_package,
};
use grad_variants::rag::{RagPhysicsReport, RagStochasticDemodReport, RotatingAccelerometer};
use grad_variants::standard_portfolio;

use crate::plots::{
    svg_allan_deviation_closure, svg_multi_env_corridor_trade, svg_seismic_and_platform_asd,
    svg_terrain_subtraction_heatmap, write_svg,
};

#[derive(Debug, Clone, Serialize)]
pub struct CheckRecord {
    pub what: String,
    pub off: f64,
    pub limit: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChecksSummary {
    pub passed: usize,
    pub total: usize,
    pub all_passed: bool,
    pub items: Vec<CheckRecord>,
}

/// Complete machine-readable engineering report covering all layers & diamonds (D1–D12 + L5A–L5B).
#[derive(Debug, Clone, Serialize)]
pub struct FullEngineeringReport {
    pub suite_version: String,
    pub checks: ChecksSummary,
    pub portfolio_scorecards: Vec<Scorecard>,
    pub gate4_optimization: OptimizationResult,
    pub layer3a_crossed_bar_fab: FabricationReport,
    pub d3_assembly_self_gravity: AssemblySelfGravityReport,
    pub d8_inter_chamber_gravity: InterChamberGravityReport,
    pub layer3b_deterministic_twin: DigitalTwinReport,
    pub d7_stochastic_twin: Option<StochasticTwinReport>,
    pub d10_rag_physics_urban: RagPhysicsReport,
    pub d10b_rag_self_gravity: RagSelfGravityReport,
    pub d10_rag_stochastic_demod: RagStochasticDemodReport,
    pub d10_rag_fab: FabricationReport,
    pub layer5a_angled_multihyp: MultiHypResult,
    pub layer5a_blind_finite_tunnel: FiniteTunnelEstimate,
    pub layer5b_terrain_benchmark: TerrainCorrectionReport,
    pub d11_tripod_tilt_qa: TripodTiltReport,
    pub d11_laplace_station_gate: StationGateReport,
    pub d11_wet_soil_clear_classifier: TerrainAwareMultiHypResult,
    pub layer5b_multi_env_corridor: Vec<MultiEnvSurveyComparison>,
    pub d12_imu_feedforward_sim: ImuFeedforwardSimReport,
    pub d12_mobile_driveby_nav: Vec<MobileDrivebyPlan>,
}

/// Run the full physics verification gate across `grad-core`, `grad-variants`, and `grad-mission`.
#[must_use]
pub fn run_all_checks() -> ChecksSummary {
    let mut raw = Vec::new();
    raw.extend(grad_core::checks::all());
    raw.extend(grad_variants::checks::all());
    raw.extend(grad_mission::checks::all());
    let passed = raw.iter().filter(|c| c.passes()).count();
    let total = raw.len();
    let items = raw
        .into_iter()
        .map(|c| {
            let ok = c.passes();
            CheckRecord {
                what: c.what.to_string(),
                off: c.off,
                limit: c.limit,
                passed: ok,
            }
        })
        .collect();
    ChecksSummary {
        passed,
        total,
        all_passed: passed == total,
        items,
    }
}

/// Compute the complete, strongly-typed `FullEngineeringReport` across every layer & diamond.
#[must_use]
pub fn build_full_engineering_report(include_checks: bool) -> FullEngineeringReport {
    let checks = if include_checks {
        run_all_checks()
    } else {
        ChecksSummary {
            passed: 0,
            total: 0,
            all_passed: true,
            items: Vec::new(),
        }
    };
    build_full_engineering_report_with_checks(checks)
}

/// Build the complete `FullEngineeringReport` reusing an already-executed [`ChecksSummary`]
/// (avoids re-running the 133-check verification gate when called from `cmd_all --json`).
#[must_use]
pub fn build_full_engineering_report_with_checks(checks: ChecksSummary) -> FullEngineeringReport {

    let portfolio = standard_portfolio();
    let mut portfolio_scorecards = Vec::new();
    for v in &portfolio {
        for env in Environment::all() {
            portfolio_scorecards.push(v.evaluate(&env, env.default_dwell_s, 1_000));
        }
    }

    let seed_design = CrossedBarTorsion::portable_fused_silica();
    let opt = optimize_crossed_bar(
        &seed_design,
        &Environment::PORTABLE_QUIET,
        60.0,
        &DesignConstraints::PORTABLE_HIGH_TIER,
    );
    let d = &opt.optimized_design;
    let o = &opt.optimized_scorecard;
    let m6 = d.modal_6dof();

    let (layer3a_crossed_bar_fab, _) = build_fabrication_package(d);
    let d3_assembly_self_gravity = analyze_assembly_self_gravity(d);
    let d8_inter_chamber_gravity = analyze_triaxial_inter_chamber_gravity(d);

    let twin_cfg = DigitalTwinConfig {
        bar_length_m: d.bar_length_m,
        bar_mass_kg: d.bar_mass_kg(),
        izz_kg_m2: d.bar_inertia_zz(),
        iyy_kg_m2: d.principal_inertias()[1],
        quadrupole_kg_m2: d.quadrupole_moment(),
        kappa_mech_nm_rad: m6.kappa_total,
        f0_hz: m6.f_torsion_hz,
        q_eff: d.effective_q(),
        f_para_hz: m6.min_parasitic_hz,
        para_coupling: 1.0e-3,
        bar1_raw_mismatch: 0.02,
        enable_es_trim: true,
        actuator: d.actuator,
        dt_s: 0.005,
    };
    let layer3b_deterministic_twin = run_closed_loop_twin(
        &twin_cfg,
        35.0,
        |_| 10.48,
        |t| {
            1.0e-6
                * ((2.0 * std::f64::consts::PI * 0.4 * t).sin()
                    + (2.0 * std::f64::consts::PI * m6.min_parasitic_hz * t).sin())
        },
    )
    .expect("deterministic digital twin");

    let d7_stochastic_twin = if let (Some(ds), Some(sv)) = (o.dissipation, o.servo) {
        let mut st_base = twin_cfg;
        st_base.dt_s = 0.01;
        let q_solid = 1.0 / (1.0 / ds.q_structural + 1.0 / ds.q_ted_torsion);
        let st_cfg = StochasticTwinConfig {
            base: st_base,
            q_solid,
            damping: ds.combined_damping,
            optics: d.optical_readout,
            linear_mismatch: 1.0 / sv.derived_lin_cmrr,
            dac_bits: 24,
            dac_v_fs: 10.0,
            online_trim_calibration: true,
            n_samples: 8192,
            seed: 0xD707_2026_0000_0001,
        };
        Some(
            run_stochastic_closed_loop_twin(&st_cfg, &Environment::PORTABLE_QUIET, 10.48)
                .expect("stochastic twin"),
        )
    } else {
        None
    };

    let rag_ref = RotatingAccelerometer::ftg_precision();
    let rag_sc_q = rag_ref.evaluate(&Environment::PORTABLE_QUIET, 60.0, 1_000);
    let d10_rag_physics_urban =
        rag_ref.rag_physics_report(&Environment::PORTABLE_URBAN, 60.0, 1.0e-3);
    let d10b_rag_self_gravity = analyze_rag_assembly_self_gravity(&rag_ref);
    let d10_rag_stochastic_demod = rag_ref.simulate_disk_stochastic_demod(
        &Environment::PORTABLE_QUIET,
        10.48,
        1.0 / rag_sc_q.linear_cmrr_p95,
        0xD10_2026_0000_0002,
    );
    let (d10_rag_fab, _) = build_rag_fabrication_package(&rag_ref);

    // Layer 5A + 5B + D11 survey benchmarks
    let mut rng = Rng::seeded(0x5EC0_2026_0000_0001);
    let sigma_l5 = o.noise.total_e.max(0.02);
    let bg_wall = [180.0, -95.0, 120.0, -65.0, 85.0];
    let grid_pts = make_2d_grid_positions(5, 5, 3.0);
    let az_demo = 53.0_f64.to_radians();
    let dip_demo = 11.0_f64.to_radians();
    let angled_demo = SecurityScene {
        name: "angled_dipping_tunnel".into(),
        targets: vec![Anomaly::InfiniteTunnel {
            label: "angled_tunnel".into(),
            axis_point_m: [1.6 * az_demo.cos(), -1.6 * az_demo.sin(), -6.5],
            axis_dir: [
                az_demo.sin() * dip_demo.cos(),
                az_demo.cos() * dip_demo.cos(),
                -dip_demo.sin(),
            ],
            radius_m: 1.0,
            density_contrast: -grad_core::materials::HOST_ROCK_DENSITY,
        }],
        clutter: Vec::new(),
    };
    let build_grid = |sc: &SecurityScene, r: &mut Rng| -> Vec<TensorStation> {
        grid_pts
            .iter()
            .map(|&pos| {
                let mut m = sc.total_pull_at_m(&Point3::from(pos)).independent_e();
                for k in 0..5 {
                    m[k] += bg_wall[k] + r.normal() * sigma_l5;
                }
                TensorStation {
                    position_m: pos,
                    measured_e: m,
                }
            })
            .collect()
    };
    let layer5a_angled_multihyp = classify_2d_survey(&build_grid(&angled_demo, &mut rng), sigma_l5);
    let fin_az = 37.0_f64.to_radians();
    let fin_demo = SecurityScene {
        name: "stopped_tunnel".into(),
        targets: vec![Anomaly::TunnelSegment {
            label: "stopped".into(),
            centre_m: [1.1, -0.8, -4.8],
            axis_dir: [fin_az.sin(), fin_az.cos(), 0.0],
            radius_m: 1.0,
            half_length_m: 4.5,
            density_contrast: -grad_core::materials::HOST_ROCK_DENSITY,
        }],
        clutter: Vec::new(),
    };
    let layer5a_blind_finite_tunnel =
        invert_finite_tunnel_blind(&build_grid(&fin_demo, &mut rng));
    let layer5b_terrain_benchmark = run_border_terrain_benchmark(sigma_l5, 0x15B0_2026_0000_0001);
    let d11_tripod_tilt_qa = analyze_tripod_tilt_spec(0.017, 0.05, 1.5, 0xD110_2026_0000_0003);

    let h_cube = build_observation_matrix(&ChamberTriad::cube_corner_triads());
    let raw_6ch: Vec<RawTriaxialStation> = grid_pts
        .iter()
        .enumerate()
        .map(|(idx, &pos)| {
            let g_ind = independent_from_tensor(
                &angled_demo.total_pull_at_m(&Point3::from(pos)).eotvos(),
            ) + nalgebra::Vector5::from_column_slice(&bg_wall);
            let mut m6 = h_cube * g_ind;
            for ch in 0..6 {
                m6[ch] += rng.normal() * sigma_l5;
            }
            if idx == 12 {
                m6[0] += 50.0;
            }
            RawTriaxialStation {
                position_m: pos,
                raw_6ch_e: [m6[0], m6[1], m6[2], m6[3], m6[4], m6[5]],
            }
        })
        .collect();
    let d11_laplace_station_gate = reconstruct_and_gate_stations(&raw_6ch, sigma_l5, 5.0);

    let ter_model = TerrainModel::border_corridor_rugged();
    let tripod_grid = make_tripod_grid_positions(5, 5, 3.0, 1.0);
    let (soil_t, wall_t) = ter_model.station_tensors_by_material(&tripod_grid);
    let wet_clear: Vec<TensorStation> = tripod_grid
        .iter()
        .enumerate()
        .map(|(i, &pos)| {
            let mut m = [0.0; 5];
            for k in 0..5 {
                m[k] = 1.20 * soil_t[i][k] + wall_t[i][k] + bg_wall[k] + rng.normal() * sigma_l5;
            }
            TensorStation {
                position_m: pos,
                measured_e: m,
            }
        })
        .collect();
    let d11_wet_soil_clear_classifier =
        classify_2d_survey_with_terrain(&wet_clear, &soil_t, &wall_t, sigma_l5);

    let contenders: Vec<&dyn GradiometerVariant> = vec![
        &opt.optimized_design,
        portfolio[5].as_ref(), // rag_ftg
        portfolio[6].as_ref(), // quantum_rb87
        portfolio[7].as_ref(), // quantum_lmt4
        portfolio[8].as_ref(), // sgg_4k_squid
    ];
    let layer5b_multi_env_corridor = compare_multi_env_corridor(&contenders);
    let d12_imu_feedforward_sim = verify_imu_feedforward_rls(
        &GimbalImuSpec::NAV_GRADE_FTG,
        0.1,
        1000.0,
        10.48,
        0.015,
        0xD120_2026_0000_0001,
    );
    let d12_mobile_driveby_nav: Vec<MobileDrivebyPlan> = contenders
        .iter()
        .map(|&v| {
            plan_mobile_driveby_survey(
                v,
                &Environment::MOBILE_NAV_GIMBAL,
                1.0,
                &SurveySpec::MOBILE_DRIVEBY_SCREENING_100M,
            )
        })
        .collect();

    FullEngineeringReport {
        suite_version: format!("gradiometer-{}", env!("CARGO_PKG_VERSION")),
        checks,
        portfolio_scorecards,
        gate4_optimization: opt,
        layer3a_crossed_bar_fab,
        d3_assembly_self_gravity,
        d8_inter_chamber_gravity,
        layer3b_deterministic_twin,
        d7_stochastic_twin,
        d10_rag_physics_urban,
        d10b_rag_self_gravity,
        d10_rag_stochastic_demod,
        d10_rag_fab,
        layer5a_angled_multihyp,
        layer5a_blind_finite_tunnel,
        layer5b_terrain_benchmark,
        d11_tripod_tilt_qa,
        d11_laplace_station_gate,
        d11_wet_soil_clear_classifier,
        layer5b_multi_env_corridor,
        d12_imu_feedforward_sim,
        d12_mobile_driveby_nav,
    }
}

/// Write the complete deliverable bundle into `out_dir`:
/// - `report.json` (complete D1–D12 + L5A–L5B machine-readable schema)
/// - `01_seismic_and_noise_asd.svg`
/// - `02_stochastic_allan_closure.svg`
/// - `03_terrain_2d_heatmap.svg`
/// - `04_multi_env_corridor_trade.svg`
/// - `SUMMARY.md` (executive engineering brief with all key verified numbers)
pub fn write_report_bundle(
    report: &FullEngineeringReport,
    out_dir: &Path,
) -> Result<Vec<String>, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut written = Vec::new();

    // 1. Complete machine-readable JSON
    let json_path = out_dir.join("report.json");
    let json_str = serde_json::to_string_pretty(report).map_err(|e| e.to_string())?;
    std::fs::write(&json_path, json_str).map_err(|e| e.to_string())?;
    written.push("report.json".to_string());

    // 2. Four publication-grade pure-Rust SVG plots
    let svg1 = svg_seismic_and_platform_asd();
    write_svg(&out_dir.join("01_seismic_and_noise_asd.svg"), &svg1)?;
    written.push("01_seismic_and_noise_asd.svg".to_string());

    if let Some(st) = &report.d7_stochastic_twin {
        let note = format!(
            "81.9 s @ 100 Hz | recovered = {:.4} E (true 10.48) | blind trim err = {:.3}%",
            st.recovered_gradient_e,
            st.trim_cal_rel_err * 100.0
        );
        let svg2 = svg_allan_deviation_closure(
            &st.allan_taus_s,
            &st.allan_curve_e,
            &st.analytic_curve_e,
            &note,
        );
        write_svg(&out_dir.join("02_stochastic_allan_closure.svg"), &svg2)?;
        written.push("02_stochastic_allan_closure.svg".to_string());
    }

    let svg3 = svg_terrain_subtraction_heatmap();
    write_svg(&out_dir.join("03_terrain_2d_heatmap.svg"), &svg3)?;
    written.push("03_terrain_2d_heatmap.svg".to_string());

    let svg4 = svg_multi_env_corridor_trade(
        &report.layer5b_multi_env_corridor,
        &report.d12_mobile_driveby_nav,
    );
    write_svg(&out_dir.join("04_multi_env_corridor_trade.svg"), &svg4)?;
    written.push("04_multi_env_corridor_trade.svg".to_string());

    // 3. Executive Markdown summary
    let mut md = String::new();
    let _ = writeln!(md, "# Gradiometer Engineering Report (`{}`)\n", report.suite_version);
    if report.checks.total > 0 {
        let _ = writeln!(
            md,
            "- **Physics Verification Gate:** `{}/{}` checks passed\n",
            report.checks.passed, report.checks.total
        );
    }
    let o = &report.gate4_optimization.optimized_scorecard;
    let _ = writeln!(md, "## Primary Portable Winner: `crossed_bar_opt`");
    let _ = writeln!(
        md,
        "- **All-Up SWaP:** `{:.2} kg` ({} watertight/manifold CAD parts + `{:.2} kg` elec), `{:.1} W` power",
        report.layer3a_crossed_bar_fab.all_up_head_mass_kg,
        report.layer3a_crossed_bar_fab.parts.len(),
        report.layer3a_crossed_bar_fab.electronics_payload_kg,
        o.system_power_w.unwrap_or(0.0)
    );
    let _ = writeln!(
        md,
        "- **Quiet 60 s Floor:** `{:.4} E` | **D3 Static Self-Grav:** `{:+.4} E` | **D11 Tiltmeter Spec:** `<= {:.2} µrad`\n",
        o.noise.total_e,
        report.d3_assembly_self_gravity.static_bias_e,
        report.d11_tripod_tilt_qa.max_tiltmeter_noise_urad
    );
    let _ = writeln!(md, "## Multi-Environment 100 m Corridor Trade (10 m Deep Tunnel)");
    let _ = writeln!(
        md,
        "| Class | Quiet Tripod | Urban Tripod (D9 Tilt) | Mobile 1.0 m/s Drive-By (Nav-Gimbal+FF) |"
    );
    let _ = writeln!(md, "|---|---|---|---|");
    for row in &report.layer5b_multi_env_corridor {
        let mob = report
            .d12_mobile_driveby_nav
            .iter()
            .find(|m| m.variant_id == row.variant_id);
        let mob_str = match mob {
            Some(m) => format!(
                "{:.3} E / {:.1}σ / {:.2} m ({})",
                m.effective_noise_e,
                m.worst_case_snr,
                m.depth_sigma_crlb_m,
                if m.mission_feasible { "YES" } else { "NO" }
            ),
            None => "—".to_string(),
        };
        let _ = writeln!(
            md,
            "| `{}` | {:.3} E / {:.1}σ / {:.1} min ({}) | {:.2} E / {:.1}σ / {:.1} min ({}) | {} |",
            row.variant_id,
            row.quiet.station_noise_e,
            row.quiet.worst_case_snr,
            row.quiet.total_sweep_min,
            if row.quiet.mission_feasible { "YES" } else { "NO" },
            row.urban.station_noise_e,
            row.urban.worst_case_snr,
            row.urban.total_sweep_min,
            if row.urban.mission_feasible { "YES" } else { "NO" },
            mob_str
        );
    }
    let _ = writeln!(md, "\n## Generated Artifacts");
    for f in &written {
        let _ = writeln!(md, "- `{f}`");
    }
    let _ = writeln!(md, "- `SUMMARY.md`");
    std::fs::write(out_dir.join("SUMMARY.md"), md).map_err(|e| e.to_string())?;
    written.push("SUMMARY.md".to_string());

    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_engineering_report_serializes_and_writes_bundle_cleanly() {
        let rep = build_full_engineering_report(false);
        let json = serde_json::to_string(&rep).expect("serialize FullEngineeringReport");
        assert!(!json.contains("NaN"), "JSON report must not contain NaN");
        let parsed: serde_json::Value =
            serde_json::from_str(&json).expect("re-parse report JSON");
        assert!(parsed.get("gate4_optimization").is_some());
        assert!(parsed.get("d7_stochastic_twin").is_some());
        assert!(parsed.get("d10_rag_fab").is_some());
        assert!(parsed.get("layer5b_terrain_benchmark").is_some());
        assert!(parsed.get("d11_tripod_tilt_qa").is_some());
        assert!(parsed.get("d12_mobile_driveby_nav").is_some());

        let tmp_dir = std::env::temp_dir().join("gradiometer_track_c_bundle_test");
        let files = write_report_bundle(&rep, &tmp_dir).expect("write full bundle");
        assert_eq!(files.len(), 6);
        for f in &files {
            let body = std::fs::read_to_string(tmp_dir.join(f)).expect("read generated file");
            assert!(!body.contains("NaN"), "{f} must not contain NaN");
            if f.ends_with(".svg") {
                assert!(body.starts_with("<svg ") && body.trim_end().ends_with("</svg>"));
            }
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
