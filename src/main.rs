//! Gradiometer engineering CLI (Track C subcommand suite):
//! - `gradiometer` / `gradiometer all` : full verified suite (all checks, trade, opt, twin, fab, survey)
//! - `gradiometer check`               : 133/133 physics verification gate only
//! - `gradiometer trade`               : target signals + 6-class architecture trade study
//! - `gradiometer optimize`            : Gate 4 constrained optimization + D1–D9 reports
//! - `gradiometer twin`                : Layer 3B + D7 stochastic MuJoCo twin + D12 RLS feedforward
//! - `gradiometer fab [out_dir]`       : Layer 3A + D6 + D3 + D10b CAD BOM validation (+ optional export)
//! - `gradiometer survey`              : Layers 2C, 4B, 5A, 5B, D11, D12 terrain/QA/multi-env/mobile trade
//! - `gradiometer report <out_dir>`    : full deliverable bundle (`report.json`, 4 SVG plots, `SUMMARY.md`)
//!
//! Backward-compatible flags on `all` (or bare `gradiometer`):
//! - `--json <path>`   dump complete D1–D12 + L5A–L5B machine-readable JSON report
//! - `--fab <dir>`     export Layer 3A + D10b watertight STL + 3MF BOM & assemblies
//! - `--stl <dir>`     export CortenForge `Solid` meshes of top variants
//! - `--plots <dir>`   export all 4 pure-Rust SVG engineering plots

use std::path::{Path, PathBuf};

use grad_core::dissipation::{VacuumSystemSpec, analyze_vacuum_lifetime};
use grad_core::environment::Environment;
use grad_core::fem::{
    mujoco_verify_torsion_freq_hz, validate_flexure_with_tet10_fem,
    validate_root_stress_with_tet10_fem,
};
use grad_core::gimbal::{GimbalImuSpec, verify_imu_feedforward_rls};
use grad_core::gravity::point_mass;
use grad_core::magnetics::{MagneticShieldSpec, analyze_crossed_bar_magnetics};
use grad_core::materials::FUSED_SILICA;
use grad_core::seismic::{nhnm_asd, nlnm_asd};
use grad_core::thermal::{ThermalEnclosureSpec, analyze_crossed_bar_thermal};
use grad_core::tolerance::Rng;
use grad_core::twin::{
    DigitalTwinConfig, StochasticTwinConfig, run_closed_loop_twin, run_stochastic_closed_loop_twin,
};
use grad_core::variant::{GradiometerVariant, export_solid_stl};
use grad_mission::clutter::invert_tunnel_and_clutter;
use grad_mission::detection::{evaluate_detection, max_detection_depth_m};
use grad_mission::inversion::{TensorStation, invert_tunnel};
use grad_mission::multihyp::{
    classify_2d_survey, invert_finite_tunnel_blind, make_2d_grid_positions,
};
use grad_mission::optimizer::{DesignConstraints, OptimizationResult, optimize_crossed_bar};
use grad_mission::planner::{
    SurveySpec, compare_multi_env_corridor, plan_corridor_survey, plan_mobile_driveby_survey,
};
use grad_mission::scene::SecurityScene;
use grad_mission::survey_qa::{
    RawTriaxialStation, analyze_tripod_tilt_spec, reconstruct_and_gate_stations,
};
use grad_mission::terrain::{
    TerrainModel, classify_2d_survey_with_terrain, make_tripod_grid_positions,
    run_border_terrain_benchmark,
};
use grad_variants::crossed_bar::CrossedBarTorsion;
use grad_variants::fabrication::{
    analyze_assembly_self_gravity, analyze_rag_assembly_self_gravity,
    analyze_triaxial_inter_chamber_gravity, build_fabrication_package,
    build_rag_fabrication_package, export_fabrication_package,
};
use grad_variants::rag::RotatingAccelerometer;
use grad_variants::standard_portfolio;
use gradiometer::report::{build_full_engineering_report, run_all_checks, write_report_bundle};
use nalgebra::Point3;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let subcmd = args
        .get(1)
        .filter(|s| !s.starts_with('-'))
        .map(String::as_str);

    if args.iter().any(|a| a == "-h" || a == "--help") || subcmd == Some("help") {
        print_usage();
        return;
    }

    match subcmd {
        Some("check") => cmd_check(),
        Some("trade") => cmd_trade(),
        Some("optimize") => {
            let opt = run_gate4_opt();
            print_optimize_reports(&opt);
        }
        Some("twin") => {
            let opt = run_gate4_opt();
            print_twin_reports(&opt);
        }
        Some("fab") => {
            let opt = run_gate4_opt();
            let out_dir = args
                .get(2)
                .filter(|s| !s.starts_with('-'))
                .map(PathBuf::from)
                .or_else(|| flag_value(&args, "--fab").map(PathBuf::from));
            print_fab_reports(&opt, out_dir.as_deref());
        }
        Some("survey") => {
            let opt = run_gate4_opt();
            print_survey_reports(&opt);
        }
        Some("report") => {
            let out_dir = args
                .get(2)
                .filter(|s| !s.starts_with('-'))
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("out_report"));
            cmd_report(&out_dir);
        }
        None | Some("all") => cmd_all(&args),
        Some(other) => {
            eprintln!("Unknown subcommand: {other}\n");
            print_usage();
            std::process::exit(2);
        }
    }
}

fn print_usage() {
    println!(
        "gradiometer — Pure-Rust High-Tier Gravity Gradiometer Engineering Suite\n\
         \n\
         USAGE:\n\
           gradiometer [SUBCOMMAND] [OPTIONS]\n\
         \n\
         SUBCOMMANDS:\n\
           all                 Full verified suite (default when omitted)\n\
           check               Run 133/133 physics verification gate only\n\
           trade               Target signals + 6-class architecture trade study\n\
           optimize            Gate 4 constrained optimization + D1–D9 reports\n\
           twin                Layer 3B + D7 stochastic MuJoCo twin + D12 RLS feedforward\n\
           fab [out_dir]       Layer 3A + D6 + D3 + D10b BOM/CAD check (+ optional STL/3MF export)\n\
           survey              Layers 2C, 4B, 5A, 5B, D11, D12 terrain/QA/multi-env/mobile trade\n\
           report <out_dir>    Write complete deliverable bundle (report.json + 4 SVGs + SUMMARY.md)\n\
         \n\
         OPTIONS (for `all` or bare `gradiometer`):\n\
           --json <path>       Write complete D1–D12 + L5A–L5B machine-readable JSON report\n\
           --fab <dir>         Export Layer 3A + D10b watertight STL + 3MF BOM & assemblies\n\
           --stl <dir>         Export CortenForge Solid STL meshes of top variants\n\
           --plots <dir>       Write all 4 pure-Rust SVG engineering plots into <dir>"
    );
}

fn cmd_check() {
    let summary = run_all_checks();
    println!(
        "=== Physics Checks ({}/{} passed) ===",
        summary.passed, summary.total
    );
    for c in &summary.items {
        let tag = if c.passed { "ok  " } else { "FAIL" };
        println!("  {tag} {:<62} {:.1e} / {:.1e}", c.what, c.off, c.limit);
    }
    if !summary.all_passed {
        eprintln!("ABORT: physics checks failed.");
        std::process::exit(1);
    }
}

fn cmd_trade() {
    println!("\n=== Security Target Signals (|Γ_zz| in Eotvos at 3, 5, 10 m) ===");
    for (label, vals) in [
        (
            "2 m dia horizontal tunnel (exact 2D line)",
            [3.0, 5.0, 10.0].map(|d| {
                SecurityScene::smuggling_tunnel(d, 1.0)
                    .target_pull_at_m(&Point3::origin())
                    .eotvos()[(2, 2)]
                    .abs()
            }),
        ),
        (
            "4x4x3 m hidden room (exact 3D cuboid)",
            [3.0, 5.0, 10.0].map(|d| {
                SecurityScene::hidden_room(d, 4.0, 3.0)
                    .target_pull_at_m(&Point3::origin())
                    .eotvos()[(2, 2)]
                    .abs()
            }),
        ),
        (
            "500 kg shielded high-Z contraband (lateral)",
            [3.0, 5.0, 10.0].map(|d| {
                SecurityScene::shielded_contraband(d, 500.0)
                    .target_pull_at_m(&Point3::origin())
                    .eotvos()[(0, 0)]
                    .abs()
            }),
        ),
    ] {
        println!(
            "  {label:<44} {:7.1} E {:7.1} E {:7.2} E",
            vals[0], vals[1], vals[2]
        );
    }

    println!("\n=== Diamond D4: USGS Peterson (1993) Seismic Ground Acceleration ASD ===");
    println!(
        "  0.03 Hz trough: NLNM={:.2e} | NHNM={:.2e} m/s²/√Hz  ||  0.15 Hz microseism: NLNM={:.2e} | NHNM={:.2e}",
        nlnm_asd(0.03),
        nhnm_asd(0.03),
        nlnm_asd(0.15),
        nhnm_asd(0.15)
    );
    println!(
        "  0.30 Hz sensor: NLNM={:.2e} | NHNM={:.2e} m/s²/√Hz  ||  1.00 Hz RAG carrier: NLNM={:.2e} | NHNM={:.2e}",
        nlnm_asd(0.30),
        nhnm_asd(0.30),
        nlnm_asd(1.00),
        nhnm_asd(1.00)
    );

    let portfolio = standard_portfolio();
    for env in Environment::all() {
        println!(
            "\n=== Deployment: {} (dwell = {:.0} s) ===",
            env.name, env.default_dwell_s
        );
        println!(
            "  {:<20} {:>6} {:>7} {:>8} {:>9} {:>8} {:>8} {:>8} {:>9} {:>6}",
            "variant",
            "f0 Hz",
            "sag mm",
            "10E disp",
            "tot E",
            "therm E",
            "drift E",
            "vib E",
            "5s tun m",
            "limit"
        );
        for v in &portfolio {
            let sc = v.evaluate(&env, env.default_dwell_s, 1_500);
            let vib_e = sc.noise.linear_vib_e.hypot(sc.noise.angular_vib_e);
            let max_tun = max_detection_depth_m(
                sc.channel,
                sc.noise.total_e,
                5.0,
                1.5,
                40.0,
                |d| SecurityScene::smuggling_tunnel(d, 1.0),
            );
            println!(
                "  {:<20} {:>6.2} {:>7.3} {:>8.1e} {:>9.3} {:>8.3} {:>8.3} {:>8.3} {:>8.1}m {:>6}",
                sc.variant_id,
                sc.f0_hz,
                sc.static_sag_mm,
                sc.disp_10e_m,
                sc.noise.total_e,
                sc.noise.thermal_e,
                sc.noise.thermal_drift_e,
                vib_e,
                max_tun,
                sc.noise.bottleneck()
            );
        }
    }
}

fn run_gate4_opt() -> OptimizationResult {
    optimize_crossed_bar(
        &CrossedBarTorsion::portable_fused_silica(),
        &Environment::PORTABLE_QUIET,
        60.0,
        &DesignConstraints::PORTABLE_HIGH_TIER,
    )
}

fn print_optimize_reports(opt: &OptimizationResult) {
    println!("\n=== Gate 4 Joint Optimization (Portable Quiet, 60 s dwell, <= 18 kg true all-up SWaP) ===");
    let b = &opt.baseline_scorecard;
    let o = &opt.optimized_scorecard;
    let d = &opt.optimized_design;
    println!(
        "  Baseline : {:.4} E (L={:.2} m, f0={:.2} Hz, Q={:.1e}, mass={:.2} kg, bottleneck={})",
        b.noise.total_e,
        b.baseline_m,
        b.f0_hz,
        b.q_factor,
        b.active_mass_kg + b.housing_mass_kg,
        b.noise.bottleneck()
    );
    println!(
        "  Optimized: {:.4} E (L={:.3} m, bob={:.0} g, ribbon={:.1}x{:.2}x{:.3} mm, f0={:.2} Hz, SF={:.1}, mass={:.2} kg, evals={})",
        o.noise.total_e,
        d.bar_length_m,
        d.end_mass_kg * 1e3,
        d.ribbon_height_mm,
        d.ribbon_width_mm,
        d.ribbon_thickness_mm,
        o.f0_hz,
        o.stress_safety_factor,
        o.active_mass_kg + o.housing_mass_kg,
        opt.evaluations
    );
    let max_tun_opt = max_detection_depth_m(
        o.channel,
        o.noise.total_e,
        5.0,
        1.5,
        60.0,
        |depth| SecurityScene::smuggling_tunnel(depth, 1.0),
    );
    let max_room_opt = max_detection_depth_m(
        o.channel,
        o.noise.total_e,
        5.0,
        2.5,
        40.0,
        |depth| SecurityScene::hidden_room(depth, 4.0, 3.0),
    );
    let det_10m = evaluate_detection(o, &SecurityScene::smuggling_tunnel(10.0, 1.0));
    println!(
        "  5-sigma max depth: 2 m tunnel = {max_tun_opt:.1} m | 4x4x3 m room = {max_room_opt:.1} m | 10 m tunnel SNR = {:.1} (Pd={:.4})",
        det_10m.snr, det_10m.pd_at_pfa_1e4
    );

    println!("\n=== Layer 2A: CortenForge Tet10 FEM, MuJoCo & 6-DOF Modal Verification ===");
    let fem = validate_flexure_with_tet10_fem(10.0, 2.5, 0.5, &FUSED_SILICA);
    println!(
        "  Tet10 3D FEM ({} tets, {} verts) on 10x2.5x0.5 mm Fused Silica coupon:",
        fem.n_tets, fem.n_vertices
    );
    println!(
        "    Bending : FEM={:.1} N/m vs Timoshenko-plate={:.1} N/m (diff {:.2}%)",
        fem.fem_bending_n_per_m,
        fem.analytic_bending_n_per_m,
        fem.bending_rel_diff * 100.0
    );
    println!(
        "    Torsion : FEM={:.3} vs Vlasov-clamped={:.3} N·m/rad (diff {:.2}%; Roark-free={:.3}, +{:.1}% warping)",
        fem.fem_torsion_nm_per_rad,
        fem.vlasov_clamped_torsion_nm_per_rad,
        fem.torsion_vs_vlasov_rel_diff * 100.0,
        fem.roark_free_torsion_nm_per_rad,
        (fem.fem_torsion_nm_per_rad / fem.roark_free_torsion_nm_per_rad - 1.0) * 100.0
    );
    let m6 = d.modal_6dof();
    let f_mj = mujoco_verify_torsion_freq_hz(m6.kappa_total, d.bar_inertia_zz(), d.bar_mass_kg())
        .expect("MuJoCo verification");
    println!(
        "  Optimized Crossed-Bar 6-DOF modes (warping x{:.3}, Q-dilution x{:.2}):",
        m6.warping_factor, m6.q_dilution
    );
    println!(
        "    Torsion (sensing) = {:.4} Hz (MuJoCo RK4 = {:.4} Hz, err {:.2e})",
        m6.f_torsion_hz,
        f_mj,
        (f_mj / m6.f_torsion_hz - 1.0).abs()
    );
    println!(
        "    Parasitics        = soft [{:.2}, {:.2}] Hz | stiff [{:.2}, {:.2}] Hz | bounce {:.1} Hz (sep = {:.1}x)",
        m6.f_soft_lower_hz,
        m6.f_soft_upper_hz,
        m6.f_stiff_lower_hz,
        m6.f_stiff_upper_hz,
        m6.f_bounce_hz,
        m6.mode_separation_ratio
    );
    if let Some(sv) = o.servo {
        println!("\n=== Layer 2B: First-Principles Electrostatic Trim, Patch Noise & PID Servo ===");
        println!(
            "  Trim bias = {:.2} V (pull-in {:.2}% of κ) | dynamic range = ±{:.0} E | feasible = {}",
            sv.trim_bias_v,
            sv.pull_in_ratio * 100.0,
            sv.max_gradient_range_e,
            sv.hardware_feasible
        );
        println!(
            "  Derived CMRR (no assumed trim): lin = {:.2e} | ang = {:.2e} | DAC+patch back-action = {:.4} E",
            sv.derived_lin_cmrr, sv.derived_ang_cmrr, sv.back_action_noise_e
        );
        println!(
            "  Closed-loop PID+notch: crossover = {:.2} Hz | phase margin = {:.1} deg | parasitic GM = {:.1} dB",
            sv.crossover_hz, sv.phase_margin_deg, sv.parasitic_gain_margin_db
        );
    }
    if let Some(ds) = o.dissipation {
        let rough = d.dissipation_at(Environment::PORTABLE_QUIET.temp_k, 1.0);
        println!("\n=== Diamond D1: Real Q, Lifshitz-Roukes TED & Squeeze-Film Vacuum Budget ===");
        println!(
            "  0.85 mm gap squeeze-film amp = {:.1}x | Kn = {:.1e} @ {:.1e} Pa ({:.1e} Torr)",
            ds.squeeze_amplification, ds.knudsen_gap, ds.pressure_pa, ds.pressure_torr
        );
        println!(
            "  Q budget @ {:.1e} Pa: Q_struct={:.2e} | Q_TED(tors)={:.2e} | Q_TED(rock)={:.2e} | Q_gas={:.2e} => Q_total={:.2e}",
            ds.pressure_pa, ds.q_structural, ds.q_ted_torsion, ds.q_ted_rocking, ds.q_gas, ds.q_total
        );
        println!(
            "  Derived vacuum spec (gas <= 10% solid loss): P_max <= {:.2e} Pa ({:.2e} Torr) | Roughing 1 Pa collapses Q -> {:.0}",
            ds.required_vacuum_pa, ds.required_vacuum_torr, rough.q_total
        );
    }
    if let Some(mg) = o.magnetics {
        let unsh = analyze_crossed_bar_magnetics(
            &MagneticShieldSpec::UNSHIELDED_UNDEGAUSSED,
            d.bar_length_m,
            d.bob_radius_mm(),
            d.bar_inertia_zz(),
            d.quadrupole_moment(),
            m6.f_torsion_hz,
            500.0,
            3.0,
        );
        println!("\n=== Diamond D2: Electromagnetic Shielding, Eddy Q & Steel-SUV Spoof Rejection ===");
        println!(
            "  Dual 1 mm Mu-Metal (μr=25k): S_B = {:.0} ({:.1} dB) | B_int = {:.1} nT | Q_eddy = {:.2e} (em_clean = {})",
            mg.shielding_factor,
            mg.shielding_db,
            mg.internal_b_t * 1e9,
            mg.q_eddy,
            mg.em_clean
        );
        println!(
            "  1800 kg steel SUV @ 3 m mag spoof: {:.2e} E shielded vs {:.3} E unshielded | Un-degaussed 3 mT Invar Q_eddy -> {:.0}",
            mg.vehicle_mag_spoof_e, mg.unshielded_spoof_e, unsh.q_eddy
        );
    }
    if let (Some(op), Some(th)) = (o.optics, o.thermal) {
        let bare = analyze_crossed_bar_thermal(
            &ThermalEnclosureSpec::BARE_OXIDIZED_UNCOATED,
            &Environment::PORTABLE_QUIET,
            60.0,
            d.bar_length_m * 500.0 + d.bob_radius_mm() + 22.0,
            4.0,
            o.housing_mass_kg / 3.0,
            &d.housing_material,
            &d.flexure_material,
            &d.mass_material,
            d.bar_length_m,
            d.end_mass_kg,
            d.bob_radius_mm(),
            d.ribbon_height_mm,
            d.ribbon_width_mm,
            d.ribbon_thickness_mm,
            op.absorbed_power_w,
        );
        println!("\n=== Diamond D5: Optical Homodyne/FP Readout & Multi-Shell Thermal Enclosure ===");
        println!(
            "  1550 nm Homodyne ({:.2} mW, η=0.85): shot={:.2e} m/√Hz | tot@f0={:.2e} m/√Hz | SQL={:.3} ħ",
            op.laser_power_w * 1e3,
            op.shot_noise_m_rthz,
            op.total_disp_asd_at_f0_m_rthz,
            op.sql_product_over_hbar
        );
        println!(
            "  Readout = {:.4} E | RP back-action = {:.2e} E | P_abs = {:.1} nW | P_opt = {:.2} mW",
            op.readout_noise_e,
            op.rp_back_action_e,
            op.absorbed_power_w * 1e9,
            op.optimal_power_w * 1e3
        );
        println!(
            "  Gold vac-gap thermal cascade: τ_out={:.1} min | τ_ch={:.1} hr | τ_bar={:.1} min | 10m gust |H|={:.2e}",
            th.tau_outer_s / 60.0,
            th.tau_chamber_s / 3600.0,
            th.tau_bar_s / 60.0,
            th.gust_attenuation
        );
        println!(
            "  Derived 60 s dwell (10 K diurnal): ΔT={:.2} mK (bare {:.1} mK) | ∇T={:.3} mK | laser ΔT={:.2} µK | P_TEC={:.1} W",
            th.chamber_delta_temp_k * 1e3,
            bare.chamber_delta_temp_k * 1e3,
            th.chamber_grad_temp_k * 1e3,
            th.bar_laser_temp_rise_k * 1e6,
            th.active_power_w
        );
    }
    if let Some(sh) = o.shock {
        let root_fem = validate_root_stress_with_tet10_fem(10.0, 2.5, 0.5, &FUSED_SILICA);
        println!("\n=== Diamond D6: 30g Transit Shock, PEEK Caging, Root Tet10 FEM & True SWaP ===");
        println!(
            "  30g uncaged root stress = {:.0} MPa (SF={:.4} -> SNAPS) | caged = {:.1} MPa (SF={:.2}, stroke={:.3} mm < 0.425 mm)",
            sh.uncaged_peak_stress_mpa,
            sh.uncaged_safety_factor,
            sh.caged_peak_stress_mpa,
            sh.caged_safety_factor,
            sh.caged_stroke_mm
        );
        println!(
            "  Tet10 3D FEM clamped-root stress = {:.3} MPa vs exact 6FL/(wt²) = {:.3} MPa (diff {:.2}%)",
            root_fem.fem_root_stress_mpa,
            root_fem.analytic_root_stress_mpa,
            root_fem.rel_diff * 100.0
        );
        println!(
            "  2.5 mm Invar-36 vacuum shell: buckling SF = {:.1}x | hoop SF = {:.1}x | system power = {:.1} W | shock_safe = {}",
            sh.vacuum_buckling_sf,
            sh.vacuum_hoop_sf,
            o.system_power_w.unwrap_or(0.0),
            sh.shock_safe
        );
    }
    if let (Some(ds), Some(vl)) = (o.dissipation, o.vacuum_lifetime) {
        let peek_vl = analyze_vacuum_lifetime(
            &VacuumSystemSpec::WITH_RAW_PEEK_IN_UHV,
            d.chamber_inner_radius_mm(),
            ds.required_vacuum_pa,
        );
        println!("\n=== Diamond D9: Silica Surface-Loss Q, UHV/NEG Lifetime & Seismic Tilt-to-Horiz ===");
        println!(
            "  Gretarsson-Harry 65µm silica Q: flame-polished = {:.2e} vs as-cut ground = {:.0} ({:.0}x gain)",
            ds.q_surface_derived,
            ds.q_as_cut_comparison,
            ds.q_surface_derived / ds.q_as_cut_comparison
        );
        println!(
            "  Clean all-metal/Macor NEG: P_eq = {:.2e} Pa ({:.2e} Torr) | life = {:.1} yr (sustained={})",
            vl.equilibrium_pressure_pa,
            vl.equilibrium_pressure_torr,
            vl.neg_lifetime_years,
            vl.vacuum_sustained
        );
        println!(
            "  Counterexample (30 cm² raw PEEK in UHV): P_eq = {:.2e} Pa | life = {:.1} days (sustained={})",
            peek_vl.equilibrium_pressure_pa,
            peek_vl.neg_lifetime_years * 365.25,
            peek_vl.vacuum_sustained
        );
        println!(
            "  Tilt-to-horiz g0*θ @ 0.02 Hz: quiet={:.2e} (lin {:.2e}) | urban={:.2e} m/s²/√Hz",
            Environment::PORTABLE_QUIET.tilt_to_horiz_asd_at(0.02),
            Environment::PORTABLE_QUIET.linear_vib_asd_at(0.02),
            Environment::PORTABLE_URBAN.tilt_to_horiz_asd_at(0.02)
        );
    }
    if let Some(tr) = o.triaxial {
        let inter = analyze_triaxial_inter_chamber_gravity(d);
        println!("\n=== Diamond D8: True 3-Axis Cube-Corner Mount, Transverse-1g & Inter-Chamber Gravity ===");
        println!(
            "  Cube-corner tilt = {:.2}° (g_⊥ = {:.3} g) | flat-wise sag = {:.2} mm (CRASHES!) -> edge-wise sag = {:.3} mm (SF={:.2}, safe={})",
            tr.mount_tilt_deg,
            tr.transverse_g_fraction,
            tr.flatwise_sag_mm,
            tr.edgewise_sag_mm,
            tr.edgewise_safety_factor,
            tr.triaxial_1g_safe
        );
        println!(
            "  6->5 tensor op: κ(H) = {:.3} | Γ_zz noise gain = {:.3} | ±0.05° Earth leak: {:.2} E uncal -> {:.4} E cal | trans-1g drift = {:.5} E",
            tr.tensor_condition_number,
            tr.gzz_noise_gain,
            tr.uncalibrated_misalign_leak_e,
            tr.calibrated_misalign_leak_e,
            tr.transverse_1g_drift_e
        );
        println!(
            "  3-chamber inter-axis pull ({:.1} mm c-c, {:.2} kg/mod): ‖Γ‖={:.1} E (quad {:.1} E) | frame CTE drift: Al={:.4} / Ti={:.4} / Invar={:.5} E/K (Al asym {:.4} E/K)",
            inter.center_to_center_mm,
            inter.single_module_mass_kg,
            inter.static_inter_gradient_norm_e,
            inter.chamber0_quadrupole_bias_e,
            inter.al6061_frame_drift_e_per_k,
            inter.ti6al4v_frame_drift_e_per_k,
            inter.invar36_frame_drift_e_per_k,
            inter.al6061_asym_drift_e_per_k
        );
    }
}

fn print_twin_reports(opt: &OptimizationResult) {
    let d = &opt.optimized_design;
    let o = &opt.optimized_scorecard;
    let m6 = d.modal_6dof();

    println!("\n=== Layer 3B: 4-DOF Closed-Loop MuJoCo Digital Twin (200 Hz PID+Notch + Nonlinear ES) ===");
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
    let twin_rep = run_closed_loop_twin(
        &twin_cfg,
        35.0,
        |_| 10.48,
        |t| {
            1.0e-6
                * ((2.0 * std::f64::consts::PI * 0.4 * t).sin()
                    + (2.0 * std::f64::consts::PI * m6.min_parasitic_hz * t).sin())
        },
    )
    .expect("MuJoCo digital twin run");
    println!(
        "  35 s live run (10.48 E tunnel + 1000 E shake @ 0.4 & {:.2} Hz + 2% raw mismatch):",
        m6.min_parasitic_hz
    );
    println!(
        "    Recovered = {:.3} E (RMS err = {:.4} E) | peak tip disp = {:.2e} m | trim Vb = {:.2} V | ctrl peak = {:.2e} V | stable = {}",
        twin_rep.recovered_gradient_e,
        twin_rep.settled_rms_error_e,
        twin_rep.peak_tip_disp_m,
        twin_rep.bar1_trim_v,
        twin_rep.peak_ctrl_v,
        twin_rep.stable
    );

    if let (Some(ds), Some(sv)) = (o.dissipation, o.servo) {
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
        let st_rep =
            run_stochastic_closed_loop_twin(&st_cfg, &Environment::PORTABLE_QUIET, 10.48)
                .expect("stochastic MuJoCo digital twin");
        println!(
            "\n=== Diamond D7: Stochastic MuJoCo Twin (USGS NHNM + Brownian + D5 Optics + 24-bit DAC) ==="
        );
        println!(
            "  Blind online trim cal: Vb = {:.3} V vs oracle {:.3} V (err {:.3}%) | 24-bit DAC LSB = {:.2} µV",
            st_rep.calibrated_trim_v,
            st_rep.oracle_trim_v,
            st_rep.trim_cal_rel_err * 100.0,
            st_rep.dac_lsb_uv
        );
        println!(
            "  81.9 s stochastic run: recovered = {:.4} E (true 10.48) | Allan(2/5/10 s) = {:.4}/{:.4}/{:.4} E (analytic 5s = {:.4} E)",
            st_rep.recovered_gradient_e,
            st_rep.allan_2s_e,
            st_rep.allan_5s_e,
            st_rep.allan_10s_e,
            st_rep.analytic_5s_e
        );
        println!(
            "  Frequency-to-Time closure (0.05..0.25 Hz): Welch ASD = {:.4} vs analytic = {:.4} E/√Hz (ratio = {:.2}x, stable = {})",
            st_rep.welch_band_asd_e_rthz,
            st_rep.analytic_band_asd_e_rthz,
            st_rep.asd_closure_ratio,
            st_rep.stable
        );
    }

    let ff_sim = verify_imu_feedforward_rls(
        &GimbalImuSpec::NAV_GRADE_FTG,
        0.1,
        1000.0,
        10.48,
        0.015,
        0xD120_2026_0000_0001,
    );
    println!("\n=== Diamond D12: Time-Domain QA-3000 IMU Linear Feedforward (RLS) ===");
    println!(
        "  raw RMS = {:.1} E -> comp = {:.3} E ({:.1} dB) | recovered = {:.4} E (true 10.48, c err = {:.3}%)",
        ff_sim.raw_rms_e,
        ff_sim.compensated_rms_e,
        ff_sim.cancellation_db,
        ff_sim.recovered_gradient_e,
        ff_sim.coupling_est_rel_err * 100.0
    );
}

fn print_fab_reports(opt: &OptimizationResult, fab_dir: Option<&Path>) {
    println!("\n=== Layer 3A: Parametric CortenForge Fabrication BOM & Mesh Validation ===");
    let (fab_rep, _) = build_fabrication_package(&opt.optimized_design);
    println!(
        "  {:<20} {:>3} {:>8} {:>9} {:>21} {:>8} {:>9}",
        "part_id", "qty", "unit kg", "tot kg", "bbox (mm)", "tris", "mesh"
    );
    for p in &fab_rep.parts {
        let status = if p.is_watertight && p.is_manifold {
            "OK(wt/mf)"
        } else {
            "DEFECT"
        };
        println!(
            "  {:<20} {:>3} {:>8.3} {:>9.3} {:>6.1}x{:>5.1}x{:>5.1} {:>8} {:>9}",
            p.part_id,
            p.qty,
            p.unit_mass_kg,
            p.total_mass_kg,
            p.bbox_mm[0],
            p.bbox_mm[1],
            p.bbox_mm[2],
            p.triangles,
            status
        );
    }
    println!(
        "  BOM mech mass = {:.2} kg + {:.2} kg elec => All-Up = {:.2} kg | all_meshes_valid = {}",
        fab_rep.total_bom_mass_kg,
        fab_rep.electronics_payload_kg,
        fab_rep.all_up_head_mass_kg,
        fab_rep.all_meshes_valid
    );
    println!(
        "  Clearances: elec={:.3} mm | wall={:.1} mm | endcap={:.1} mm | ch->sh1={:.1} mm | sh1->sh2={:.1} mm | bay-bay={:.1} mm (all_clear={})",
        fab_rep.clearances.measured_electrode_gap_mm,
        fab_rep.clearances.bob_to_chamber_wall_mm,
        fab_rep.clearances.bar_to_endcap_mm,
        fab_rep.clearances.chamber_to_inner_shield_mm,
        fab_rep.clearances.inner_to_outer_shield_mm,
        fab_rep.clearances.inter_bay_shield_clearance_mm,
        fab_rep.clearances.all_clear
    );
    let d3 = analyze_assembly_self_gravity(&opt.optimized_design);
    println!("\n=== Diamond D3: True 3D Solid-to-Solid Self-Gravity (Chamber + 0.85 mm Yokes -> 3D Bar) ===");
    println!(
        "  Integrated {} source x {} bar voxels | static bias = {:+.4} E (symmetric null)",
        d3.source_voxels, d3.target_voxels, d3.static_bias_e
    );
    println!(
        "  Near-field grav negative spring = {:+.2e} N·m/rad ({:.2e} of κ_mech) | 1 µm yoke offset = {:.3} E/µm",
        d3.grav_spring_nm_rad, d3.grav_stiffness_fraction, d3.yoke_offset_e_per_um
    );
    println!(
        "  Full 3D Invar-36 assembly asymmetric CTE drift = {:.5} E/mK ({:.5} E @ 2 mK field grad)",
        d3.assembly_grad_drift_e_per_mk,
        d3.assembly_grad_drift_e_per_mk * 2.0
    );

    let rag_ref = RotatingAccelerometer::ftg_precision();
    let rag_sc_q = rag_ref.evaluate(&Environment::PORTABLE_QUIET, 60.0, 1_000);
    let rag_sc_u = rag_ref.evaluate(&Environment::PORTABLE_URBAN, 60.0, 1_000);
    let rag_sc_m = rag_ref.evaluate(&Environment::MOBILE_VEHICLE, 10.0, 1_000);
    let rag_ph = rag_ref.rag_physics_report(&Environment::PORTABLE_URBAN, 60.0, 1.0e-3);
    let rag_sg = analyze_rag_assembly_self_gravity(&rag_ref);
    let rag_st = rag_ref.simulate_disk_stochastic_demod(
        &Environment::PORTABLE_QUIET,
        10.48,
        1.0 / rag_sc_q.linear_cmrr_p95,
        0xD10_2026_0000_0002,
    );
    let (rag_fab, _) = build_rag_fabrication_package(&rag_ref);
    println!("\n=== Diamond D10+D10b: Hardened 3-Disk Umbrella RAG-FTG Physics, 3D Self-Grav & SWaP ===");
    println!(
        "  54.74° 1ω rebalance = {:.3} N/mass ({:.2} W coil heat) | k2 2ω rect bias = {:.0} E -> oven drift = {:.4} E",
        rag_ph.rebalance_force_1w_n,
        rag_ph.coil_joule_heat_w,
        rag_ph.k2_rectification_bias_e,
        rag_ph.k2_thermal_drift_e
    );
    println!(
        "  Derived 1ω self-cal CMRR (no trim_factor): lin = {:.2e} | ang = {:.2e} | Si Q_tot = {:.2e}",
        rag_ph.derived_lin_cmrr, rag_ph.derived_ang_cmrr, rag_ph.q_total_silicon
    );
    println!(
        "  Dual 1.5 mm Mu-Metal S_B = {:.0} -> SUV spoof {:.2e} E (unshielded {:.1} E)",
        rag_ph.shield_factor_sb, rag_ph.suv_mag_spoof_e, rag_ph.suv_mag_spoof_unshielded_e
    );
    println!(
        "  3D Lumps RAG self-grav ({} vox): sym 2ω = {:.4} E | ovality = {:.2} E/mm | Invar drift = {:.5} E/mK",
        rag_sg.source_voxels,
        rag_sg.symmetric_2w_bias_e,
        rag_sg.ovality_2w_e_per_mm,
        rag_sg.housing_grad_drift_e_per_mk
    );
    println!(
        "  Stochastic 2ω demod: recovered = {:.4} E (true 10.48) | k2 err = {:.1e} | 3ω mix err = {:.1e}",
        rag_st.recovered_gxy_e,
        (rag_st.measured_k2_bias_e / rag_st.analytic_k2_bias_e - 1.0).abs(),
        (rag_st.measured_3w_heterodyne_e / rag_st.analytic_3w_heterodyne_e - 1.0).abs()
    );
    println!(
        "  True 6-part CAD BOM = {:.2} kg + {:.2} kg elec => All-Up = {:.2} kg (all_valid={}) | Power = {:.1} W",
        rag_fab.total_bom_mass_kg,
        rag_fab.electronics_payload_kg,
        rag_fab.all_up_head_mass_kg,
        rag_fab.all_meshes_valid,
        rag_ph.system_power_w
    );
    println!(
        "  Hardened RAG floors (1ω/3ω heterodyne + g0*θ tilt): Quiet={:.3} E | Urban={:.3} E | Mobile(10s)={:.2} E",
        rag_sc_q.noise.total_e, rag_sc_u.noise.total_e, rag_sc_m.noise.total_e
    );

    if let Some(dir) = fab_dir {
        match export_fabrication_package(&opt.optimized_design, dir) {
            Ok(rep) => println!(
                "\nExported Layer 3A + D10b fabrication package ({} BOM parts STL+3MF + 3-chamber + RAG) to {}",
                rep.parts.len(),
                dir.display()
            ),
            Err(e) => {
                eprintln!("Fabrication export failed: {e}");
                std::process::exit(1);
            }
        }
    }
}

fn print_survey_reports(opt: &OptimizationResult) {
    let o = &opt.optimized_scorecard;
    let portfolio = standard_portfolio();

    println!("\n=== Full-Tensor 3D Tunnel Localization Demo (9 stations x 2 m spacing) ===");
    let true_x = 1.4;
    let true_depth = 8.5;
    let true_r = 1.0;
    let mut demo_scene = SecurityScene::smuggling_tunnel(true_depth, true_r);
    if let grad_mission::scene::Anomaly::InfiniteTunnel { axis_point_m, .. } =
        &mut demo_scene.targets[0]
    {
        axis_point_m[0] = true_x;
    }
    let mut rng = Rng::seeded(0x5EC0_2026_0000_0001);
    let stations: Vec<TensorStation> = (-4..=4)
        .map(|k| {
            let pos = [k as f64 * 2.0, 0.0, 0.0];
            let mut st = TensorStation::from_pull(pos, &demo_scene.target_pull_at_m(&Point3::from(pos)));
            for v in &mut st.measured_e {
                *v += rng.normal() * o.noise.total_e;
            }
            st
        })
        .collect();
    let inv = invert_tunnel(&stations, [0.0, 5.0, -5000.0]);
    println!(
        "  True : x={true_x:+.2} m, depth={true_depth:.2} m, radius={true_r:.2} m (noise sigma={:.4} E)",
        o.noise.total_e
    );
    println!(
        "  Est  : x={:+.2} m, depth={:.2} m, radius={:.2} m (fit RMS={:.4} E in {} iters)",
        inv.x_m, inv.depth_m, inv.implied_radius_m, inv.rms_residual_e, inv.iterations
    );

    println!("\n=== Layer 2C: Clutter-Robust Urban Survey (Tunnel + 1800 kg SUV + 200 E Wall Bg) ===");
    let urban_sc = opt
        .optimized_design
        .evaluate(&Environment::PORTABLE_URBAN, 60.0, 1_000);
    let urban_sigma = urban_sc.noise.total_e;
    let bg_wall = [180.0, -95.0, 120.0, -65.0, 85.0];
    let suv = [-2.5, 2.6, 0.8];
    let cluttered_st: Vec<TensorStation> = (-4..=4)
        .map(|k| {
            let pos = [k as f64 * 2.0, 0.0, 0.0];
            let tun_e = demo_scene.target_pull_at_m(&Point3::from(pos)).independent_e();
            let suv_e = point_mass(
                &Point3::new(suv[0] * 1e3, suv[1] * 1e3, suv[2] * 1e3),
                1800.0,
                &Point3::new(pos[0] * 1e3, pos[1] * 1e3, pos[2] * 1e3),
            )
            .independent_e();
            let mut m = [0.0; 5];
            for idx in 0..5 {
                m[idx] = tun_e[idx] + suv_e[idx] + bg_wall[idx] + rng.normal() * urban_sigma;
            }
            TensorStation {
                position_m: pos,
                measured_e: m,
            }
        })
        .collect();
    let cl_res = invert_tunnel_and_clutter(
        &cluttered_st,
        [0.0, 5.0, -5000.0],
        [-2.0, 2.4, 1.0, 1500.0],
        urban_sigma,
    );
    println!(
        "  Urban head floor = {:.4} E | Verdict = {:?} (GLRT Δχ² = {:.0}, null RMS = {:.2} E -> joint = {:.4} E)",
        urban_sigma, cl_res.threat, cl_res.glrt_delta_chi2, cl_res.null_clutter_rms_e, cl_res.joint_rms_e
    );
    println!(
        "  Tunnel est = x={:+.2}±{:.3} m, depth={:.2}±{:.3} m, r={:.2}±{:.3} m (1σ Fisher CRLB)",
        cl_res.tunnel_x_m,
        cl_res.crlb.sigma_x_m,
        cl_res.tunnel_depth_m,
        cl_res.crlb.sigma_depth_m,
        cl_res.tunnel_radius_m,
        cl_res.crlb.sigma_radius_m
    );

    println!("\n=== Layer 5A: 2D Areal Grid Blind-Azimuth/Dip, Finite Endpoints & 6-Way BIC/GLRT ===");
    let grid_pts = make_2d_grid_positions(5, 5, 3.0);
    let sigma_l5 = o.noise.total_e.max(0.02);
    let az_demo = 53.0_f64.to_radians();
    let dip_demo = 11.0_f64.to_radians();
    let angled_demo = SecurityScene {
        name: "angled_dipping_tunnel".into(),
        targets: vec![grad_mission::scene::Anomaly::InfiniteTunnel {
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
    let mh_ang = classify_2d_survey(&build_grid(&angled_demo, &mut rng), sigma_l5);
    println!(
        "  53°/11° tunnel (5x5 grid, +200 E bg): Verdict = {:?} (P={:.4}) | est az={:.2}° dip={:.2}° z={:.2} m r={:.2} m",
        mh_ang.winner,
        mh_ang.winner_posterior,
        mh_ang.best_tunnel.azimuth_rad.to_degrees(),
        mh_ang.best_tunnel.dip_rad.to_degrees(),
        mh_ang.best_tunnel.depth_m,
        mh_ang.best_tunnel.implied_radius_m
    );
    let pipe_az = 118.0_f64.to_radians();
    let pipe_demo = SecurityScene {
        name: "utility_pipe".into(),
        targets: vec![grad_mission::scene::Anomaly::InfiniteTunnel {
            label: "water_main".into(),
            axis_point_m: [0.9 * pipe_az.cos(), -0.9 * pipe_az.sin(), -1.6],
            axis_dir: [pipe_az.sin(), pipe_az.cos(), 0.0],
            radius_m: 0.35,
            density_contrast: -grad_core::materials::HOST_ROCK_DENSITY,
        }],
        clutter: Vec::new(),
    };
    let mh_pipe = classify_2d_survey(&build_grid(&pipe_demo, &mut rng), sigma_l5);
    let mh_room = classify_2d_survey(&build_grid(&SecurityScene::hidden_room(6.0, 4.0, 3.0), &mut rng), sigma_l5);
    let fin_az = 37.0_f64.to_radians();
    let fin_demo = SecurityScene {
        name: "stopped_tunnel".into(),
        targets: vec![grad_mission::scene::Anomaly::TunnelSegment {
            label: "stopped".into(),
            centre_m: [1.1, -0.8, -4.8],
            axis_dir: [fin_az.sin(), fin_az.cos(), 0.0],
            radius_m: 1.0,
            half_length_m: 4.5,
            density_contrast: -grad_core::materials::HOST_ROCK_DENSITY,
        }],
        clutter: Vec::new(),
    };
    let fin_grid = build_grid(&fin_demo, &mut rng);
    let fin_est = invert_finite_tunnel_blind(&fin_grid);
    let mh_fin = classify_2d_survey(&fin_grid, sigma_l5);
    println!(
        "  Utility pipe (1.6 m, r=0.35 m): {:?} (P={:.4}) | Hidden room (4x4x3 m @ 6 m): {:?} (P={:.4})",
        mh_pipe.winner, mh_pipe.winner_posterior, mh_room.winner, mh_room.winner_posterior
    );
    println!(
        "  Stopped finite tunnel (blind, true L/2=4.50 m, 37°): {:?} (P={:.4}) | est ({:+.2}, {:+.2}) m, z={:.2} m, az={:.1}°, L/2={:.2} m",
        mh_fin.winner,
        mh_fin.winner_posterior,
        fin_est.centre_x_m,
        fin_est.centre_y_m,
        fin_est.depth_m,
        fin_est.azimuth_rad.to_degrees(),
        fin_est.half_length_m
    );

    let ter_rep = run_border_terrain_benchmark(sigma_l5, 0x15B0_2026_0000_0001);
    println!(
        "\n=== Layer 5B: 3D CortenForge Terrain Subtraction (Berm + Ditch + Wall, {} voxels) ===",
        ter_rep.terrain_voxels
    );
    println!(
        "  Terrain grid field: peak ‖Γ‖ = {:.1} E | spatial span = {:.1} E (breaks constant B_0!)",
        ter_rep.terrain_peak_norm_e, ter_rep.terrain_spatial_span_e
    );
    println!(
        "  Clear ground (NO tunnel): Raw = {:?} (FALSE ALARM!) -> Terrain-Corrected = {:?}",
        ter_rep.clear_raw_verdict, ter_rep.clear_corrected_verdict
    );
    println!(
        "  Blind 53°/11° tunnel: Raw err = {:.1}° az / {:.2} m z -> Corrected = {:.2}° az / {:.3} m z ({:?})",
        ter_rep.tunnel_raw_az_err_deg,
        ter_rep.tunnel_raw_depth_err_m,
        ter_rep.tunnel_corr_az_err_deg,
        ter_rep.tunnel_corr_depth_err_m,
        ter_rep.tunnel_corr_verdict
    );
    println!(
        "  Unknown +20% soil density (true {:.2}x): Joint VarPro est = {:.4}x | tunnel err = {:.2}° az / {:.3} m z | +10cm LiDAR DEM RMS = {:.3} E",
        ter_rep.true_density_scale,
        ter_rep.joint_cal_density_scale,
        ter_rep.joint_cal_az_err_deg,
        ter_rep.joint_cal_depth_err_m,
        ter_rep.lidar_10cm_dem_rms_e
    );

    let tilt_rep = analyze_tripod_tilt_spec(0.017, 0.05, 1.5, 0xD110_2026_0000_0003);
    let h_cube = grad_core::triaxial::build_observation_matrix(
        &grad_core::triaxial::ChamberTriad::cube_corner_triads(),
    );
    let raw_6ch: Vec<RawTriaxialStation> = grid_pts
        .iter()
        .enumerate()
        .map(|(idx, &pos)| {
            let g_ind = grad_core::triaxial::independent_from_tensor(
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
    let gate_rep = reconstruct_and_gate_stations(&raw_6ch, sigma_l5, 5.0);
    let ter_model = TerrainModel::border_corridor_rugged();
    let tripod_grid = make_tripod_grid_positions(5, 5, 3.0, 1.0);
    let (soil_t, wall_t) = ter_model.station_tensors_by_material(&tripod_grid);
    let wet_clear_st: Vec<TensorStation> = tripod_grid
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
    let cls_wet_clear = classify_2d_survey_with_terrain(&wet_clear_st, &soil_t, &wall_t, sigma_l5);
    println!("\n=== Diamond D11: Field Survey QA (3086 E Tripod Tilt, Laplace Gate & Per-Material Terrain Classifier) ===");
    println!(
        "  Earth 3086 E tilt (4629 E/rad, 10 m tunnel): ±0.05° uncal = {:.2} E leak (RMS {:.2} E, {:.1}° az / {:.2} m z) -> 1.5 µrad = {:.4} E (RMS {:.4} E, {:.2}° az / {:.3} m z) | spec <= {:.2} µrad",
        tilt_rep.uncal_leak_e,
        tilt_rep.uncal_survey_rms_e,
        tilt_rep.uncal_survey_az_err_deg,
        tilt_rep.uncal_survey_depth_err_m,
        tilt_rep.compensated_leak_e,
        tilt_rep.comp_survey_rms_e,
        tilt_rep.comp_survey_az_err_deg,
        tilt_rep.comp_survey_depth_err_m,
        tilt_rep.max_tiltmeter_noise_urad
    );
    println!(
        "  Laplace closure station gate (5σ): dropped {:?} (|c·m|={:.1} E vs max healthy {:.3} E) -> {}/25 clean stations",
        gate_rep.rejected_indices,
        gate_rep.max_rejected_closure_e,
        gate_rep.max_accepted_closure_e,
        gate_rep.accepted_stations.len()
    );
    println!(
        "  Per-material terrain classifier (+20% wet soil + known concrete, NO tunnel): {:?} (P={:.4}, est ρ_soil={:.4}x)",
        cls_wet_clear.winner, cls_wet_clear.winner_posterior, cls_wet_clear.winning_soil_scale
    );

    let survey = SurveySpec::BORDER_100M_10M_DEEP;
    println!(
        "\n=== Layer 4B+5B+D11: 100 m Security Corridor Sweep Plan (Exact HᵀH GLS, 10 m deep 2 m tunnel, >=5σ, <=0.25 m 1σ) ==="
    );
    println!(
        "  {:<20} {:>7} {:>5} {:>5} {:>4} {:>6} {:>7} {:>7} {:>7} {:>8} {:>4}",
        "class", "mass kg", "gain", "dx m", "stns", "dwell", "sig E", "wc SNR", "dz 1σ", "sweep", "ok"
    );
    let contenders: Vec<&dyn GradiometerVariant> = vec![
        &opt.optimized_design,
        portfolio[5].as_ref(), // rag_ftg
        portfolio[6].as_ref(), // quantum_rb87
        portfolio[7].as_ref(), // quantum_lmt4
        portfolio[8].as_ref(), // sgg_4k_squid
    ];
    for c in &contenders {
        let p = plan_corridor_survey(*c, &Environment::PORTABLE_QUIET, &survey);
        println!(
            "  {:<20} {:>7.1} {:>5.3} {:>5.1} {:>4} {:>5.0}s {:>7.3} {:>7.1} {:>6.3}m {:>6.1}m {:>4}",
            p.variant_id,
            p.total_head_mass_kg,
            p.tensor_noise_gain,
            p.station_spacing_m,
            p.num_stations,
            p.dwell_per_station_s,
            p.station_noise_e,
            p.worst_case_snr,
            p.depth_sigma_crlb_m,
            p.total_sweep_min,
            if p.mission_feasible { "YES" } else { "NO" }
        );
    }

    println!("\n=== Layer 5B: Multi-Environment Operational Corridor Trade (Quiet vs Urban D9 Tilt vs Mobile) ===");
    println!(
        "  {:<18} | {:^24} | {:^24} | {:^24}",
        "class", "PORTABLE_QUIET", "PORTABLE_URBAN (D9 tilt)", "MOBILE_VEHICLE"
    );
    let multi_rows = compare_multi_env_corridor(&contenders);
    for row in &multi_rows {
        let fmt_env = |p: &grad_mission::planner::SurveyPlan| {
            format!(
                "{:>5.2}E {:>5.1}σ {:>5.1}m {}",
                p.station_noise_e,
                p.worst_case_snr.min(999.9),
                p.total_sweep_min,
                if p.mission_feasible { "OK" } else { "NO" }
            )
        };
        println!(
            "  {:<18} | {:<24} | {:<24} | {:<24}",
            row.variant_id,
            fmt_env(&row.quiet),
            fmt_env(&row.urban),
            fmt_env(&row.mobile),
        );
    }

    println!(
        "\n=== Diamond D12: Mobile Gimbal + IMU Feedforward (1.0 m/s Drive-By Screening, 1.7 min, >=5σ, <=1.25 m cue) ==="
    );
    println!(
        "  {:<18} {:<15} {:>7} {:>6} {:>5} {:>5} {:>7} {:>7} {:>7} {:>4}",
        "class", "gimbal_tier", "mass kg", "pwr W", "dwell", "smear", "eff E", "wc SNR", "dz 1σ", "ok"
    );
    let mobile_envs = [
        &Environment::MOBILE_VEHICLE,
        &Environment::MOBILE_TACTICAL_GIMBAL,
        &Environment::MOBILE_NAV_GIMBAL,
    ];
    for c in [&contenders[0], &contenders[1], &contenders[3], &contenders[4]] {
        for env in mobile_envs {
            let mp = plan_mobile_driveby_survey(
                *c,
                env,
                1.0,
                &SurveySpec::MOBILE_DRIVEBY_SCREENING_100M,
            );
            println!(
                "  {:<18} {:<15} {:>7.1} {:>6.0} {:>4.1}s {:>5.2} {:>7.3} {:>7.1} {:>6.3}m {:>4}",
                mp.variant_id,
                mp.gimbal_tier,
                mp.total_payload_mass_kg,
                mp.total_power_w,
                mp.dwell_s,
                mp.smear_factor,
                mp.effective_noise_e,
                mp.worst_case_snr,
                mp.depth_sigma_crlb_m,
                if mp.mission_feasible { "YES" } else { "NO" }
            );
        }
    }
}

fn cmd_report(out_dir: &Path) {
    println!("Building full D1–D12 + L5A–L5B engineering report bundle...");
    let report = build_full_engineering_report(true);
    if !report.checks.all_passed {
        eprintln!(
            "ABORT: only {}/{} physics checks passed.",
            report.checks.passed, report.checks.total
        );
        std::process::exit(1);
    }
    match write_report_bundle(&report, out_dir) {
        Ok(files) => {
            println!(
                "Wrote complete engineering bundle ({}/{} checks passed) to {}:",
                report.checks.passed,
                report.checks.total,
                out_dir.display()
            );
            for f in files {
                println!("  - {}", out_dir.join(f).display());
            }
        }
        Err(e) => {
            eprintln!("Report export failed: {e}");
            std::process::exit(1);
        }
    }
}

fn cmd_all(args: &[String]) {
    let json_path = flag_value(args, "--json").map(PathBuf::from);
    let stl_dir = flag_value(args, "--stl").map(PathBuf::from);
    let fab_dir = flag_value(args, "--fab").map(PathBuf::from);
    let plots_dir = flag_value(args, "--plots").map(PathBuf::from);

    cmd_check();
    cmd_trade();
    let opt = run_gate4_opt();
    print_optimize_reports(&opt);
    print_survey_reports(&opt);
    print_twin_reports(&opt);
    print_fab_reports(&opt, fab_dir.as_deref());

    if json_path.is_some() || plots_dir.is_some() {
        let rep = build_full_engineering_report(false);
        if let Some(path) = json_path {
            let json = serde_json::to_string_pretty(&rep).expect("serialize JSON report");
            std::fs::write(&path, json).expect("write JSON report");
            println!("\nWrote complete D1–D12 JSON report to {}", path.display());
        }
        if let Some(dir) = plots_dir {
            match write_report_bundle(&rep, &dir) {
                Ok(files) => println!(
                    "\nWrote engineering plots & report bundle ({} files) to {}",
                    files.len(),
                    dir.display()
                ),
                Err(e) => {
                    eprintln!("Plot export failed: {e}");
                    std::process::exit(1);
                }
            }
        }
    }

    if let Some(dir) = stl_dir {
        std::fs::create_dir_all(&dir).expect("create stl output dir");
        for (name, solid) in [
            ("crossed_bar_optimized.stl", opt.optimized_design.build_solid()),
            (
                "gas_elinvar.stl",
                grad_variants::gas::GeometricAntiSpring::elinvar_portable().build_solid(),
            ),
            (
                "rag_ftg.stl",
                grad_variants::rag::RotatingAccelerometer::ftg_precision().build_solid(),
            ),
        ] {
            let out = dir.join(name);
            match export_solid_stl(&solid, 2.5, &out) {
                Ok(tris) => println!("Exported {} ({tris} triangles)", out.display()),
                Err(e) => eprintln!("Failed exporting {}: {e}", out.display()),
            }
        }
    }
}

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}
