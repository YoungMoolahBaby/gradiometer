//! Gate 4 joint multidisciplinary design optimizer.
//!
//! Optimizes the highest-potential portable architecture (`CrossedBarTorsion`) across geometry,
//! proof mass, and flexure dimensions to minimize total end-to-end Eötvös floor under hard
//! engineering constraints (envelope, total head mass, stress safety factor, settling bandwidth,
//! fabrication limits) — including real CortenForge housing self-gravity CTE drift.

use serde::{Deserialize, Serialize};

use grad_core::environment::Environment;
use grad_core::flexure::SuspensionTopology;
use grad_core::variant::{GradiometerVariant, Scorecard};
use grad_variants::crossed_bar::CrossedBarTorsion;

/// Hard engineering constraints for Gate 4 portable optimization.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DesignConstraints {
    pub max_bar_length_m: f64,
    pub max_total_head_mass_kg: f64,
    pub min_safety_factor: f64,
    /// Minimum torsional resonance `f0` for practical station settling time, Hz.
    pub min_f0_hz: f64,
    /// Minimum parasitic-to-torsion frequency separation ratio (`min_parasitic_hz / f0_hz`).
    pub min_mode_separation: f64,
    /// Minimum fabricable fused-silica ribbon thickness, mm.
    pub min_ribbon_thickness_mm: f64,
    pub max_ribbon_height_mm: f64,
    /// Minimum 30g caged transport-shock safety factor on fused-silica ribbon root (Diamond D6).
    pub min_caged_shock_sf: f64,
}

impl DesignConstraints {
    /// Realistic field-portable tripod head constraints (true all-up 3-axis SWaP mass <= 18 kg
    /// including dual Mu-Metal shields, caging clamps, triaxial frame & electronics + 30g caged shock).
    pub const PORTABLE_HIGH_TIER: Self = Self {
        max_bar_length_m: 0.30,
        max_total_head_mass_kg: 18.0,
        min_safety_factor: 3.0,
        min_f0_hz: 0.30,
        min_mode_separation: 5.0,
        min_ribbon_thickness_mm: 0.050, // 50 µm fused silica ribbon
        max_ribbon_height_mm: 40.0,
        min_caged_shock_sf: 2.0,
    };
}

/// Result of Gate 4 optimization.
#[derive(Debug, Clone, Serialize)]
pub struct OptimizationResult {
    pub baseline_scorecard: Scorecard,
    pub optimized_design: CrossedBarTorsion,
    pub optimized_scorecard: Scorecard,
    pub evaluations: usize,
}

/// Optimize a `CrossedBarTorsion` design via deterministic multi-scale coordinate pattern search
/// over `(bar_length_m, end_mass_kg, ribbon_height_mm, ribbon_width_mm, ribbon_thickness_mm)`.
#[must_use]
pub fn optimize_crossed_bar(
    start: &CrossedBarTorsion,
    env: &Environment,
    dwell_s: f64,
    constraints: &DesignConstraints,
) -> OptimizationResult {
    // Start from a strictly-feasible wide-ribbon cube-corner seed inside 18 kg SWaP + triaxial 1g.
    let mut best = start.clone();
    best.bar_length_m = best.bar_length_m.min(0.080);
    best.end_mass_kg = best.end_mass_kg.min(0.050);
    best.ribbon_height_mm = 24.0;
    best.ribbon_width_mm = 10.5;
    best.ribbon_thickness_mm = 0.050;
    best.topology = SuspensionTopology::TautBand {
        preload_n: 3.0,
        hub_half_height_mm: 12.0,
    };
    let baseline_scorecard = start.evaluate(env, dwell_s, 2_000);

    let objective = |d: &CrossedBarTorsion| -> f64 {
        let (preload_ok, hub_ok) = match d.topology {
            SuspensionTopology::TautBand {
                preload_n,
                hub_half_height_mm,
            } => (
                preload_n >= 1.5 * d.bar_mass_kg() * 9.81 && preload_n <= 12.0,
                (6.0..=20.0).contains(&hub_half_height_mm),
            ),
            SuspensionTopology::TopHanging { com_drop_mm } => (true, (5.0..=30.0).contains(&com_drop_mm)),
        };
        if d.bar_length_m < 0.08
            || d.bar_length_m > constraints.max_bar_length_m
            || d.end_mass_kg < 0.005
            || d.end_mass_kg > 0.50
            || d.ribbon_thickness_mm < constraints.min_ribbon_thickness_mm
            || d.ribbon_thickness_mm > 0.50
            || d.ribbon_width_mm < 1.0
            || d.ribbon_width_mm > 16.0
            || d.ribbon_height_mm < 10.0
            || d.ribbon_height_mm > constraints.max_ribbon_height_mm
            || !preload_ok
            || !hub_ok
        {
            return 1e12;
        }
        let modal = d.modal_6dof();
        let sf = modal.axial_safety_factor;
        let f0 = modal.f_torsion_hz;
        let sep = modal.mode_separation_ratio;
        if sf < constraints.min_safety_factor
            || f0 < constraints.min_f0_hz
            || sep < constraints.min_mode_separation
        {
            return 1e9
                + (constraints.min_safety_factor - sf).max(0.0) * 1e6
                + (constraints.min_f0_hz - f0).max(0.0) * 1e6
                + (constraints.min_mode_separation - sep).max(0.0) * 1e6;
        }
        let sc = d.evaluate(env, dwell_s, 400);
        let total_mass = sc.active_mass_kg + sc.housing_mass_kg;
        if total_mass > constraints.max_total_head_mass_kg {
            return 1e6 + (total_mass - constraints.max_total_head_mass_kg) * 1e5;
        }
        if let Some(sh) = sc.shock
            && (!sh.shock_safe || sh.caged_safety_factor < constraints.min_caged_shock_sf)
        {
            return 5e5
                + (constraints.min_caged_shock_sf - sh.caged_safety_factor).max(0.0) * 1e5
                + (10.0 - sh.vacuum_buckling_sf).max(0.0) * 1e3;
        }
        if let Some(tr) = sc.triaxial
            && (!tr.triaxial_1g_safe || tr.edgewise_safety_factor < constraints.min_safety_factor)
        {
            return 4e5
                + (constraints.min_safety_factor - tr.edgewise_safety_factor).max(0.0) * 1e5
                + (tr.edgewise_sag_mm - 0.15).max(0.0) * 1e6;
        }
        // Diamond D11: Enforce D9 passive NEG UHV vacuum lifetime & D2 magnetic spoof guards!
        if let Some(vl) = sc.vacuum_lifetime
            && !vl.vacuum_sustained
        {
            return 3e5 + (1.0 - vl.neg_lifetime_years).max(0.0) * 1e4;
        }
        if let Some(mg) = sc.magnetics
            && mg.vehicle_mag_spoof_e > 0.01
        {
            return 2e5 + (mg.vehicle_mag_spoof_e - 0.01) * 1e5;
        }
        if let Some(sv) = sc.servo
            && !sv.hardware_feasible
        {
            return 1e5
                + (45.0 - sv.phase_margin_deg).max(0.0) * 1e3
                + (12.0 - sv.parasitic_gain_margin_db).max(0.0) * 1e3
                + (sv.pull_in_ratio - 0.35).max(0.0) * 1e5
                + (1000.0 - sv.max_gradient_range_e).max(0.0) * 1e2
                + (sv.trim_bias_v - d.actuator.v_max_v + 1e-6).max(0.0) * 1e3;
        }
        sc.noise.total_e
    };

    let mut best_val = objective(&best);
    let mut evals = 1usize;

    let mut steps = [0.03, 0.025, 5.0, 1.5, 0.015, 1.0];
    for _round in 0..5 {
        for _pass in 0..3 {
            let mut improved = false;
            for dim in 0..6 {
                for &sign in &[-1.0, 1.0] {
                    let mut cand = best.clone();
                    match dim {
                        0 => cand.bar_length_m += sign * steps[0],
                        1 => cand.end_mass_kg += sign * steps[1],
                        2 => cand.ribbon_height_mm += sign * steps[2],
                        3 => cand.ribbon_width_mm += sign * steps[3],
                        4 => cand.ribbon_thickness_mm += sign * steps[4],
                        5 => {
                            if let SuspensionTopology::TautBand { preload_n, .. } = &mut cand.topology {
                                *preload_n += sign * steps[5];
                            }
                        }
                        _ => unreachable!(),
                    }
                    let val = objective(&cand);
                    evals += 1;
                    if val < best_val {
                        best_val = val;
                        best = cand;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        for s in &mut steps {
            *s *= 0.45;
        }
    }

    best.id = "crossed_bar_opt";
    best.name = "Crossed-Bar Torsion (Gate 4 Optimized, 3-Axis FT)";
    best.voxel_mm = start.voxel_mm;
    let optimized_scorecard = best.evaluate(env, dwell_s, 2_000);

    OptimizationResult {
        baseline_scorecard,
        optimized_design: best,
        optimized_scorecard,
        evaluations: evals,
    }
}
