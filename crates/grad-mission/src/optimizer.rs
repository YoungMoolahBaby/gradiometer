//! Gate 4 joint multidisciplinary design optimizer.
//!
//! Optimizes the highest-potential portable architecture (`CrossedBarTorsion`) across geometry,
//! proof mass, and flexure dimensions to minimize total end-to-end Eötvös floor under hard
//! engineering constraints (envelope, total head mass, stress safety factor, settling bandwidth,
//! fabrication limits) — including real CortenForge housing self-gravity CTE drift.

use serde::{Deserialize, Serialize};

use grad_core::environment::Environment;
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
    /// Minimum fabricable fused-silica ribbon thickness, mm.
    pub min_ribbon_thickness_mm: f64,
    pub max_ribbon_height_mm: f64,
}

impl DesignConstraints {
    /// Realistic field-portable tripod head constraints (fits in a 350 mm pelican-case head, <= 12 kg).
    pub const PORTABLE_HIGH_TIER: Self = Self {
        max_bar_length_m: 0.30,
        max_total_head_mass_kg: 12.0,
        min_safety_factor: 3.0,
        min_f0_hz: 0.30,
        min_ribbon_thickness_mm: 0.050, // 50 µm fused silica ribbon
        max_ribbon_height_mm: 40.0,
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
    // Fast coarse voxel & MC during search, then full-precision verification at the end.
    let mut best = start.clone();
    best.voxel_mm = 6.0;
    let baseline_scorecard = start.evaluate(env, dwell_s, 2_000);

    let objective = |d: &CrossedBarTorsion| -> f64 {
        if d.bar_length_m < 0.10
            || d.bar_length_m > constraints.max_bar_length_m
            || d.end_mass_kg < 0.005
            || d.end_mass_kg > 0.50
            || d.ribbon_thickness_mm < constraints.min_ribbon_thickness_mm
            || d.ribbon_thickness_mm > 0.50
            || d.ribbon_width_mm < 1.0
            || d.ribbon_width_mm > 12.0
            || d.ribbon_height_mm < 10.0
            || d.ribbon_height_mm > constraints.max_ribbon_height_mm
        {
            return 1e12;
        }
        let sf = d.stress_safety_factor();
        let f0 = d.resonant_freq_hz();
        if sf < constraints.min_safety_factor || f0 < constraints.min_f0_hz {
            return 1e9 + (constraints.min_safety_factor - sf).max(0.0) * 1e6
                + (constraints.min_f0_hz - f0).max(0.0) * 1e6;
        }
        let sc = d.evaluate(env, dwell_s, 400);
        let total_mass = sc.active_mass_kg + sc.housing_mass_kg;
        if total_mass > constraints.max_total_head_mass_kg {
            return 1e6 + (total_mass - constraints.max_total_head_mass_kg) * 1e5;
        }
        sc.noise.total_e
    };

    let mut best_val = objective(&best);
    let mut evals = 1usize;

    let mut steps = [0.04, 0.04, 6.0, 1.0, 0.025];
    for _round in 0..5 {
        for _pass in 0..3 {
            let mut improved = false;
            for dim in 0..5 {
                for &sign in &[-1.0, 1.0] {
                    let mut cand = best.clone();
                    match dim {
                        0 => cand.bar_length_m += sign * steps[0],
                        1 => cand.end_mass_kg += sign * steps[1],
                        2 => cand.ribbon_height_mm += sign * steps[2],
                        3 => cand.ribbon_width_mm += sign * steps[3],
                        4 => cand.ribbon_thickness_mm += sign * steps[4],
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
