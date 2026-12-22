//! Layer 4B: Multi-pass 3D Security Survey Mission Planner.
//!
//! Given a corridor length, target burial depth, required detection SNR (e.g. 5σ worst-case
//! between stations) and required 1σ Fisher/CRLB depth uncertainty (e.g. <= 0.35 m), computes
//! the optimal station spacing, per-station dwell time, total sweep time (minutes), and
//! compares every instrument class on real operational security throughput.

use nalgebra::Point3;
use serde::{Deserialize, Serialize};

use grad_core::environment::Environment;
use grad_core::materials::HOST_ROCK_DENSITY;
use grad_core::variant::GradiometerVariant;

use crate::clutter::tunnel_crlb;
use crate::inversion::TensorStation;
use crate::scene::SecurityScene;

/// Operational security sweep specification.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SurveySpec {
    /// Corridor length to sweep, m (e.g., 100 m border fence or warehouse perimeter).
    pub corridor_length_m: f64,
    /// Worst-case target tunnel burial depth to guarantee detection against, m.
    pub target_depth_m: f64,
    /// Target tunnel radius, m (1.0 m = 2 m dia smuggling tunnel).
    pub target_radius_m: f64,
    /// Minimum worst-case between-station detection SNR (e.g. `5.0` -> 5σ).
    pub min_snr: f64,
    /// Maximum allowed 1σ Fisher/CRLB depth uncertainty, m (for full-tensor localization).
    pub max_depth_sigma_m: f64,
    /// Relocation + leveling setup overhead between stations, s.
    pub move_overhead_s: f64,
}

impl SurveySpec {
    /// Standard 100 m border / facility smuggling-tunnel sweep (guarantee 5σ & <= 0.25 m depth 1σ
    /// on any 2 m diameter tunnel down to 10 m depth).
    pub const BORDER_100M_10M_DEEP: Self = Self {
        corridor_length_m: 100.0,
        target_depth_m: 10.0,
        target_radius_m: 1.0,
        min_snr: 5.0,
        max_depth_sigma_m: 0.25,
        move_overhead_s: 15.0,
    };
}

/// Optimized operational survey plan for one instrument variant in one deployment environment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurveyPlan {
    pub variant_id: String,
    pub total_head_mass_kg: f64,
    /// Optimal station spacing `Δx`, m.
    pub station_spacing_m: f64,
    /// Number of stations required to cover `corridor_length_m`.
    pub num_stations: usize,
    /// Optimal dwell time per station, s.
    pub dwell_per_station_s: f64,
    /// Per-station noise floor at chosen dwell, E.
    pub station_noise_e: f64,
    /// Worst-case single-station SNR when tunnel lies directly mid-way between two stations.
    pub worst_case_snr: f64,
    /// Exact 1σ Fisher/CRLB depth uncertainty for a local 9-station window, m.
    pub depth_sigma_crlb_m: f64,
    /// Total mission sweep time including move/leveling overhead, minutes.
    pub total_sweep_min: f64,
    /// True if the variant can meet the mission spec within `dwell <= 300 s/station`.
    pub mission_feasible: bool,
}

/// Plan the fastest feasible security survey for `variant` under `env` meeting `spec`.
#[must_use]
pub fn plan_corridor_survey(
    variant: &dyn GradiometerVariant,
    env: &Environment,
    spec: &SurveySpec,
) -> SurveyPlan {
    let scene = SecurityScene::smuggling_tunnel(spec.target_depth_m, spec.target_radius_m);
    let lam = -std::f64::consts::PI * spec.target_radius_m.powi(2) * HOST_ROCK_DENSITY;

    // Search over practical station spacings (0.20..0.60 * depth) and dwell times (5..300 s)
    let spacings = [
        0.25 * spec.target_depth_m,
        0.35 * spec.target_depth_m,
        0.50 * spec.target_depth_m,
    ];
    let dwells = [5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0];

    let mut best: Option<SurveyPlan> = None;

    for &dx in &spacings {
        let n_stations = (spec.corridor_length_m / dx).ceil() as usize + 1;
        // Worst-case lateral offset from nearest station = dx / 2
        let worst_gamma = scene
            .target_pull_at_m(&Point3::new(0.5 * dx, 0.0, 0.0))
            .eotvos();
        let worst_sig_e = variant.channel().signal_e(&worst_gamma);

        // Local 9-station window centered on tunnel for Fisher/CRLB depth uncertainty
        let local_stations: Vec<TensorStation> = (-4..=4)
            .map(|k| {
                let pos = [k as f64 * dx, 0.0, 0.0];
                TensorStation::from_pull(pos, &scene.target_pull_at_m(&Point3::from(pos)))
            })
            .collect();

        for &dwell in &dwells {
            let sc = variant.evaluate(env, dwell, 600);
            let noise_e = sc.noise.total_e;
            let snr = if noise_e > 0.0 {
                worst_sig_e / noise_e
            } else {
                f64::INFINITY
            };
            let crlb = tunnel_crlb(&local_stations, 0.0, spec.target_depth_m, lam, noise_e, true);
            let feasible = snr >= spec.min_snr && crlb.sigma_depth_m <= spec.max_depth_sigma_m;
            let total_min = (n_stations as f64 * (dwell + spec.move_overhead_s)) / 60.0;

            let cand = SurveyPlan {
                variant_id: sc.variant_id,
                total_head_mass_kg: sc.active_mass_kg + sc.housing_mass_kg,
                station_spacing_m: dx,
                num_stations: n_stations,
                dwell_per_station_s: dwell,
                station_noise_e: noise_e,
                worst_case_snr: snr,
                depth_sigma_crlb_m: crlb.sigma_depth_m,
                total_sweep_min: total_min,
                mission_feasible: feasible,
            };

            let better = match &best {
                None => true,
                Some(prev) => {
                    if cand.mission_feasible && !prev.mission_feasible {
                        true
                    } else if cand.mission_feasible == prev.mission_feasible {
                        if cand.mission_feasible {
                            cand.total_sweep_min < prev.total_sweep_min
                        } else {
                            cand.worst_case_snr > prev.worst_case_snr
                        }
                    } else {
                        false
                    }
                }
            };
            if better {
                best = Some(cand);
            }
        }
    }

    best.expect("search grid is non-empty")
}
