//! Layer 4B + Layer 5B: Multi-pass 3D Security Survey Mission Planner.
//!
//! Given a corridor length, target burial depth, required detection SNR (e.g. 5σ worst-case
//! between stations) and required 1σ Fisher/CRLB depth uncertainty (e.g. <= 0.25 m), computes
//! the optimal station spacing, per-station dwell time, total sweep time (minutes), and
//! compares every instrument class across `PORTABLE_QUIET`, `PORTABLE_URBAN` (D9 `g_0 θ` tilt),
//! and `MOBILE_VEHICLE` regimes with exact D8 cube-corner `6→5` world-tensor noise gain (`2/√3`).

use nalgebra::Point3;
use serde::{Deserialize, Serialize};

use grad_core::environment::Environment;
use grad_core::materials::HOST_ROCK_DENSITY;
use grad_core::noise::boxcar_rms;
use grad_core::triaxial::{ChamberTriad, analyze_tensor_operator, build_observation_matrix};
use grad_core::variant::GradiometerVariant;

use crate::clutter::{cube_corner_weight_matrix, tunnel_crlb, tunnel_crlb_weighted};
use crate::detection::cube_corner_matched_signal_e;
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

    /// Rapid stop-and-go / vehicle-mounted 100 m corridor sweep (`2.0 s` transit between stations).
    pub const MOBILE_100M_10M_DEEP: Self = Self {
        corridor_length_m: 100.0,
        target_depth_m: 10.0,
        target_radius_m: 1.0,
        min_snr: 5.0,
        max_depth_sigma_m: 0.25,
        move_overhead_s: 2.0,
    };

    /// Continuous moving-vehicle drive-by screening sweep (100 m @ 1 m/s = 1.7 min: guarantee
    /// >= 5σ detection & <= 1.25 m depth cueing to trigger stationary tripod confirmation).
    pub const MOBILE_DRIVEBY_SCREENING_100M: Self = Self {
        corridor_length_m: 100.0,
        target_depth_m: 10.0,
        target_radius_m: 1.0,
        min_snr: 5.0,
        max_depth_sigma_m: 1.25,
        move_overhead_s: 0.0,
    };
}

/// Optimized operational survey plan for one instrument variant in one deployment environment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurveyPlan {
    pub variant_id: String,
    pub environment_id: String,
    pub total_head_mass_kg: f64,
    /// Optimal station spacing `Δx`, m.
    pub station_spacing_m: f64,
    /// Number of stations required to cover `corridor_length_m`.
    pub num_stations: usize,
    /// Optimal dwell time per station, s.
    pub dwell_per_station_s: f64,
    /// Single-chamber / native channel noise floor at chosen dwell, E.
    pub channel_noise_e: f64,
    /// Diamond D8 cube-corner `6→5` world-`Γ_zz` noise propagation gain (`2/√3 ≈ 1.155` for
    /// 54.74° 3-axis umbrella/cube-corner heads; `1.000` for direct vertical/orthogonal heads).
    pub tensor_noise_gain: f64,
    /// Effective world-frame per-station noise floor (`channel_noise_e * tensor_noise_gain`), E.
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

/// Exact Diamond D8 `54.74°` cube-corner `6→5` world-`Γ_zz` noise gain (`‖-(row0 + row1)‖ = 2/√3`).
#[must_use]
pub fn cube_corner_gzz_noise_gain() -> f64 {
    let triads = ChamberTriad::cube_corner_triads();
    let h = build_observation_matrix(&triads);
    let (pinv, _, _) = analyze_tensor_operator(&h);
    (-(pinv.row(0) + pinv.row(1))).norm()
}

/// Plan the fastest feasible security survey for `variant` under `env` meeting `spec`,
/// propagating the exact Diamond D8 cube-corner `6→5` world-tensor noise gain (`2/√3 = 1.155`)
/// for `54.74°` 3-axis heads (`crossed_bar_*` & `rag_ftg`).
#[must_use]
pub fn plan_corridor_survey(
    variant: &dyn GradiometerVariant,
    env: &Environment,
    spec: &SurveySpec,
) -> SurveyPlan {
    let scene = SecurityScene::smuggling_tunnel(spec.target_depth_m, spec.target_radius_m);
    let lam = -std::f64::consts::PI * spec.target_radius_m.powi(2) * HOST_ROCK_DENSITY;
    let cube_gain = cube_corner_gzz_noise_gain();
    let cube_w = cube_corner_weight_matrix();

    // Search over practical station spacings (0.25..0.50 * depth) and dwell times (5..300 s)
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
        let worst_sig_std = variant.channel().signal_e(&worst_gamma);
        let worst_sig_cube = cube_corner_matched_signal_e(&worst_gamma);

        // Local 9-station window centered on tunnel for Fisher/CRLB depth uncertainty
        let local_stations: Vec<TensorStation> = (-4..=4)
            .map(|k| {
                let pos = [k as f64 * dx, 0.0, 0.0];
                TensorStation::from_pull(pos, &scene.target_pull_at_m(&Point3::from(pos)))
            })
            .collect();

        for &dwell in &dwells {
            let sc = variant.evaluate(env, dwell, 600);
            let channel_noise_e = sc.noise.total_e;
            let is_cube_corner = sc.triaxial.is_some() || variant.id() == "rag_ftg";
            let tensor_noise_gain = if let Some(tr) = sc.triaxial {
                tr.gzz_noise_gain
            } else if variant.id() == "rag_ftg" {
                cube_gain
            } else {
                1.0
            };
            let noise_e = channel_noise_e * tensor_noise_gain;
            // Diamond D11: Exact 6-channel matched-filter SNR `‖H g‖₂ / σ_ch` & GLS `H^T H` CRLB!
            let snr = if is_cube_corner {
                if channel_noise_e > 0.0 {
                    worst_sig_cube / channel_noise_e
                } else {
                    f64::INFINITY
                }
            } else if noise_e > 0.0 {
                worst_sig_std / noise_e
            } else {
                f64::INFINITY
            };
            let crlb = if is_cube_corner {
                tunnel_crlb_weighted(
                    &local_stations,
                    0.0,
                    spec.target_depth_m,
                    lam,
                    &cube_w,
                    channel_noise_e,
                    true,
                )
            } else {
                tunnel_crlb(&local_stations, 0.0, spec.target_depth_m, lam, noise_e, true)
            };
            let feasible = snr >= spec.min_snr && crlb.sigma_depth_m <= spec.max_depth_sigma_m;
            let total_min = (n_stations as f64 * (dwell + spec.move_overhead_s)) / 60.0;

            let cand = SurveyPlan {
                variant_id: sc.variant_id,
                environment_id: sc.environment_id,
                total_head_mass_kg: sc.active_mass_kg + sc.housing_mass_kg,
                station_spacing_m: dx,
                num_stations: n_stations,
                dwell_per_station_s: dwell,
                channel_noise_e,
                tensor_noise_gain,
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

/// Multi-environment operational corridor comparison row for one instrument class.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiEnvSurveyComparison {
    pub variant_id: String,
    pub quiet: SurveyPlan,
    pub urban: SurveyPlan,
    pub mobile: SurveyPlan,
}

/// Compare every contender instrument across `PORTABLE_QUIET`, `PORTABLE_URBAN` (D9 tilt),
/// and `MOBILE_VEHICLE` under exact D8 cube-corner tensor noise gain.
#[must_use]
pub fn compare_multi_env_corridor(
    contenders: &[&dyn GradiometerVariant],
) -> Vec<MultiEnvSurveyComparison> {
    contenders
        .iter()
        .map(|&v| MultiEnvSurveyComparison {
            variant_id: v.id().to_string(),
            quiet: plan_corridor_survey(
                v,
                &Environment::PORTABLE_QUIET,
                &SurveySpec::BORDER_100M_10M_DEEP,
            ),
            urban: plan_corridor_survey(
                v,
                &Environment::PORTABLE_URBAN,
                &SurveySpec::BORDER_100M_10M_DEEP,
            ),
            mobile: plan_corridor_survey(
                v,
                &Environment::MOBILE_VEHICLE,
                &SurveySpec::MOBILE_100M_10M_DEEP,
            ),
        })
        .collect()
}

/// Exact analytical moving-window spatial boxcar attenuation factor `η_smear(v·T, z)` for a
/// horizontal cylindrical tunnel at burial depth `z` traversed at speed `v` with integration
/// window `T`:
/// `η_smear = (1 / L) ∫_{-L/2}^{+L/2} [(z² - x²)/(x² + z²)²] dx / (1/z²) = 1 / (1 + (v·T / (2 z))²)`.
#[must_use]
pub fn moving_window_smear_factor(speed_m_s: f64, dwell_s: f64, target_depth_m: f64) -> f64 {
    let half_l = 0.5 * speed_m_s.abs() * dwell_s.max(0.0);
    let r = half_l / target_depth_m.max(1e-3);
    1.0 / (1.0 + r * r)
}

/// Continuous moving-vehicle drive-by corridor sweep plan (Diamond D12), including exact gimbal,
/// isolator, and IMU SWaP mass/power, moving-window spatial smearing `η_smear`, and residual
/// Earth `3086 E` gimbal-tilt leak.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobileDrivebyPlan {
    pub variant_id: String,
    pub gimbal_tier: String,
    pub speed_m_s: f64,
    /// Total all-up vehicle payload mass (gradiometer head + gimbal/isolator/IMU deck), kg.
    pub total_payload_mass_kg: f64,
    /// Total electrical power (gradiometer + gimbal/IMU deck), W.
    pub total_power_w: f64,
    /// Optimal continuous integration window `T_dwell`, s.
    pub dwell_s: f64,
    /// Spatial footprint per sample `v * T_dwell`, m.
    pub spatial_footprint_m: f64,
    /// Exact moving-window spatial smearing attenuation factor `η_smear ∈ (0, 1]`.
    pub smear_factor: f64,
    /// Residual Earth `3086 E` gimbal-tilt leak over `dwell_s`, E.
    pub gimbal_earth_tilt_leak_e: f64,
    /// Effective world-frame per-window noise floor (incl. D8 gain & gimbal tilt leak), E.
    pub effective_noise_e: f64,
    /// Smeared worst-case matched-filter SNR on the `target_depth_m` tunnel.
    pub worst_case_snr: f64,
    /// Exact GLS Fisher/CRLB 1σ depth uncertainty (degraded by `1 / smear_factor`), m.
    pub depth_sigma_crlb_m: f64,
    /// Continuous drive-by sweep time `corridor_length / speed`, minutes.
    pub continuous_sweep_min: f64,
    pub mission_feasible: bool,
}

/// Plan a continuous moving-vehicle drive-by corridor sweep at `speed_m_s` under `env`
/// (e.g. `MOBILE_VEHICLE`, `MOBILE_TACTICAL_GIMBAL`, or `MOBILE_NAV_GIMBAL`).
#[must_use]
pub fn plan_mobile_driveby_survey(
    variant: &dyn GradiometerVariant,
    env: &Environment,
    speed_m_s: f64,
    spec: &SurveySpec,
) -> MobileDrivebyPlan {
    let scene = SecurityScene::smuggling_tunnel(spec.target_depth_m, spec.target_radius_m);
    let lam = -std::f64::consts::PI * spec.target_radius_m.powi(2) * HOST_ROCK_DENSITY;
    let cube_gain = cube_corner_gzz_noise_gain();
    let cube_w = cube_corner_weight_matrix();
    let (g_mass, g_power) = env.gimbal_swap();
    let gimbal_tier = env.gimbal.map_or("unassisted", |g| g.id).to_string();

    let dwells = [2.0, 3.0, 5.0, 7.5, 10.0];
    let mut best: Option<MobileDrivebyPlan> = None;

    for &dwell in &dwells {
        let sc = variant.evaluate(env, dwell, 600);
        let footprint = (speed_m_s * dwell).max(1.0);
        let smear = moving_window_smear_factor(speed_m_s, dwell, spec.target_depth_m);

        // Residual Earth 3086 E gimbal-tilt leak over the moving integration window
        let tilt_leak_e = match env.gimbal {
            Some(g) => boxcar_rms(
                |f| {
                    let raw_t = env.seismic.tilt_to_horiz_asd(f, env.linear_vib_asd);
                    g.earth_tilt_leak_asd_e(raw_t, f)
                },
                dwell,
                None,
            ),
            None => 0.0,
        };

        let is_cube_corner = sc.triaxial.is_some() || variant.id() == "rag_ftg";
        let gain = if let Some(tr) = sc.triaxial {
            tr.gzz_noise_gain
        } else if variant.id() == "rag_ftg" {
            cube_gain
        } else {
            1.0
        };
        let chan_noise_e = sc.noise.total_e.hypot(tilt_leak_e / gain);
        let world_noise_e = chan_noise_e * gain;

        let worst_gamma = scene
            .target_pull_at_m(&Point3::new(0.5 * footprint, 0.0, 0.0))
            .eotvos();
        let worst_sig_std = variant.channel().signal_e(&worst_gamma) * smear;
        let worst_sig_cube = cube_corner_matched_signal_e(&worst_gamma) * smear;

        let snr = if is_cube_corner {
            if chan_noise_e > 0.0 {
                worst_sig_cube / chan_noise_e
            } else {
                f64::INFINITY
            }
        } else if world_noise_e > 0.0 {
            worst_sig_std / world_noise_e
        } else {
            f64::INFINITY
        };

        let dx_sample = footprint.min(0.5 * spec.target_depth_m);
        let local_stations: Vec<TensorStation> = (-4..=4)
            .map(|k| {
                let pos = [k as f64 * dx_sample, 0.0, 0.0];
                TensorStation::from_pull(pos, &scene.target_pull_at_m(&Point3::from(pos)))
            })
            .collect();
        let crlb_raw = if is_cube_corner {
            tunnel_crlb_weighted(
                &local_stations,
                0.0,
                spec.target_depth_m,
                lam,
                &cube_w,
                chan_noise_e,
                true,
            )
        } else {
            tunnel_crlb(&local_stations, 0.0, spec.target_depth_m, lam, world_noise_e, true)
        };
        let depth_sigma_m = crlb_raw.sigma_depth_m / smear.max(0.05);
        let feasible = snr >= spec.min_snr && depth_sigma_m <= spec.max_depth_sigma_m;

        let cand = MobileDrivebyPlan {
            variant_id: sc.variant_id,
            gimbal_tier: gimbal_tier.clone(),
            speed_m_s,
            total_payload_mass_kg: sc.active_mass_kg + sc.housing_mass_kg + g_mass,
            total_power_w: sc.system_power_w.unwrap_or(0.0) + g_power,
            dwell_s: dwell,
            spatial_footprint_m: footprint,
            smear_factor: smear,
            gimbal_earth_tilt_leak_e: tilt_leak_e,
            effective_noise_e: world_noise_e,
            worst_case_snr: snr,
            depth_sigma_crlb_m: depth_sigma_m,
            continuous_sweep_min: (spec.corridor_length_m / speed_m_s.max(0.1)) / 60.0,
            mission_feasible: feasible,
        };

        let better = match &best {
            None => true,
            Some(prev) => {
                if cand.mission_feasible && !prev.mission_feasible {
                    true
                } else if cand.mission_feasible == prev.mission_feasible {
                    cand.worst_case_snr > prev.worst_case_snr
                } else {
                    false
                }
            }
        };
        if better {
            best = Some(cand);
        }
    }

    best.expect("dwells non-empty")
}
