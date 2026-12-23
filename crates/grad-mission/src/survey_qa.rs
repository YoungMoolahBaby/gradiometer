//! Diamond D11: Field Survey Quality Assurance — Cube-Corner Laplace Closure Fault Gating
//! and Exact `SO(3)` Tripod-Leveling Earth-Gradient (`3086 E`) Tilt Leakage Physics.
//!
//! Solves two critical real-world field failure modes:
//! 1. **Single-axis station fault / bump / spoof rejection:** A `54.74°` cube-corner 3-axis head
//!    measures 6 local quadrupole channels for 5 independent traceless world tensor components.
//!    The unit left-nullspace closure residual `r_lap = c_null · m` (`c_null^T H == 0`, `‖c_null‖ == 1`)
//!    has exact standard deviation `σ_ch` on healthy stations and spikes immediately on any
//!    single-axis mechanical bump, servo glitch, or magnetic spoof—allowing pre-inversion rejection!
//! 2. **Station tripod-tilt leakage of Earth's `3086 E` vertical gravity gradient:**
//!    Earth's free-air gradient `Γ_earth = diag(-1543, -1543, +3086) E` rotates into off-diagonal
//!    `Γ_xz, Γ_yz` under uncompensated roll/pitch tilt `(θ_x, θ_y)` as `ΔΓ ≈ ±4629 E · θ`.
//!    A `±0.05°` (`873 µrad`) bubble-level tripod leaks **`4.04 E`** per axis (230× above a
//!    `0.017 E` head floor!), deriving a strict `<= 2 µrad` (`0.4"`) biaxial inclinometer spec.

use nalgebra::{Matrix3, Point3, Rotation3, Vector6};
use serde::{Deserialize, Serialize};

use grad_core::materials::HOST_ROCK_DENSITY;
use grad_core::tolerance::Rng;
use grad_core::triaxial::{
    ChamberTriad, build_observation_matrix, independent_from_tensor, reconstruct_full_tensor,
    tensor_from_independent,
};

use crate::inversion::TensorStation;
use crate::multihyp::{invert_arbitrary_tunnel, make_2d_grid_positions};
use crate::scene::{Anomaly, SecurityScene};

/// Earth's standard free-air vertical gravity gradient `2 g_0 / R_earth`, in Eötvös (`+3086 E`).
pub const EARTH_FREE_AIR_GZZ_E: f64 = 3086.0;

/// Earth's symmetric traceless free-air gradient tensor in local ENU coordinates, in Eötvös:
/// `diag(-1543, -1543, +3086) E`.
#[must_use]
pub fn earth_free_air_tensor_e() -> Matrix3<f64> {
    let half = 0.5 * EARTH_FREE_AIR_GZZ_E;
    Matrix3::new(-half, 0.0, 0.0, 0.0, -half, 0.0, 0.0, 0.0, EARTH_FREE_AIR_GZZ_E)
}

/// Raw 6-channel quadrupole measurement from a `54.74°` cube-corner 3-axis gradiometer at one station.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RawTriaxialStation {
    pub position_m: [f64; 3],
    /// `[Γ'_xy,0, ΔΓ'_h,0, Γ'_xy,1, ΔΓ'_h,1, Γ'_xy,2, ΔΓ'_h,2]` in Eötvös.
    pub raw_6ch_e: [f64; 6],
}

/// Output of the D8/D11 Laplace-closure station fault-rejection gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StationGateReport {
    /// Clean world-frame `5`-component stations passing the Laplace closure gate.
    pub accepted_stations: Vec<TensorStation>,
    /// Indices of rejected (faulted/bumped/spoofed) stations.
    pub rejected_indices: Vec<usize>,
    /// Maximum `|c_null · m|` among accepted healthy stations, E.
    pub max_accepted_closure_e: f64,
    /// Maximum `|c_null · m|` among rejected faulted stations, E.
    pub max_rejected_closure_e: f64,
}

/// Reconstruct 5-component world tensors from raw 6-channel cube-corner station data and reject
/// any station whose Laplace closure residual `|c_null · m| > sigma_thresh * channel_sigma_e`.
#[must_use]
pub fn reconstruct_and_gate_stations(
    raw: &[RawTriaxialStation],
    channel_sigma_e: f64,
    sigma_thresh: f64,
) -> StationGateReport {
    let h = build_observation_matrix(&ChamberTriad::cube_corner_triads());
    let thresh = sigma_thresh * channel_sigma_e;

    let mut accepted = Vec::with_capacity(raw.len());
    let mut rejected_indices = Vec::new();
    let mut max_acc = 0.0_f64;
    let mut max_rej = 0.0_f64;

    for (idx, st) in raw.iter().enumerate() {
        let m = Vector6::from_column_slice(&st.raw_6ch_e);
        let (gamma, closure) = reconstruct_full_tensor(&h, &m);
        let c_abs = closure.abs();
        if c_abs > thresh {
            rejected_indices.push(idx);
            max_rej = max_rej.max(c_abs);
        } else {
            max_acc = max_acc.max(c_abs);
            let ind = independent_from_tensor(&gamma);
            accepted.push(TensorStation {
                position_m: st.position_m,
                measured_e: [ind[0], ind[1], ind[2], ind[3], ind[4]],
            });
        }
    }

    StationGateReport {
        accepted_stations: accepted,
        rejected_indices,
        max_accepted_closure_e: max_acc,
        max_rejected_closure_e: max_rej,
    }
}

/// Exact `SO(3)` rotation of Earth's `3086 E` free-air gradient tensor under tripod roll/pitch
/// `(roll_rad, pitch_rad)`: returns the spurious leak tensor `R^T Γ_earth R - Γ_earth` in Eötvös.
/// First-order exact: `ΔΓ_xz ≈ -4629 E · pitch`, `ΔΓ_yz ≈ +4629 E · roll`.
#[must_use]
pub fn earth_tilt_leak_tensor_e(roll_rad: f64, pitch_rad: f64) -> Matrix3<f64> {
    let rot = Rotation3::from_euler_angles(roll_rad, pitch_rad, 0.0);
    let g_earth = earth_free_air_tensor_e();
    rot.transpose() * g_earth * rot - g_earth
}

/// Rotate a sensor-frame measured gradient tensor `meas_gamma_e` (which includes Earth's `3086 E`
/// field!) back into the level ENU world frame using measured inclinometer `(roll_rad, pitch_rad)`,
/// then subtract `Γ_earth`.
#[must_use]
pub fn tilt_compensated_anomaly_e(
    sensor_frame_total_e: &Matrix3<f64>,
    meas_roll_rad: f64,
    meas_pitch_rad: f64,
) -> Matrix3<f64> {
    let rot = Rotation3::from_euler_angles(meas_roll_rad, meas_pitch_rad, 0.0);
    rot * sensor_frame_total_e * rot.transpose() - earth_free_air_tensor_e()
}

/// Analytical + 2D survey benchmark of Earth's `3086 E` tripod-tilt error & inclinometer spec.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TripodTiltReport {
    /// Analytical off-diagonal Earth-gradient tilt sensitivity `1.5 * 3086 = 4629 E/rad`.
    pub tilt_sensitivity_e_per_rad: f64,
    /// Single-axis spurious leak at `uncal_tilt_deg` (e.g. `0.05°` bubble level), E.
    pub uncal_leak_e: f64,
    /// Derived maximum allowable biaxial tiltmeter noise so leak stays `<= 0.5 * head_noise_e`, µrad.
    pub max_tiltmeter_noise_urad: f64,
    /// Residual single-axis leak after `inclinometer_urad` tilt compensation, E.
    pub compensated_leak_e: f64,
    /// Blind `53°/11°` 10 m deep tunnel fit RMS under uncompensated `±0.05°` tripod tilt, E.
    pub uncal_survey_rms_e: f64,
    /// Blind `53°/11°` 10 m deep tunnel azimuth error under uncompensated `±0.05°` tripod tilt, deg.
    pub uncal_survey_az_err_deg: f64,
    /// Blind `53°/11°` 10 m deep tunnel depth error under uncompensated `±0.05°` tripod tilt, m.
    pub uncal_survey_depth_err_m: f64,
    /// Blind `53°/11°` 10 m deep tunnel fit RMS AFTER `inclinometer_urad` tilt compensation, E.
    pub comp_survey_rms_e: f64,
    /// Blind `53°/11°` 10 m deep tunnel azimuth error AFTER `inclinometer_urad` tilt compensation, deg.
    pub comp_survey_az_err_deg: f64,
    /// Blind `53°/11°` 10 m deep tunnel depth error AFTER `inclinometer_urad` tilt compensation, m.
    pub comp_survey_depth_err_m: f64,
}

/// Quantify Earth's `3086 E` station tripod-tilt leakage (`uncal_tilt_deg`, e.g. `0.05°`) vs
/// precision electrolytic inclinometer compensation (`inclinometer_urad`, e.g. `1.5 µrad`)
/// on a `5×5` 2D grid blind dipping-tunnel survey.
#[must_use]
pub fn analyze_tripod_tilt_spec(
    head_noise_e: f64,
    uncal_tilt_deg: f64,
    inclinometer_urad: f64,
    seed: u64,
) -> TripodTiltReport {
    let sens = 1.5 * EARTH_FREE_AIR_GZZ_E; // Γ_zz - Γ_xx = 4629 E/rad
    let uncal_rad = uncal_tilt_deg.to_radians();
    let inc_rad = inclinometer_urad * 1e-6;

    let uncal_leak_e = earth_tilt_leak_tensor_e(uncal_rad, 0.0)[(1, 2)].abs();
    let compensated_leak_e = earth_tilt_leak_tensor_e(inc_rad, 0.0)[(1, 2)].abs();
    let max_tiltmeter_noise_urad = (0.5 * head_noise_e / sens) * 1e6;

    // End-to-end 2D 5x5 blind dipping-tunnel survey at canonical 10 m mission depth under random tripod tilt
    let grid = make_2d_grid_positions(5, 5, 3.5);
    let az_true = 53.0_f64.to_radians();
    let dip_true = 11.0_f64.to_radians();
    let depth_true = 10.0;
    let (sa, ca) = az_true.sin_cos();
    let (sd, cd) = dip_true.sin_cos();
    let scene = SecurityScene {
        name: "tilt_benchmark_tunnel".into(),
        targets: vec![Anomaly::InfiniteTunnel {
            label: "tunnel".into(),
            axis_point_m: [1.6 * ca, -1.6 * sa, -depth_true],
            axis_dir: [sa * cd, ca * cd, -sd],
            radius_m: 1.0,
            density_contrast: -HOST_ROCK_DENSITY,
        }],
        clutter: Vec::new(),
    };
    let bg = tensor_from_independent(&nalgebra::Vector5::new(180.0, -95.0, 120.0, -65.0, 85.0));
    let g_earth = earth_free_air_tensor_e();
    let mut rng = Rng::seeded(seed);

    let mut uncal_stations = Vec::with_capacity(grid.len());
    let mut comp_stations = Vec::with_capacity(grid.len());

    for &pos in &grid {
        let g_true = scene.total_pull_at_m(&Point3::from(pos)).eotvos() + bg + g_earth;
        let roll = rng.normal() * uncal_rad;
        let pitch = rng.normal() * uncal_rad;
        let rot = Rotation3::from_euler_angles(roll, pitch, 0.0);

        // Sensor measures rotated total field + intrinsic sensor noise
        let mut meas_ind = independent_from_tensor(&(rot.transpose() * g_true * rot));
        for k in 0..5 {
            meas_ind[k] += rng.normal() * head_noise_e;
        }
        let meas_tensor = tensor_from_independent(&meas_ind);

        // Uncompensated operator simply subtracts nominal vertical Γ_earth
        let uncal_ind = independent_from_tensor(&(meas_tensor - g_earth));
        uncal_stations.push(TensorStation {
            position_m: pos,
            measured_e: [
                uncal_ind[0],
                uncal_ind[1],
                uncal_ind[2],
                uncal_ind[3],
                uncal_ind[4],
            ],
        });

        // Compensated operator uses precision biaxial tiltmeter (error = inclinometer_urad)
        let meas_roll = roll + rng.normal() * inc_rad;
        let meas_pitch = pitch + rng.normal() * inc_rad;
        let comp_anom = tilt_compensated_anomaly_e(&meas_tensor, meas_roll, meas_pitch);
        let comp_ind = independent_from_tensor(&comp_anom);
        comp_stations.push(TensorStation {
            position_m: pos,
            measured_e: [
                comp_ind[0],
                comp_ind[1],
                comp_ind[2],
                comp_ind[3],
                comp_ind[4],
            ],
        });
    }

    let est_uncal = invert_arbitrary_tunnel(&uncal_stations, (2.0, 20.0), true);
    let est_comp = invert_arbitrary_tunnel(&comp_stations, (2.0, 20.0), true);

    let az_err = |rad: f64| -> f64 {
        let mut d = (rad - az_true).abs();
        if d > 0.5 * std::f64::consts::PI {
            d = std::f64::consts::PI - d;
        }
        d.to_degrees()
    };

    TripodTiltReport {
        tilt_sensitivity_e_per_rad: sens,
        uncal_leak_e,
        max_tiltmeter_noise_urad,
        compensated_leak_e,
        uncal_survey_rms_e: est_uncal.rms_residual_e,
        uncal_survey_az_err_deg: az_err(est_uncal.azimuth_rad),
        uncal_survey_depth_err_m: (est_uncal.depth_m - depth_true).abs(),
        comp_survey_rms_e: est_comp.rms_residual_e,
        comp_survey_az_err_deg: az_err(est_comp.azimuth_rad),
        comp_survey_depth_err_m: (est_comp.depth_m - depth_true).abs(),
    }
}
