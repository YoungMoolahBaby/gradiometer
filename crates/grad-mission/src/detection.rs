//! Statistical security detection performance: SNR, Neyman-Pearson Pd/Pfa, and max detection depth.

use nalgebra::{Matrix3, Point3};
use serde::{Deserialize, Serialize};

use grad_core::triaxial::{ChamberTriad, build_observation_matrix, independent_from_tensor};
use grad_core::variant::{Scorecard, TensorChannel};

use crate::scene::SecurityScene;

/// Exact 6-channel matched-filter signal norm `‖H g‖₂` (Eötvös) seen by a `54.74°` cube-corner
/// 3-axis full-tensor gradiometer whose 6 local quadrupole channels have i.i.d. noise `σ_ch`.
/// For a pure vertical uniaxial gradient `diag(-0.5, -0.5, +1) E`, equals `√3 / 2 = 1 / 1.1547`.
#[must_use]
pub fn cube_corner_matched_signal_e(gamma_e: &Matrix3<f64>) -> f64 {
    let h = build_observation_matrix(&ChamberTriad::cube_corner_triads());
    let g = independent_from_tensor(gamma_e);
    (h * g).norm()
}

/// Complementary error function `erfc(x)` (Abramowitz & Stegun 7.1.26, max error < 1.5e-7).
#[must_use]
pub fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let r = poly * (-z * z).exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

/// Detection probability `P_d` for a known signal amplitude `snr = S / σ` at a Gaussian threshold
/// `z_thresh` (e.g., `z_thresh = 3.719` => `P_fa = 1e-4`; `z_thresh = 4.265` => `P_fa = 1e-5`).
#[must_use]
pub fn detection_probability(snr: f64, z_thresh: f64) -> f64 {
    0.5 * erfc_approx((z_thresh - snr) / 2f64.sqrt())
}

/// Detection summary for a target scenario.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionResult {
    pub scene: String,
    pub signal_e: f64,
    pub noise_e: f64,
    pub snr: f64,
    /// Detection probability at `P_fa = 1e-4` (`z = 3.719`).
    pub pd_at_pfa_1e4: f64,
}

/// Evaluate single-station detection directly over the origin for `scene`.
/// For `54.74°` cube-corner 3-axis full-tensor heads (`scorecard.triaxial.is_some()` or `rag_ftg`),
/// uses exact 6-channel matched-filter SNR `‖H g‖₂ / σ_ch` (Diamond D11).
#[must_use]
pub fn evaluate_detection(scorecard: &Scorecard, scene: &SecurityScene) -> DetectionResult {
    let gamma_e = scene.target_pull_at_m(&Point3::origin()).eotvos();
    let is_cube_corner = scorecard.triaxial.is_some() || scorecard.variant_id == "rag_ftg";
    let signal_e = if is_cube_corner {
        cube_corner_matched_signal_e(&gamma_e)
    } else {
        scorecard.channel.signal_e(&gamma_e)
    };
    let snr = if scorecard.noise.total_e > 0.0 {
        signal_e / scorecard.noise.total_e
    } else {
        f64::INFINITY
    };
    DetectionResult {
        scene: scene.name.clone(),
        signal_e,
        noise_e: scorecard.noise.total_e,
        snr,
        pd_at_pfa_1e4: detection_probability(snr, 3.719_016),
    }
}

/// Solve for the maximum burial depth (m) at which a target reaches `target_snr` (e.g. 5.0σ)
/// for a given instrument `channel` and noise floor `noise_e`.
///
/// For horizontal-differential sensors over compact 3D voids (where directly overhead `Γ_xx = Γ_yy`),
/// evaluates the optimal lateral offset (`x = 0` or `x = depth / sqrt(2)`) so horizontal channels
/// are evaluated fairly at their survey peak!
#[must_use]
pub fn max_detection_depth_m(
    channel: TensorChannel,
    noise_e: f64,
    target_snr: f64,
    min_depth_m: f64,
    max_depth_m: f64,
    make_scene: impl Fn(f64) -> SecurityScene,
) -> f64 {
    let peak_signal_at = |depth: f64| -> f64 {
        let scene = make_scene(depth);
        let at_zero = channel.signal_e(&scene.target_pull_at_m(&Point3::origin()).eotvos());
        let at_off = channel.signal_e(
            &scene
                .target_pull_at_m(&Point3::new(depth * 0.707, 0.0, 0.0))
                .eotvos(),
        );
        at_zero.max(at_off)
    };

    let req = target_snr * noise_e;
    if peak_signal_at(min_depth_m) < req {
        return 0.0;
    }
    if peak_signal_at(max_depth_m) >= req {
        return max_depth_m;
    }
    let (mut lo, mut hi) = (min_depth_m, max_depth_m);
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if peak_signal_at(mid) >= req {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}
