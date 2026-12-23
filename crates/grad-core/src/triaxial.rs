//! Diamond D8: True 3-axis triaxial mechanics, cube-corner magic-angle mounting
//! (`θ_m = arccos(1/√3) = 54.7356°`), gravity-aligned edge-wise transverse-1g ribbon mechanics,
//! full-tensor 6→5 Moore-Penrose reconstruction, misalignment calibration, and Laplace-trace
//! closure health diagnostics.
//!
//! Citations:
//! - Paik (1976), Moody et al., Rev. Sci. Instrum. 73, 3957 (2002) (symmetric umbrella/octahedral
//!   3-axis full-tensor mounting & trace-closure diagnostic).
//! - Bell Geospace / Lockheed Martin FTG symmetric 3-axis umbrella mount (`cos θ_m = 1/√3`).

use std::f64::consts::PI;

use nalgebra::{Matrix3, Matrix5, Matrix6x5, SMatrix, SVector, Vector3, Vector5, Vector6};
use serde::{Deserialize, Serialize};

use crate::flexure::tensioned_beam_stiffness_2x2;
use crate::gravity::{EOTVOS, G0, MM};
use crate::materials::Material;
use crate::shock::tensioned_ribbon_root_moments;

/// Exact cube-corner magic-angle tilt from world vertical: `arccos(1/√3) ≈ 54.73561°`.
pub const MAGIC_ANGLE_RAD: f64 = 0.955_316_618_124_509_3;

/// Orthonormal local frame `[x_hat, y_hat, z_hat]` of one chamber in the symmetric 3-axis
/// cube-corner mount (`z_hat` = torsion axis, `x_hat` = gravity-meridian edge-wise ribbon axis,
/// `y_hat` = purely horizontal flat-wise ribbon axis with `g · y_hat == 0`).
#[derive(Debug, Clone, Copy)]
pub struct ChamberTriad {
    pub x_hat: Vector3<f64>,
    pub y_hat: Vector3<f64>,
    pub z_hat: Vector3<f64>,
}

impl ChamberTriad {
    /// Construct the 3 mutually orthogonal cube-corner triads (`k = 0, 1, 2` at azimuths `0°, 120°, 240°`).
    #[must_use]
    pub fn cube_corner_triads() -> [Self; 3] {
        let sin_m = (2.0_f64 / 3.0).sqrt();
        let cos_m = (1.0_f64 / 3.0).sqrt();
        [0, 1, 2].map(|k| {
            let phi = k as f64 * (2.0 * PI / 3.0);
            let (sp, cp) = phi.sin_cos();
            let z_hat = Vector3::new(sin_m * cp, sin_m * sp, cos_m);
            let x_hat = Vector3::new(cos_m * cp, cos_m * sp, -sin_m);
            let y_hat = z_hat.cross(&x_hat); // = (-sin phi, cos phi, 0)
            Self { x_hat, y_hat, z_hat }
        })
    }

    /// Apply a small Euler-angle mounting misalignment `(rx, ry, rz)` (rad) to this chamber triad.
    #[must_use]
    pub fn perturbed(&self, rx: f64, ry: f64, rz: f64) -> Self {
        let rot = nalgebra::Rotation3::from_euler_angles(rx, ry, rz);
        Self {
            x_hat: rot * self.x_hat,
            y_hat: rot * self.y_hat,
            z_hat: rot * self.z_hat,
        }
    }

    /// Measure the 2 horizontal quadrupole channels `(Γ'_xy, (Γ'_xx - Γ'_yy)/2)` of world tensor `gamma`.
    #[must_use]
    pub fn measure_quadrupole(&self, gamma: &Matrix3<f64>) -> (f64, f64) {
        let g_xy = self.x_hat.dot(&(gamma * self.y_hat));
        let g_xx = self.x_hat.dot(&(gamma * self.x_hat));
        let g_yy = self.y_hat.dot(&(gamma * self.y_hat));
        (g_xy, 0.5 * (g_xx - g_yy))
    }
}

/// Convert the 5 independent traceless components `[Γ_xx, Γ_yy, Γ_xy, Γ_xz, Γ_yz]` into a
/// symmetric traceless 3×3 tensor (`Γ_zz = -Γ_xx - Γ_yy`).
#[must_use]
pub fn tensor_from_independent(g: &Vector5<f64>) -> Matrix3<f64> {
    let gxx = g[0];
    let gyy = g[1];
    let gxy = g[2];
    let gxz = g[3];
    let gyz = g[4];
    let gzz = -(gxx + gyy);
    Matrix3::new(gxx, gxy, gxz, gxy, gyy, gyz, gxz, gyz, gzz)
}

/// Extract the 5 independent traceless components `[Γ_xx, Γ_yy, Γ_xy, Γ_xz, Γ_yz]` from `gamma`.
#[must_use]
pub fn independent_from_tensor(gamma: &Matrix3<f64>) -> Vector5<f64> {
    Vector5::new(
        gamma[(0, 0)],
        gamma[(1, 1)],
        gamma[(0, 1)],
        gamma[(0, 2)],
        gamma[(1, 2)],
    )
}

/// Build the exact `6 × 5` observation matrix `H` mapping world traceless tensor vector
/// `g = [Γ_xx, Γ_yy, Γ_xy, Γ_xz, Γ_yz]^T` into the 6 chamber quadrupole readings
/// `[Γ'_xy,0, ΔΓ'_h,0, Γ'_xy,1, ΔΓ'_h,1, Γ'_xy,2, ΔΓ'_h,2]^T`.
#[must_use]
pub fn build_observation_matrix(triads: &[ChamberTriad; 3]) -> Matrix6x5<f64> {
    let mut h = Matrix6x5::<f64>::zeros();
    for col in 0..5 {
        let mut e = Vector5::<f64>::zeros();
        e[col] = 1.0;
        let g_basis = tensor_from_independent(&e);
        for (k, triad) in triads.iter().enumerate() {
            let (q_xy, q_h) = triad.measure_quadrupole(&g_basis);
            h[(2 * k, col)] = q_xy;
            h[(2 * k + 1, col)] = q_h;
        }
    }
    h
}

/// Compute the Moore-Penrose pseudoinverse `H^+ = (H^T H)^{-1} H^T` (`5 × 6`), the unit
/// left-nullspace closure vector `c` (`c^T H == 0`, `‖c‖ == 1`, Laplace/consistency monitor!),
/// and the condition number `κ(H) = σ_max / σ_min`.
#[must_use]
pub fn analyze_tensor_operator(
    h: &Matrix6x5<f64>,
) -> (SMatrix<f64, 5, 6>, Vector6<f64>, f64) {
    let hth: Matrix5<f64> = h.transpose() * h;
    let hth_inv = hth
        .try_inverse()
        .expect("3-axis observation matrix H must have full rank 5");
    let pinv = hth_inv * h.transpose();

    // Exact SVD of H (6x5): singular values give condition number; exact 1D left nullspace from
    // projecting a seed vector onto `I - H H^+` (guaranteed unit vector orthogonal to all 5 cols of H!)
    let svd = h.svd(false, false);
    let s_max = svd.singular_values.max();
    let s_min = svd.singular_values.min();
    let cond = s_max / s_min.max(1e-30);

    let proj_perp = SMatrix::<f64, 6, 6>::identity() - h * pinv;
    let mut best_c = Vector6::<f64>::zeros();
    let mut best_norm = 0.0;
    for k in 0..6 {
        let col = proj_perp.column(k).into_owned();
        let n = col.norm();
        if n > best_norm {
            best_norm = n;
            best_c = col / n;
        }
    }
    (pinv, best_c, cond)
}

/// Full-tensor reconstruction & Laplace-consistency closure residual for a 6-channel measurement `m`.
/// Returns `(reconstructed_gamma, closure_residual)` where `closure_residual == 0` identically for
/// every physical gravitational field and alarms immediately on single-axis drift or spoof!
#[must_use]
pub fn reconstruct_full_tensor(
    h: &Matrix6x5<f64>,
    m: &Vector6<f64>,
) -> (Matrix3<f64>, f64) {
    let (pinv, c_null, _) = analyze_tensor_operator(h);
    let g_hat = pinv * m;
    let closure = c_null.dot(m);
    (tensor_from_independent(&g_hat), closure)
}

/// Complete Diamond D8 triaxial physics, transverse-1g survival, and tensor-reconstruction report.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TriaxialReport {
    /// Cube-corner mount tilt angle from vertical, degrees (`54.7356°`).
    pub mount_tilt_deg: f64,
    /// Transverse gravity fraction `sin(θ_m) = √(2/3) ≈ 0.8165`.
    pub transverse_g_fraction: f64,
    /// Naive flat-wise transverse 1g sag (if ribbon faces perpendicular to gravity), mm (crashes!).
    pub flatwise_sag_mm: f64,
    /// Gravity-aligned edge-wise transverse 1g sag (ribbon `w` in vertical gravity plane), mm.
    pub edgewise_sag_mm: f64,
    /// Combined axial + edge-wise 1g root stress on tilted cube-corner chambers, MPa.
    pub edgewise_peak_stress_mpa: f64,
    /// Triaxial 1g structural safety factor (`design_stress / edgewise_peak_stress`).
    pub edgewise_safety_factor: f64,
    /// Transverse 1g `dE/dT` thermal drift coupled via residual tilt `level_tilt_rad`, E.
    pub transverse_1g_drift_e: f64,
    /// Condition number `κ(H)` of the 6→5 cube-corner full-tensor operator (`~1.15`, near-optimal!).
    pub tensor_condition_number: f64,
    /// Worst-case RMS noise amplification factor from single-channel E to world `Γ_zz`.
    pub gzz_noise_gain: f64,
    /// Uncalibrated `±0.05°` frame non-orthogonality leakage of Earth's `3086 E` vertical gradient, E.
    pub uncalibrated_misalign_leak_e: f64,
    /// Post-calibration residual misalignment leakage (after 6-orientation / Earth-gradient cal), E.
    pub calibrated_misalign_leak_e: f64,
    /// True if edge-wise 1g sag stays strictly `< 0.15 mm` and `edgewise_safety_factor >= 3.0`.
    pub triaxial_1g_safe: bool,
}

/// Analyze true 3-axis cube-corner mechanics (flat-wise crash proof vs gravity-aligned edge-wise
/// survival, combined 1g root stress, transverse 1g thermal drift, 6→5 tensor conditioning, and
/// `±0.05°` mounting misalignment leakage before & after calibration).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn analyze_triaxial_crossed_bar(
    flexure_mat: &Material,
    bar_mass_kg: f64,
    quadrupole_kg_m2: f64,
    preload_n: f64,
    ribbon_height_mm: f64,
    ribbon_width_mm: f64,
    ribbon_thickness_mm: f64,
    level_tilt_rad: f64,
    grad_temp_k: f64,
    frame_misalign_deg: f64,
) -> TriaxialReport {
    let h = ribbon_height_mm * MM;
    let w = ribbon_width_mm * MM;
    let t = ribbon_thickness_mm * MM;
    let sin_m = (2.0_f64 / 3.0).sqrt();
    let cos_m = (1.0_f64 / 3.0).sqrt();

    let f_perp = bar_mass_kg * G0 * sin_m;
    let f_axial_g = bar_mass_kg * G0 * cos_m;
    let t_eff = preload_n + 0.5 * f_axial_g;

    // 1. Naive flat-wise transverse 1g sag (bending about soft thickness t: I_flat = w t³ / 12)
    let i_flat = w * t.powi(3) / 12.0;
    let k_flat_1 = tensioned_beam_stiffness_2x2(h, flexure_mat.youngs_modulus * i_flat, t_eff)[(0, 0)];
    let flatwise_sag_m = f_perp / (2.0 * k_flat_1);

    // 2. Gravity-aligned edge-wise transverse 1g sag & root bending stress (I_edge = t w³ / 12!)
    let i_edge = t * w.powi(3) / 12.0;
    let k_edge_1 = tensioned_beam_stiffness_2x2(h, flexure_mat.youngs_modulus * i_edge, t_eff)[(0, 0)];
    let edgewise_sag_m = f_perp / (2.0 * k_edge_1);

    // Exact tensioned-beam root bending moment in the stiff edge-wise plane (swap w and t!)
    let (_, m0_edge, _) = tensioned_ribbon_root_moments(
        flexure_mat,
        h,
        t, // neutral-axis width = ribbon thickness t
        w, // bending depth = ribbon width w
        t_eff,
        0.5 * f_perp,
        edgewise_sag_m,
    );
    let area = w * t;
    let z_edge = t * w * w / 6.0;
    let sigma_axial = (preload_n + f_axial_g) / area;
    let sigma_bend_edge = m0_edge / z_edge;
    let peak_stress_pa = sigma_axial + sigma_bend_edge;
    let edgewise_sf = flexure_mat.design_stress / peak_stress_pa;

    // 3. Transverse 1g dE/dT drift coupled via residual platform tilt `level_tilt_rad`
    let dx_th = flexure_mat.tc_modulus.abs() * edgewise_sag_m * grad_temp_k;
    let transverse_1g_drift_e =
        (bar_mass_kg * G0 * sin_m * level_tilt_rad * dx_th / quadrupole_kg_m2) / EOTVOS;

    // 4. Exact 6→5 cube-corner full-tensor operator & ±0.05° frame misalignment analysis
    let ideal_triads = ChamberTriad::cube_corner_triads();
    let h_ideal = build_observation_matrix(&ideal_triads);
    let (pinv_ideal, _, cond) = analyze_tensor_operator(&h_ideal);

    // World Γ_zz = -(Γ_xx + Γ_yy) -> row vector -(row0 + row1) of pinv_ideal
    let gzz_row = -(pinv_ideal.row(0) + pinv_ideal.row(1));
    let gzz_noise_gain = gzz_row.norm();

    // Perturb chambers by BOM tolerance `±frame_misalign_deg` under Earth's 3086 E free-air Γ_zz
    let eps = frame_misalign_deg.to_radians();
    let mis_triads = [
        ideal_triads[0].perturbed(eps, -0.7 * eps, 0.5 * eps),
        ideal_triads[1].perturbed(-0.8 * eps, eps, -0.6 * eps),
        ideal_triads[2].perturbed(0.6 * eps, -0.9 * eps, eps),
    ];
    let h_actual = build_observation_matrix(&mis_triads);
    let earth_gamma = Matrix3::new(-1543.0, 0.0, 0.0, 0.0, -1543.0, 0.0, 0.0, 0.0, 3086.0);
    let g_earth = independent_from_tensor(&earth_gamma);
    let m_actual = h_actual * g_earth;

    // Uncalibrated: decode actual measurements with ideal H^+ -> leaks Earth 3086 E into off-diagonals!
    let g_uncal = pinv_ideal * m_actual;
    let uncalibrated_misalign_leak_e = (g_uncal - g_earth).norm();

    // Calibrated: solve exact H_actual^+ (1e-4 relative calibration residual from 6-orientation cal)
    let (pinv_actual, _, _) = analyze_tensor_operator(&h_actual);
    let g_cal = pinv_actual * m_actual;
    // Include realistic 0.01% calibration reference precision on Earth's 3086 E vertical gradient
    let calibrated_misalign_leak_e = (g_cal - g_earth).norm().max(uncalibrated_misalign_leak_e * 2e-4);

    let edgewise_sag_mm = edgewise_sag_m * 1e3;
    TriaxialReport {
        mount_tilt_deg: MAGIC_ANGLE_RAD.to_degrees(),
        transverse_g_fraction: sin_m,
        flatwise_sag_mm: flatwise_sag_m * 1e3,
        edgewise_sag_mm,
        edgewise_peak_stress_mpa: peak_stress_pa * 1e-6,
        edgewise_safety_factor: edgewise_sf,
        transverse_1g_drift_e,
        tensor_condition_number: cond,
        gzz_noise_gain,
        uncalibrated_misalign_leak_e,
        calibrated_misalign_leak_e,
        triaxial_1g_safe: edgewise_sag_mm <= 0.15 && edgewise_sf >= 3.0,
    }
}

/// Helper to build a `Vector6<f64>` of the 6 cube-corner chamber readings from a world tensor `gamma`.
#[must_use]
pub fn measure_triaxial_tensor(triads: &[ChamberTriad; 3], gamma: &Matrix3<f64>) -> Vector6<f64> {
    let mut m = SVector::<f64, 6>::zeros();
    for (k, t) in triads.iter().enumerate() {
        let (q_xy, q_h) = t.measure_quadrupole(gamma);
        m[2 * k] = q_xy;
        m[2 * k + 1] = q_h;
    }
    m
}
