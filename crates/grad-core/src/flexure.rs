//! Exact 6-DOF monolithic suspension mechanics:
//! - Vlasov clamped-clamped warping-restrained torsion + gravity-tension stiffening
//! - Exact hyperbolic tensioned Euler-Bernoulli beam stiffness matrix (Timoshenko & Gere)
//! - Full 6x6 generalized eigensolver for all 6 rigid-body suspension modes:
//!   torsion (sensing), 2 pendulum swings, 2 rocking/tilt modes, and vertical bounce.
//!
//! References:
//! - Timoshenko & Gere, *Theory of Elastic Stability* (tensioned beam exact matrix).
//! - Vlasov, *Thin-Walled Elastic Beams* (clamped-end warping restraint).
//! - Saulson, Phys. Rev. D 42, 2437 (1990) (gravitational dilution of suspension Q).

use std::f64::consts::PI;

use nalgebra::{Matrix2, Matrix6, SymmetricEigen};
use serde::{Deserialize, Serialize};

use crate::gravity::{G0, MM};
use crate::materials::Material;

/// Suspension topology of the monolithic ribbon.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum SuspensionTopology {
    /// Single top-hanging ribbon (horizontal sensing plane only; compound-pendulum cap `f <= sqrt(g0/L)/(2π)`).
    TopHanging {
        /// Vertical distance from bottom clamp to body COM, mm.
        com_drop_mm: f64,
    },
    /// Dual-sided preloaded taut-band suspension (two collinear ribbons above & below the central hub):
    /// works in ANY 3D orientation (enabling true 3-axis Full Tensor), eliminates pendulum swing,
    /// and raises parasitic rocking/lateral modes well above the sensing band.
    TautBand {
        /// Static axial preload tension in each ribbon, N (must exceed `M g0` so neither ribbon slacks).
        preload_n: f64,
        /// Half-height of the rigid central hub between the upper and lower ribbon clamps, mm.
        hub_half_height_mm: f64,
    },
}

/// Geometry of a monolithic rectangular suspension ribbon (`h` along Z, `w` along Y, `t` along X).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RibbonSpec {
    /// Free suspension length of one ribbon (along Z), mm.
    pub height_mm: f64,
    /// Ribbon width (along Y, stiff bending axis), mm.
    pub width_mm: f64,
    /// Ribbon thickness (along X, soft bending axis), mm.
    pub thickness_mm: f64,
    /// Top-hanging single ribbon vs dual-sided preloaded taut-band.
    pub topology: SuspensionTopology,
}

/// Complete 6-DOF modal & stiffness summary of a suspended rigid body on a monolithic ribbon.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SixDofModalReport {
    /// Free-warping Roark elastic torsional stiffness, N·m/rad.
    pub kappa_free_warping: f64,
    /// Vlasov clamped-clamped warping stiffening multiplier (`>= 1.0`).
    pub warping_factor: f64,
    /// Lossless gravity-tension torsional stiffening, N·m/rad.
    pub kappa_gravity: f64,
    /// Total torsional stiffness `kappa_free * warping_factor + kappa_gravity`, N·m/rad.
    pub kappa_total: f64,
    /// Gravitational Q dilution factor `kappa_total / (kappa_free * warping_factor)`.
    pub q_dilution: f64,
    /// Sensing torsional mode frequency `f_torsion`, Hz.
    pub f_torsion_hz: f64,
    /// Soft-plane (across thickness `t`) coupled pendulum/rocking lower mode, Hz.
    pub f_soft_lower_hz: f64,
    /// Soft-plane (across thickness `t`) coupled pendulum/rocking upper mode, Hz.
    pub f_soft_upper_hz: f64,
    /// Stiff-plane (across width `w`) coupled pendulum/rocking lower mode, Hz.
    pub f_stiff_lower_hz: f64,
    /// Stiff-plane (across width `w`) coupled pendulum/rocking upper mode, Hz.
    pub f_stiff_upper_hz: f64,
    /// Vertical axial bounce mode `f_bounce`, Hz.
    pub f_bounce_hz: f64,
    /// Lowest parasitic (non-torsional) mode frequency, Hz.
    pub min_parasitic_hz: f64,
    /// Mode separation ratio `min_parasitic_hz / f_torsion_hz` (target >= 5 for clean isolation).
    pub mode_separation_ratio: f64,
    /// Axial static sag under 1g, mm.
    pub axial_sag_mm: f64,
    /// Axial tensile safety factor under 1g.
    pub axial_safety_factor: f64,
}

/// Exact Roark free-warping torsional constant `J` of a rectangular section (`w >= t`), m⁴.
#[must_use]
pub fn rect_torsion_j(w_m: f64, t_m: f64) -> f64 {
    let (big, small) = if w_m >= t_m { (w_m, t_m) } else { (t_m, w_m) };
    let r = small / big;
    let factor = (1.0 / 3.0) - 0.21 * r * (1.0 - r.powi(4) / 12.0);
    big * small.powi(3) * factor
}

/// Vlasov warping constant `C_w = w³ t³ / 144` of a thin rectangular strip, m⁶.
#[must_use]
pub fn rect_warping_cw(w_m: f64, t_m: f64) -> f64 {
    w_m.powi(3) * t_m.powi(3) / 144.0
}

/// Exact Vlasov clamped-clamped warping restraint stiffening factor `κ_clamped / κ_free >= 1`.
///
/// For a rectangular bar clamped at both ends (`z = 0` and `z = h`) against axial warping:
/// `κ_clamped / κ_free = 1 / [1 - (2 / (λ h)) tanh(λ h / 2)]`, where `λ = sqrt(G J / (E C_w))`.
#[must_use]
pub fn vlasov_warping_factor(h_m: f64, w_m: f64, t_m: f64, mat: &Material) -> f64 {
    let g = mat.shear_modulus();
    let j = rect_torsion_j(w_m, t_m);
    let cw = rect_warping_cw(w_m, t_m);
    let lam_h = (g * j / (mat.youngs_modulus * cw)).sqrt() * h_m;
    if lam_h < 1e-4 {
        // Series expansion: 1 - (2/x) tanh(x/2) ≈ x²/12
        return 12.0 / (lam_h * lam_h);
    }
    let denom = 1.0 - (2.0 / lam_h) * (0.5 * lam_h).tanh();
    1.0 / denom.max(1e-12)
}

/// Exact 2x2 end-stiffness matrix of a clamped-clamped Euler-Bernoulli beam of length `h_m`,
/// flexural rigidity `ei` (N·m²), under axial tension `tension_n` (N), in tip coordinates
/// `[u_tip, theta_tip]` (where positive `theta` rotates the tip in the sense of `+du/dz`).
///
/// Smoothly bridges:
/// - `tension -> 0`: exact Euler-Bernoulli `[[12 EI/h³, -6 EI/h²], [-6 EI/h², 4 EI/h]]`
/// - `tension -> ∞`: exact taut string `k_11 -> T/h`, `k_22 -> sqrt(EI * T)` (LIGO boundary layer).
#[must_use]
pub fn tensioned_beam_stiffness_2x2(h_m: f64, ei: f64, tension_n: f64) -> Matrix2<f64> {
    assert!(h_m > 0.0 && ei > 0.0 && tension_n >= 0.0);
    let alpha = h_m * (tension_n / ei).sqrt();
    if alpha < 1e-3 {
        // Exact Taylor expansion around alpha = 0 (Euler-Bernoulli + consistent geometric stiffness)
        let k11 = 12.0 * ei / h_m.powi(3) + 1.2 * tension_n / h_m;
        let k12 = -6.0 * ei / h_m.powi(2) - 0.1 * tension_n;
        let k22 = 4.0 * ei / h_m + (2.0 / 15.0) * tension_n * h_m;
        return Matrix2::new(k11, k12, k12, k22);
    }
    if alpha > 40.0 {
        // Overflow-safe exact asymptotic form (`sinh ≈ cosh ≈ e^α / 2`, error < 1e-17)
        // Δ / c -> α - 2
        let denom = alpha - 2.0;
        let k11 = (ei / h_m.powi(3)) * (alpha.powi(3) / denom);
        let k12 = -(ei / h_m.powi(2)) * (alpha * alpha / denom);
        let k22 = (ei / h_m) * (alpha * (alpha - 1.0) / denom);
        return Matrix2::new(k11, k12, k12, k22);
    }
    let s = alpha.sinh();
    let c = alpha.cosh();
    let delta = 2.0 * (1.0 - c) + alpha * s;
    let k11 = (ei / h_m.powi(3)) * (alpha.powi(3) * s / delta);
    let k12 = -(ei / h_m.powi(2)) * (alpha * alpha * (c - 1.0) / delta);
    let k22 = (ei / h_m) * (alpha * (alpha * c - s) / delta);
    Matrix2::new(k11, k12, k12, k22)
}

/// Transform a 2x2 tip stiffness matrix from the bottom clamp to the body's COM located
/// `d_m` metres below the clamp, including the pendulum gravity restoring moment `M g d_m`!
///
/// Kinematic relation between clamp displacement `(u_tip, θ)` and COM `(u_cm, θ)`:
/// `u_tip = u_cm - d_m * θ`, `θ_tip = θ` => Jacobian `J = [[1, -d_m], [0, 1]]`.
/// Potential energy: `U = ½ q_tip^T K_tip q_tip + ½ (M g d_m) θ²`.
fn planar_stiffness_at_com(k_tip: &Matrix2<f64>, d_m: f64, weight_n: f64) -> Matrix2<f64> {
    let j = Matrix2::new(1.0, -d_m, 0.0, 1.0);
    let mut k_com = j.transpose() * k_tip * j;
    k_com[(1, 1)] += weight_n * d_m;
    k_com
}

/// Solve a 2x2 symmetric generalized eigenvalue problem `K v = ω² diag(m, I) v`, returning
/// `(f_low_hz, f_high_hz)`.
fn solve_2dof_modes_hz(k: &Matrix2<f64>, mass: f64, inertia: f64) -> (f64, f64) {
    let inv_sqrt_m = Matrix2::new(1.0 / mass.sqrt(), 0.0, 0.0, 1.0 / inertia.sqrt());
    let a = inv_sqrt_m * k * inv_sqrt_m;
    let eig = SymmetricEigen::new(a);
    let mut w2 = [eig.eigenvalues[0].max(0.0), eig.eigenvalues[1].max(0.0)];
    if w2[0] > w2[1] {
        w2.swap(0, 1);
    }
    (w2[0].sqrt() / (2.0 * PI), w2[1].sqrt() / (2.0 * PI))
}

/// Build the full 6x6 stiffness matrix `K` (in `[u_x, u_y, u_z, θ_x, θ_y, θ_z]` at the body COM)
/// and solve for all 6 rigid-body suspension modes.
///
/// `inertia_diag = [I_xx, I_yy, I_zz]` in `kg·m²`.
#[must_use]
pub fn analyze_ribbon_6dof(
    ribbon: &RibbonSpec,
    mat: &Material,
    body_mass_kg: f64,
    inertia_diag: [f64; 3],
) -> (Matrix6<f64>, SixDofModalReport) {
    let h = ribbon.height_mm * MM;
    let w = ribbon.width_mm * MM;
    let t = ribbon.thickness_mm * MM;
    let weight = body_mass_kg * G0;
    let area = w * t;

    let j = rect_torsion_j(w, t);
    let kappa_free_one = mat.shear_modulus() * j / h;
    let warping_factor = vlasov_warping_factor(h, w, t, mat);
    let kappa_el_one = kappa_free_one * warping_factor;

    let plate_factor = if w / t > 5.0 {
        1.0 / (1.0 - mat.poisson * mat.poisson)
    } else {
        1.0
    };
    let ei_soft = (mat.youngs_modulus * plate_factor) * (w * t.powi(3) / 12.0);
    let ei_stiff = mat.youngs_modulus * (t * w.powi(3) / 12.0);

    let (kappa_free, kappa_elastic, kappa_gravity, k_zz, k_soft_com, k_stiff_com, max_tension) =
        match ribbon.topology {
            SuspensionTopology::TopHanging { com_drop_mm } => {
                let d = com_drop_mm * MM;
                let k_grav = weight * w * w / (12.0 * h);
                let k_ax = mat.youngs_modulus * area / h;
                let k_soft_tip = tensioned_beam_stiffness_2x2(h, ei_soft, weight);
                let k_stiff_tip = tensioned_beam_stiffness_2x2(h, ei_stiff, weight);
                (
                    kappa_free_one,
                    kappa_el_one,
                    k_grav,
                    k_ax,
                    planar_stiffness_at_com(&k_soft_tip, d, weight),
                    planar_stiffness_at_com(&k_stiff_tip, d, weight),
                    weight,
                )
            }
            SuspensionTopology::TautBand {
                preload_n,
                hub_half_height_mm,
            } => {
                let r_hub = hub_half_height_mm * MM;
                // Worst-case vertical axis: upper ribbon carries preload + W/2, lower carries preload - W/2
                let t_up = preload_n + 0.5 * weight;
                let t_dn = (preload_n - 0.5 * weight).max(0.01 * preload_n);
                let k_grav = (t_up + t_dn) * w * w / (12.0 * h);
                let k_ax = 2.0 * mat.youngs_modulus * area / h;

                // Upper ribbon runs downward from top clamp to +r_hub: u_up = u_cm + r_hub*θ, θ_up = -θ.
                // Lower ribbon runs upward from bottom clamp to -r_hub: u_dn = u_cm - r_hub*θ, θ_dn = +θ.
                // Both contribute positive +2|k12|r_hub rocking stiffness and cancel u-θ cross-coupling!
                let combine_pair = |ei: f64| -> Matrix2<f64> {
                    let k_up = tensioned_beam_stiffness_2x2(h, ei, t_up);
                    let k_dn = tensioned_beam_stiffness_2x2(h, ei, t_dn);
                    let j_up = Matrix2::new(1.0, r_hub, 0.0, -1.0);
                    let j_dn = Matrix2::new(1.0, -r_hub, 0.0, 1.0);
                    j_up.transpose() * k_up * j_up + j_dn.transpose() * k_dn * j_dn
                };

                (
                    2.0 * kappa_free_one,
                    2.0 * kappa_el_one,
                    k_grav,
                    k_ax,
                    combine_pair(ei_soft),
                    combine_pair(ei_stiff),
                    t_up,
                )
            }
        };

    let kappa_total = kappa_elastic + kappa_gravity;
    let q_dilution = kappa_total / kappa_elastic;

    // Assemble full 6x6 stiffness matrix in [u_x, u_y, u_z, θ_x, θ_y, θ_z]
    let mut k6 = Matrix6::zeros();
    k6[(0, 0)] = k_soft_com[(0, 0)];
    k6[(0, 4)] = k_soft_com[(0, 1)];
    k6[(4, 0)] = k_soft_com[(1, 0)];
    k6[(4, 4)] = k_soft_com[(1, 1)];
    k6[(1, 1)] = k_stiff_com[(0, 0)];
    k6[(1, 3)] = -k_stiff_com[(0, 1)];
    k6[(3, 1)] = -k_stiff_com[(1, 0)];
    k6[(3, 3)] = k_stiff_com[(1, 1)];
    k6[(2, 2)] = k_zz;
    k6[(5, 5)] = kappa_total;

    let f_torsion_hz = (kappa_total / inertia_diag[2]).sqrt() / (2.0 * PI);
    let f_bounce_hz = (k_zz / body_mass_kg).sqrt() / (2.0 * PI);
    let (f_soft_lower_hz, f_soft_upper_hz) =
        solve_2dof_modes_hz(&k_soft_com, body_mass_kg, inertia_diag[1]);
    let (f_stiff_lower_hz, f_stiff_upper_hz) =
        solve_2dof_modes_hz(&k_stiff_com, body_mass_kg, inertia_diag[0]);

    let min_parasitic_hz = f_soft_lower_hz
        .min(f_soft_upper_hz)
        .min(f_stiff_lower_hz)
        .min(f_stiff_upper_hz)
        .min(f_bounce_hz);

    let axial_sag_mm = (weight / k_zz) * 1e3;
    let axial_stress = max_tension / area;
    let axial_safety_factor = mat.design_stress / axial_stress.max(1.0);

    let report = SixDofModalReport {
        kappa_free_warping: kappa_free,
        warping_factor,
        kappa_gravity,
        kappa_total,
        q_dilution,
        f_torsion_hz,
        f_soft_lower_hz,
        f_soft_upper_hz,
        f_stiff_lower_hz,
        f_stiff_upper_hz,
        f_bounce_hz,
        min_parasitic_hz,
        mode_separation_ratio: min_parasitic_hz / f_torsion_hz.max(1e-9),
        axial_sag_mm,
        axial_safety_factor,
    };

    (k6, report)
}
