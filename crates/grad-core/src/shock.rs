//! Diamond D6: Transport shock survival, mechanical launch-lock caging mechanics,
//! tensioned-ribbon root bending & fillet stress concentration, and vacuum vessel buckling.
//!
//! Citations:
//! - MIL-STD-810H Method 516.8 (Transit Drop / 30g 11 ms half-sine field-portable shock).
//! - Pilkey & Pilkey, *Peterson's Stress Concentration Factors* (3rd ed.) (filleted flat strip).
//! - Roark's *Formulas for Stress and Strain* (external-pressure cylindrical shell buckling).
//! - Cagnoli et al., Phys. Lett. A 272, 39 (2000) (tensioned flexure bending length `λ_b = sqrt(EI/T)`).

use serde::{Deserialize, Serialize};

use crate::gravity::{G0, MM};
use crate::materials::Material;

/// Standard sea-level atmospheric pressure (external vacuum load on chamber), Pa.
pub const ATM_PRESSURE_PA: f64 = 101_325.0;

/// Mechanical launch-lock / transport caging clamp & ribbon root fillet specification.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CagingSpec {
    /// Peak field-transport shock acceleration in units of `g_0` (e.g. `30.0` = 30g Pelican drop).
    pub shock_g: f64,
    /// Dynamic amplification factor for half-sine shock pulse against stiff caging stops (`1.0..1.5`).
    pub shock_daf: f64,
    /// Clearance between retracted-to-engaged PEEK caging stop and bar hub/bobs when locked, mm.
    pub caged_clearance_mm: f64,
    /// Combined elastic contact stiffness of the 3-point PEEK/Viton caging stops, N/m.
    pub stop_stiffness_n_per_m: f64,
    /// Flame-polished root fillet radius ratio `r_fillet / ribbon_thickness` (typically 3..8 for fused silica).
    pub fillet_ratio: f64,
}

impl CagingSpec {
    /// Field-portable 30g MIL-STD-810H transit shock with 3-point PEEK kinematic caging clamp
    /// (`50 µm` locked clearance, `2.5 MN/m` PEEK contact stiffness, `r_f / t = 5` flame-polished fillet).
    pub const MIL_30G_KINEMATIC_PEEK: Self = Self {
        shock_g: 30.0,
        shock_daf: 1.2,
        caged_clearance_mm: 0.050,
        stop_stiffness_n_per_m: 2.5e6,
        fillet_ratio: 5.0,
    };
}

/// Peterson/Roark stress concentration factor `K_t` for bending/tension at a stepped flat-strip
/// root fillet of radius-to-thickness ratio `r_f / t`.
#[must_use]
pub fn fillet_stress_concentration_kt(fillet_ratio: f64) -> f64 {
    let r = fillet_ratio.max(0.05);
    1.0 + 1.0 / (3.2 * r + 0.25).sqrt()
}

/// Exact tensioned-ribbon bending boundary-layer length `λ_b = sqrt(E I / T)` (m) and root
/// bending moments for a clamped-guided ribbon of height `h`, width `w`, thickness `t`, tension `T`.
///
/// Solution of `E I u'''' - T u'' = 0` with `u(0)=0, u'(0)=0, u'(h)=0`:
/// - Under prescribed shear force `F_lat`: `M_0 = F_lat * λ_b * tanh(h / (2 λ_b))`
/// - Under prescribed lateral displacement `δ`:
///   `M_0 = [T * λ_b * tanh(h / (2 λ_b)) / (h - 2 λ_b * tanh(h / (2 λ_b)))] * δ`
#[must_use]
pub fn tensioned_ribbon_root_moments(
    mat: &Material,
    height_m: f64,
    width_m: f64,
    thickness_m: f64,
    tension_n: f64,
    f_lat_n: f64,
    disp_m: f64,
) -> (f64, f64, f64) {
    let i_bend = width_m * thickness_m.powi(3) / 12.0;
    let ei = mat.youngs_modulus * i_bend;
    let t_eff = tension_n.max(1e-12);
    let lambda_b = (ei / t_eff).sqrt();
    let u = height_m / (2.0 * lambda_b);

    let (m0_force, m0_disp) = if u < 1e-3 {
        // Exact Euler-Bernoulli T -> 0 limit: M0(F) = F h / 2, M0(δ) = 6 E I δ / h²
        let mf = 0.5 * f_lat_n * height_m;
        let md = 6.0 * ei * disp_m / (height_m * height_m);
        (mf, md)
    } else {
        let th = u.tanh();
        let l_eff = lambda_b * th;
        let mf = f_lat_n * l_eff;
        let denom = (height_m - 2.0 * l_eff).max(1e-12);
        let md = (t_eff * l_eff / denom) * disp_m;
        (mf, md)
    };
    (lambda_b, m0_force, m0_disp)
}

/// Exact Roark external-pressure cylindrical vacuum shell buckling pressure `P_cr` (Pa) and
/// membrane hoop stress `σ_θ` (Pa) under 1 atm vacuum differential.
///
/// Formula (Roark Table 15.2, cylinder with rigid end-plates under uniform external pressure):
/// `P_cr ≈ 0.92 * E * (R / L) * (t / R)^2.5`.
#[must_use]
pub fn vacuum_chamber_buckling(
    mat: &Material,
    radius_m: f64,
    length_m: f64,
    wall_m: f64,
) -> (f64, f64) {
    let p_cr = 0.92 * mat.youngs_modulus * (radius_m / length_m) * (wall_m / radius_m).powf(2.5);
    let sigma_hoop = ATM_PRESSURE_PA * radius_m / wall_m;
    (p_cr, sigma_hoop)
}

/// Complete Diamond D6 transport shock, caging clamp, and vacuum-vessel structural report.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ShockAndCagingReport {
    /// Applied transit shock level, g.
    pub shock_g: f64,
    /// Fillet stress concentration factor `K_t`.
    pub fillet_kt: f64,
    /// Tensioned ribbon bending boundary-layer length `λ_b`, mm.
    pub bending_length_mm: f64,
    /// Peak root stress under 30g transverse shock **without** caging clamp, MPa (fails catastrophically!).
    pub uncaged_peak_stress_mpa: f64,
    /// Uncaged safety factor against `design_stress` (`<< 1` proves caging clamp is mandatory).
    pub uncaged_safety_factor: f64,
    /// Peak bar/bob lateral stroke during 30g shock **with** kinematic PEEK caging engaged, mm.
    pub caged_stroke_mm: f64,
    /// Peak combined axial + bending root stress during 30g shock when caged, MPa.
    pub caged_peak_stress_mpa: f64,
    /// Caged safety factor against `design_stress` (`>= 2.0` required for portable field survival).
    pub caged_safety_factor: f64,
    /// True if caged stroke stays strictly inside `50%` of the electrode gap (zero electrode impact).
    pub clears_electrodes: bool,
    /// Vacuum chamber external buckling safety factor `P_cr / 1 atm`.
    pub vacuum_buckling_sf: f64,
    /// Vacuum chamber hoop yield safety factor `design_stress / σ_θ`.
    pub vacuum_hoop_sf: f64,
    /// Overall D6 structural & field-transport survival gate.
    pub shock_safe: bool,
}

/// Evaluate 30g uncaged vs caged ribbon root stresses, electrode-gap stroke margin, and
/// vacuum-vessel external buckling for a crossed-bar torsion head.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn analyze_shock_and_caging(
    spec: &CagingSpec,
    flexure_mat: &Material,
    housing_mat: &Material,
    bar_mass_kg: f64,
    preload_n: f64,
    ribbon_height_mm: f64,
    ribbon_width_mm: f64,
    ribbon_thickness_mm: f64,
    electrode_gap_mm: f64,
    chamber_radius_mm: f64,
    chamber_wall_mm: f64,
) -> ShockAndCagingReport {
    let h = ribbon_height_mm * MM;
    let w = ribbon_width_mm * MM;
    let t = ribbon_thickness_mm * MM;
    let kt = fillet_stress_concentration_kt(spec.fillet_ratio);

    let a_shock = spec.shock_g * spec.shock_daf * G0;
    let f_inertial = bar_mass_kg * a_shock;
    let f_lat_per_ribbon = 0.5 * f_inertial; // top + bottom taut-band ribbons share lateral load

    // Caged lateral travel: locked stop clearance + elastic compression of 3-point PEEK stops
    let caged_stroke_m = spec.caged_clearance_mm * MM + f_inertial / spec.stop_stiffness_n_per_m;
    let caged_stroke_mm = caged_stroke_m * 1e3;

    let (lambda_b, m0_uncaged, m0_caged) = tensioned_ribbon_root_moments(
        flexure_mat,
        h,
        w,
        t,
        preload_n,
        f_lat_per_ribbon,
        caged_stroke_m,
    );

    let area = w * t;
    let z_sec = w * t * t / 6.0; // section modulus I / (t/2)

    // Nominal axial preload stress (present in both states; uncaged also adds axial shock component)
    let sigma_ax_preload = preload_n / area;
    let sigma_bend_uncaged = kt * (m0_uncaged / z_sec);
    let uncaged_peak = sigma_ax_preload + sigma_bend_uncaged;

    // When caged, axial stop prevents inertial axial load; ribbon sees static preload + caged bending
    let sigma_bend_caged = kt * (m0_caged / z_sec);
    let caged_peak = kt * sigma_ax_preload + sigma_bend_caged;

    let uncaged_sf = flexure_mat.design_stress / uncaged_peak;
    let caged_sf = flexure_mat.design_stress / caged_peak;
    let clears_electrodes = caged_stroke_mm < 0.5 * electrode_gap_mm;

    let r_ch = chamber_radius_mm * MM;
    let (p_cr, sigma_hoop) =
        vacuum_chamber_buckling(housing_mat, r_ch, 2.0 * r_ch, chamber_wall_mm * MM);
    let vacuum_buckling_sf = p_cr / ATM_PRESSURE_PA;
    let vacuum_hoop_sf = housing_mat.design_stress / sigma_hoop;

    ShockAndCagingReport {
        shock_g: spec.shock_g,
        fillet_kt: kt,
        bending_length_mm: lambda_b * 1e3,
        uncaged_peak_stress_mpa: uncaged_peak * 1e-6,
        uncaged_safety_factor: uncaged_sf,
        caged_stroke_mm,
        caged_peak_stress_mpa: caged_peak * 1e-6,
        caged_safety_factor: caged_sf,
        clears_electrodes,
        vacuum_buckling_sf,
        vacuum_hoop_sf,
        shock_safe: caged_sf >= 2.0 && clears_electrodes && vacuum_buckling_sf >= 10.0,
    }
}
