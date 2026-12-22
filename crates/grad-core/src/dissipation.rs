//! Diamond D1: First-principles mechanical dissipation, thermoelastic damping (TED), and
//! free-molecular narrow-gap squeeze-film gas damping vs chamber vacuum pressure.
//!
//! Citations:
//! - Zener, Phys. Rev. 53, 90 (1938); Lifshitz & Roukes, Phys. Rev. B 61, 5600 (2000) (exact TED).
//! - Epstein, Phys. Rev. 23, 710 (1924); Christian, Vacuum 16, 175 (1966) (free-molecular drag).
//! - Cavalleri et al. (LISA Pathfinder), PRL 103, 140601 (2009) (narrow-gap confined gas damping).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::gravity::{K_B, MM};
use crate::materials::Material;
use crate::noise::DampingModel;

/// Molecular mass of dry nitrogen N₂ (`28.0134 g/mol`), kg.
pub const N2_MOLECULE_MASS_KG: f64 = 4.651_73e-26;
/// Kinetic diameter of N₂ molecule, m.
pub const N2_DIAMETER_M: f64 = 3.64e-10;
/// Pa per Torr (`101325 / 760`).
pub const PA_PER_TORR: f64 = 133.322_368_421;

/// Exact Lifshitz-Roukes (2000) thermoelastic damping loss `Q_TED⁻¹` for pure bending of a
/// rectangular strip of thickness `thickness_m` at angular frequency `omega = 2π f` and
/// temperature `temp_k`.
#[must_use]
pub fn lifshitz_roukes_ted_inv_q(
    mat: &Material,
    thickness_m: f64,
    freq_hz: f64,
    temp_k: f64,
) -> f64 {
    let chi = mat.thermal_diffusivity();
    let delta_e = mat.youngs_modulus * mat.cte * mat.cte * temp_k / (mat.density * mat.specific_heat);
    let omega = 2.0 * PI * freq_hz;
    let xi = thickness_m * (omega / (2.0 * chi)).sqrt();
    if xi < 1e-2 {
        // Exact Taylor limit as ξ -> 0: 6/ξ² - (6/ξ³)(sinh+sin)/(cosh+cos) = ξ² / 10
        return delta_e * (xi * xi / 10.0);
    }
    if xi > 40.0 {
        // Overflow-safe high-frequency limit: (sinh+sin)/(cosh+cos) -> 1
        return delta_e * (6.0 / (xi * xi) - 6.0 / xi.powi(3));
    }
    let ratio = (xi.sinh() + xi.sin()) / (xi.cosh() + xi.cos());
    delta_e * (6.0 / (xi * xi) - 6.0 * ratio / xi.powi(3))
}

/// Zener relaxation peak frequency `f_Zener = π χ / (2 t²)` where bending TED peaks, Hz.
#[must_use]
pub fn zener_peak_freq_hz(mat: &Material, thickness_m: f64) -> f64 {
    PI * mat.thermal_diffusivity() / (2.0 * thickness_m * thickness_m)
}

/// Mean free path `λ_mfp` of N₂ gas at pressure `pressure_pa` (Pa) and `temp_k` (K), in m.
#[must_use]
pub fn n2_mean_free_path_m(pressure_pa: f64, temp_k: f64) -> f64 {
    assert!(pressure_pa > 0.0, "pressure must be positive");
    K_B * temp_k / (2f64.sqrt() * PI * N2_DIAMETER_M * N2_DIAMETER_M * pressure_pa)
}

/// Free-molecular Knudsen number `Kn = λ_mfp / gap_m` (Kn >> 1 => pure free-molecular flow).
#[must_use]
pub fn knudsen_number(pressure_pa: f64, temp_k: f64, gap_m: f64) -> f64 {
    n2_mean_free_path_m(pressure_pa, temp_k) / gap_m
}

/// Narrow-gap free-molecular squeeze-film amplification factor (Cavalleri et al. PRL 2009 / LPF):
/// `1 + (s / (2π d0)) * ln(s / d0)` for a square pad of side `s = sqrt(A)` at gap `d0`.
#[must_use]
pub fn squeeze_film_amplification(pad_area_m2: f64, gap_m: f64) -> f64 {
    let s = pad_area_m2.sqrt();
    if s <= gap_m {
        return 1.0;
    }
    1.0 + (s / (2.0 * PI * gap_m)) * (s / gap_m).ln()
}

/// Linear viscous drag coefficient `b_gas` (N·s/m) on ONE tungsten bob (radius `r_bob_m`)
/// flanked on both sides by two electrode pads (`pad_area_m2`, gap `gap_m`) in N₂ at `pressure_pa`.
#[must_use]
pub fn bob_free_molecular_drag_n_s_m(
    pressure_pa: f64,
    temp_k: f64,
    r_bob_m: f64,
    pad_area_m2: f64,
    gap_m: f64,
) -> f64 {
    let coeff = pressure_pa * (2.0 * N2_MOLECULE_MASS_KG / (PI * K_B * temp_k)).sqrt();
    // 1. Unconfined Epstein (1924) diffuse-reflection drag on sphere: π R² (2 + π/4) * coeff_half
    //    Exact Epstein: b = π R² P sqrt(8 m / (π k_B T)) (1 + π/8) = 2 π R² (1 + π/8) * coeff
    let b_sphere = 2.0 * PI * r_bob_m * r_bob_m * (1.0 + PI / 8.0) * coeff;
    // 2. Two flanking electrode pads with Cavalleri/LPF narrow-gap confinement amplification
    let amp = squeeze_film_amplification(pad_area_m2, gap_m);
    let b_squeeze = 2.0 * pad_area_m2 * amp * coeff;
    b_sphere + b_squeeze
}

/// Complete first-principles dissipation & vacuum-requirement report for a crossed-bar torsion head.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DissipationReport {
    /// Chamber operating vacuum pressure, Pa.
    pub pressure_pa: f64,
    /// Chamber operating vacuum pressure, Torr.
    pub pressure_torr: f64,
    /// Knudsen number in the electrode gap (`>> 1` = free-molecular regime).
    pub knudsen_gap: f64,
    /// Narrow-gap squeeze-film damping amplification factor over unconfined flow.
    pub squeeze_amplification: f64,
    /// Intrinsic structural quality factor (after gravitational/preload Q-dilution).
    pub q_structural: f64,
    /// Thermoelastic damping (TED) quality factor on the torsion mode (via clamped-warping strain).
    pub q_ted_torsion: f64,
    /// Thermoelastic damping (TED) quality factor on the soft rocking parasitic mode.
    pub q_ted_rocking: f64,
    /// Free-molecular + squeeze-film gas quality factor at `pressure_pa`.
    pub q_gas: f64,
    /// Combined real effective quality factor `1 / (1/Q_struct + 1/Q_ted + 1/Q_gas)`.
    pub q_total: f64,
    /// Maximum allowable vacuum pressure (Pa) so gas loss stays `<= 10%` of structural loss
    /// (`Q_gas >= 10 * Q_struct`), setting the real hardware vacuum pump / NEG getter spec.
    pub required_vacuum_pa: f64,
    /// Same vacuum requirement in Torr.
    pub required_vacuum_torr: f64,
    /// Equivalent `DampingModel::Combined` for exact viscous-gas + structural-flexure noise PSD.
    pub combined_damping: DampingModel,
}

/// Derive full first-principles dissipation (`Q_struct`, `Q_TED`, `Q_gas(P)`, `Q_total`, and
/// required chamber vacuum `P_max`) for a crossed-bar torsion head.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn analyze_crossed_bar_dissipation(
    flexure_mat: &Material,
    ribbon_width_mm: f64,
    ribbon_thickness_mm: f64,
    warping_factor: f64,
    q_dilution: f64,
    bar_length_m: f64,
    bob_radius_mm: f64,
    izz_kg_m2: f64,
    f0_hz: f64,
    f_rock_hz: f64,
    pad_area_mm2: f64,
    gap_mm: f64,
    pressure_pa: f64,
    temp_k: f64,
) -> DissipationReport {
    let w_m = ribbon_width_mm * MM;
    let t_m = ribbon_thickness_mm * MM;
    let r_bob_m = bob_radius_mm * MM;
    let pad_area_m2 = pad_area_mm2 * MM * MM;
    let gap_m = gap_mm * MM;
    let r_arm = 0.5 * bar_length_m;
    let omega0 = 2.0 * PI * f0_hz;

    // 1. Structural loss (diluted by lossless preload/gravity tension)
    let inv_q_struct = flexure_mat.loss_angle / q_dilution;
    let q_structural = 1.0 / inv_q_struct;

    // 2. Thermoelastic Damping (Lifshitz-Roukes 2000):
    //    - Pure torsion is shear (0 TED), but Vlasov clamped warping carries energy fraction
    //      `f_warp = 1 - 1/W` in axial normal strain varying across ribbon width `w_m`.
    let f_warp = (1.0 - 1.0 / warping_factor.max(1.0)).max(0.0);
    let inv_q_ted_tors =
        (f_warp / q_dilution) * lifshitz_roukes_ted_inv_q(flexure_mat, w_m, f0_hz, temp_k);
    let q_ted_torsion = if inv_q_ted_tors > 0.0 {
        1.0 / inv_q_ted_tors
    } else {
        f64::INFINITY
    };
    let inv_q_ted_rock = lifshitz_roukes_ted_inv_q(flexure_mat, t_m, f_rock_hz, temp_k);
    let q_ted_rocking = if inv_q_ted_rock > 0.0 {
        1.0 / inv_q_ted_rock
    } else {
        f64::INFINITY
    };

    // 3. Free-molecular + narrow-gap squeeze-film gas damping on both end-bobs
    let b_bob = bob_free_molecular_drag_n_s_m(pressure_pa, temp_k, r_bob_m, pad_area_m2, gap_m);
    let b_tors_gas = 2.0 * r_arm * r_arm * b_bob;
    let inv_q_gas = b_tors_gas / (izz_kg_m2 * omega0);
    let q_gas = 1.0 / inv_q_gas.max(1e-30);

    // 4. Total Q & required vacuum pressure so gas loss <= 10% of structural loss
    let inv_q_solid = inv_q_struct + inv_q_ted_tors;
    let q_total = 1.0 / (inv_q_solid + inv_q_gas);
    // Since inv_q_gas is linear in pressure_pa:
    let required_vacuum_pa = pressure_pa * (0.10 * inv_q_solid / inv_q_gas.max(1e-30));

    // Ratio of viscous gas loss to solid structural loss at f0 (in millis for DampingModel::Combined)
    let ratio_millis = ((inv_q_gas / inv_q_solid) * 1000.0).round().clamp(0.0, 1_000_000.0) as u32;

    DissipationReport {
        pressure_pa,
        pressure_torr: pressure_pa / PA_PER_TORR,
        knudsen_gap: knudsen_number(pressure_pa, temp_k, gap_m),
        squeeze_amplification: squeeze_film_amplification(pad_area_m2, gap_m),
        q_structural,
        q_ted_torsion,
        q_ted_rocking,
        q_gas,
        q_total,
        required_vacuum_pa,
        required_vacuum_torr: required_vacuum_pa / PA_PER_TORR,
        combined_damping: DampingModel::Combined {
            gas_loss_ratio_millis: ratio_millis,
        },
    }
}
