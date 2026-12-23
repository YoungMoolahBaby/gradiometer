//! Diamond D1 + D9: First-principles mechanical dissipation, Gretarsson-Harry/Penn fused-silica
//! surface-loss Q, Lifshitz-Roukes thermoelastic damping (TED), free-molecular narrow-gap
//! squeeze-film gas damping, and UHV outgassing / passive SAES NEG getter lifetime.
//!
//! Citations:
//! - Zener, Phys. Rev. 53, 90 (1938); Lifshitz & Roukes, Phys. Rev. B 61, 5600 (2000) (exact TED).
//! - Gretarsson & Harry, Rev. Sci. Instrum. 70, 4081 (1999); Penn et al., Phys. Lett. A 352, 3 (2006)
//!   (fused-silica bulk + surface-damage mechanical loss `φ(t) = φ_bulk + μ_s (d_s φ_s) / t`).
//! - Epstein, Phys. Rev. 23, 710 (1924); Cavalleri et al. (LPF), PRL 103, 140601 (2009).
//! - O'Hanlon, *A User's Guide to Vacuum Technology* (3rd ed.) & SAES CapaciTorr NEG datasheets.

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
/// Seconds per Julian year (`365.25 * 86400`).
pub const SECONDS_PER_YEAR: f64 = 31_557_600.0;

/// Fused-silica ribbon surface preparation (Gretarsson & Harry 1999 / Penn et al. 2006).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SurfaceFinish {
    /// Flame / CO₂-laser polished Suprasil (`d_s φ_s = 1.5e-11 m`, LIGO-class).
    FlamePolished,
    /// Precision chemical etch / fine lap (`d_s φ_s = 1.5e-10 m`).
    FineEtched,
    /// As-cut / mechanically ground silica (`d_s φ_s = 1.0e-9 m`, microcrack damage layer).
    AsCutGround,
}

impl SurfaceFinish {
    /// Surface dissipation product `d_s * φ_s`, in m (Penn et al. Phys. Lett. A 2006).
    #[must_use]
    pub fn ds_phi_s_m(self) -> f64 {
        match self {
            Self::FlamePolished => 1.5e-11,
            Self::FineEtched => 1.5e-10,
            Self::AsCutGround => 1.0e-9,
        }
    }
}

/// First-principles intrinsic loss angle `φ_int(t) = φ_bulk + 3 * (d_s φ_s) / t` for a thin
/// rectangular fused-silica flexure ribbon of thickness `thickness_m` in torsion/bending
/// (Gretarsson & Harry 1999; `μ_s = 3` surface-energy weight for thin strip bending/torsion).
#[must_use]
pub fn silica_surface_loss_angle(thickness_m: f64, finish: SurfaceFinish) -> f64 {
    let phi_bulk = 1.0e-7; // Suprasil room-temp bulk loss (Penn et al. 2006)
    phi_bulk + 3.0 * finish.ds_phi_s_m() / thickness_m.max(1e-9)
}

/// Sealed UHV vacuum chamber outgassing & passive SAES NEG getter specification (Diamond D9).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VacuumSystemSpec {
    /// Baked Invar-36 / Au interior outgassing rate, `Pa·m³ / (s·m²)` (150 °C instrument bake).
    pub metal_outgas_pa_m_s: f64,
    /// Baked ceramic / Macor insulator interior surface area, m².
    pub ceramic_area_m2: f64,
    /// Baked ceramic / Macor outgassing rate, `Pa·m³ / (s·m²)`.
    pub ceramic_outgas_pa_m_s: f64,
    /// Exposed polymer (e.g. bare PEEK) surface area inside UHV, m² (`0.0` if bellows/ceramic-tipped).
    pub exposed_polymer_area_m2: f64,
    /// Polymer outgassing rate, `Pa·m³ / (s·m²)` (`1.33e-4` for unbaked/lightly baked PEEK).
    pub polymer_outgas_pa_m_s: f64,
    /// ConFlat metal-gasket seal leak rate, `Pa·m³/s`.
    pub seal_leak_pa_m3_s: f64,
    /// Passive SAES NEG cartridge effective pumping speed through port conductance, `m³/s` (`1 L/s = 1e-3 m³/s`).
    pub neg_speed_m3_s: f64,
    /// Passive SAES NEG active-gas sorption capacity before re-activation, `Pa·m³` (`1 Torr·L = 0.1333 Pa·m³`).
    pub neg_capacity_pa_m3: f64,
}

impl VacuumSystemSpec {
    /// Clean 150 °C-baked all-metal/ceramic UHV chamber + SAES CapaciTorr D400-2 NEG (`30 L/s`, `100 Torr·L`),
    /// with Ti/Macor-tipped caging (zero bare polymer inside UHV).
    pub const CLEAN_ALL_METAL_NEG: Self = Self {
        metal_outgas_pa_m_s: 5.0e-10 * PA_PER_TORR * 10.0, // 5e-10 Torr·L/(s·cm²) -> 6.67e-7 Pa·m/s
        ceramic_area_m2: 8.0e-3,                            // 80 cm² Macor/sapphire insulators
        ceramic_outgas_pa_m_s: 2.0e-9 * PA_PER_TORR * 10.0, // 2e-9 Torr·L/(s·cm²)
        exposed_polymer_area_m2: 0.0,
        polymer_outgas_pa_m_s: 1.0e-6 * PA_PER_TORR * 10.0,
        seal_leak_pa_m3_s: 1.0e-9 * PA_PER_TORR * 1e-3, // 1e-9 Torr·L/s ConFlat
        neg_speed_m3_s: 0.030,                          // 30 L/s effective port-limited NEG speed
        neg_capacity_pa_m3: 100.0 * PA_PER_TORR * 1e-3, // 100 Torr·L = 13.33 Pa·m³ capacity
    };

    /// Counterexample: raw unbaked PEEK caging ring (`30 cm²`) placed directly inside the UHV chamber.
    pub const WITH_RAW_PEEK_IN_UHV: Self = Self {
        exposed_polymer_area_m2: 3.0e-3,                    // 30 cm² bare PEEK ring
        polymer_outgas_pa_m_s: 1.0e-5 * PA_PER_TORR * 10.0, // 1e-5 Torr·L/(s·cm²) unbaked PEEK
        ..Self::CLEAN_ALL_METAL_NEG
    };
}

/// First-principles UHV outgassing, equilibrium pressure, and NEG getter service-life report.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VacuumLifetimeReport {
    /// Total internal outgassing + seal leak load `Q_out`, `Pa·m³/s`.
    pub total_outgas_pa_m3_s: f64,
    /// Derived steady-state sealed pressure `P_eq = Q_out / S_NEG`, Pa.
    pub equilibrium_pressure_pa: f64,
    /// Derived equilibrium pressure, Torr.
    pub equilibrium_pressure_torr: f64,
    /// Sealed NEG getter service lifetime `C_NEG / Q_out` before re-activation, years.
    pub neg_lifetime_years: f64,
    /// True if `P_eq <= required_vacuum_pa` AND `neg_lifetime_years >= 2.0`.
    pub vacuum_sustained: bool,
}

/// Compute equilibrium pressure and sealed NEG getter lifetime for a chamber of interior radius `r_in_mm`.
#[must_use]
pub fn analyze_vacuum_lifetime(
    spec: &VacuumSystemSpec,
    chamber_inner_radius_mm: f64,
    required_vacuum_pa: f64,
) -> VacuumLifetimeReport {
    let r_in = chamber_inner_radius_mm * MM;
    let a_metal = 6.0 * PI * r_in * r_in; // 1:1 cylindrical interior surface area
    let q_tot = a_metal * spec.metal_outgas_pa_m_s
        + spec.ceramic_area_m2 * spec.ceramic_outgas_pa_m_s
        + spec.exposed_polymer_area_m2 * spec.polymer_outgas_pa_m_s
        + spec.seal_leak_pa_m3_s;
    let p_eq = q_tot / spec.neg_speed_m3_s.max(1e-12);
    let life_yr = (spec.neg_capacity_pa_m3 / q_tot.max(1e-30)) / SECONDS_PER_YEAR;
    VacuumLifetimeReport {
        total_outgas_pa_m3_s: q_tot,
        equilibrium_pressure_pa: p_eq,
        equilibrium_pressure_torr: p_eq / PA_PER_TORR,
        neg_lifetime_years: life_yr,
        vacuum_sustained: p_eq <= required_vacuum_pa && life_yr >= 2.0,
    }
}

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
    /// Diamond D9: Derived Gretarsson-Harry surface-loss intrinsic Q (flame-polished vs as-cut).
    pub q_surface_derived: f64,
    /// Diamond D9: As-cut un-polished silica Q (shows why flame/CO2-laser polishing is mandatory).
    pub q_as_cut_comparison: f64,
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

    // 1. Structural loss (Diamond D9: derived Gretarsson-Harry bulk + surface-damage loss for
    //    fused silica; falls back to material loss_angle for metallic flexures; diluted by preload)
    let is_silica = flexure_mat.name.contains("Silica");
    let phi_intrinsic = if is_silica {
        silica_surface_loss_angle(t_m, SurfaceFinish::FlamePolished)
    } else {
        flexure_mat.loss_angle
    };
    let q_surface_derived = 1.0 / phi_intrinsic;
    let q_as_cut_comparison = 1.0 / silica_surface_loss_angle(t_m, SurfaceFinish::AsCutGround);
    let inv_q_struct = phi_intrinsic / q_dilution;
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
        q_surface_derived,
        q_as_cut_comparison,
    }
}
