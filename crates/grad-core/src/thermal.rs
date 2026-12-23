//! Diamond D5: First-principles multi-shell radiative + conductive thermal enclosure network,
//! cylindrical gradient homogenization, laser absorption heating, and active PID/TEC power budget.
//!
//! Derives internal chamber temperature fluctuation (`ΔT_chamber`) and asymmetric spatial gradient
//! (`∇T_chamber`) from real outdoor/building ambient swings instead of assuming fixed mK numbers.
//!
//! Citations:
//! - Incropera & DeWitt, *Fundamentals of Heat and Mass Transfer* (linearized radiative exchange
//!   `h_r = 4 ε_eff σ T³`, grey-body enclosure series emissivity).
//! - CODATA 2018 exact Stefan-Boltzmann constant `σ_SB = 5.670374419e-8 W m⁻² K⁻⁴`.

use std::f64::consts::PI;

use nalgebra::Complex;
use serde::{Deserialize, Serialize};

use crate::environment::Environment;
use crate::gravity::MM;
use crate::materials::Material;

/// Exact SI Stefan-Boltzmann constant `σ_SB`, W / (m²·K⁴).
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

/// Multi-shell thermal enclosure specification around one crossed-bar vacuum chamber.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ThermalEnclosureSpec {
    /// Mass of outer thermal/Mu-Metal shell per axis, kg.
    pub outer_shell_mass_kg: f64,
    /// Specific heat of outer shell, J/(kg·K).
    pub outer_shell_cp: f64,
    /// Thermal conductivity of outer shell wall (for circumferential gradient homogenization), W/(m·K).
    pub outer_shell_k_w_mk: f64,
    /// Wall thickness of outer shell, mm.
    pub outer_shell_thick_mm: f64,
    /// Outer shell radius, mm.
    pub outer_shell_radius_mm: f64,
    /// Outer insulation conductance to ambient (foam/aerogel jacket), W/K.
    pub outer_insulation_g_w_k: f64,
    /// Emissivity of Invar chamber outer surface (e.g. `0.05` gold-plated, `0.55` bare oxidized).
    pub eps_chamber_outer: f64,
    /// Emissivity of outer radiation shield inner surface.
    pub eps_shield_inner: f64,
    /// Parallel conductive conductance across vacuum gap (kinematic PEEK/Macor standoffs + wiring), W/K.
    pub standoff_g_w_k: f64,
    /// Emissivity of suspended bar / gold-coated tungsten bobs inside the vacuum chamber.
    pub eps_bar: f64,
    /// Active outer-shell PID/Peltier loop gain (`0.0` = purely passive; `50.0` = active mK oven).
    pub active_pid_gain: f64,
    /// Thermoelectric cooler (TEC) coefficient of performance for active power budget.
    pub tec_cop: f64,
    /// Fractional laser power drift over a measurement dwell (drives bar heating drift).
    pub laser_power_rel_drift: f64,
}

impl ThermalEnclosureSpec {
    /// Passive field-portable vacuum-gap + gold-coated radiation shield + 15 mm aerogel jacket.
    pub const FIELD_PORTABLE_VACUUM_GOLD: Self = Self {
        outer_shell_mass_kg: 1.8,
        outer_shell_cp: 500.0,
        outer_shell_k_w_mk: 30.0, // composite Mu-Metal + thin Al thermal spreader
        outer_shell_thick_mm: 2.0,
        outer_shell_radius_mm: 96.0,
        outer_insulation_g_w_k: 0.20, // 15 mm aerogel/foam jacket around ~0.16 m² outer shell
        eps_chamber_outer: 0.05,      // 2 µm sputtered Au low-emissivity exterior
        eps_shield_inner: 0.05,       // polished Au/Al radiation shield
        standoff_g_w_k: 0.005,        // 3x kinematic PEEK/Macor standoffs + vacuum feedthrough leads
        eps_bar: 0.05,                // gold-coated tungsten bobs
        active_pid_gain: 0.0,         // zero-power passive portable head!
        tec_cop: 0.8,
        laser_power_rel_drift: 1.0e-3,
    };

    /// Bare un-coated oxidized metal baseline (no gold low-ε finish, demonstrates 15x radiative penalty).
    pub const BARE_OXIDIZED_UNCOATED: Self = Self {
        eps_chamber_outer: 0.60,
        eps_shield_inner: 0.60,
        standoff_g_w_k: 0.05,
        ..Self::FIELD_PORTABLE_VACUUM_GOLD
    };

    /// Active Peltier/PID ovenized enclosure (for fixed portal / heavy precision head).
    pub const ACTIVE_OVENIZED_PORTAL: Self = Self {
        active_pid_gain: 50.0,
        ..Self::FIELD_PORTABLE_VACUUM_GOLD
    };
}

/// Exact concentric grey-body enclosure effective emissivity:
/// `ε_eff = 1 / (1/ε_in + (A_in / A_out) * (1/ε_out - 1))`.
#[must_use]
pub fn grey_body_effective_emissivity(eps_in: f64, eps_out: f64, area_ratio_in_to_out: f64) -> f64 {
    let denom = (1.0 / eps_in) + area_ratio_in_to_out * (1.0 / eps_out - 1.0);
    1.0 / denom
}

/// Exact linearized radiative thermal conductance `G_rad = 4 ε_eff σ_SB T³ A`, W/K.
#[must_use]
pub fn radiative_conductance_w_k(eps_eff: f64, area_m2: f64, temp_k: f64) -> f64 {
    4.0 * eps_eff * STEFAN_BOLTZMANN * temp_k.powi(3) * area_m2
}

/// Exact cylindrical circumferential gradient homogenization factor for an `m = 1` external
/// dipole temperature asymmetry: `ΔT_in / ΔT_out = Bi_θ / (1 + Bi_θ)`, where
/// `Bi_θ = h_gap R² / (k_wall t_wall)`.
#[must_use]
pub fn cylindrical_gradient_attenuation(
    h_gap_w_m2k: f64,
    radius_m: f64,
    wall_thick_m: f64,
    wall_k_w_mk: f64,
) -> f64 {
    let bi_theta = (h_gap_w_m2k * radius_m * radius_m) / (wall_k_w_mk * wall_thick_m);
    bi_theta / (1.0 + bi_theta)
}

/// Solve the exact 3-node complex thermal RC cascade `(C1, G_ext) -> (C2, G12) -> (C3, G23)`
/// at frequency `freq_hz`, returning `(|H_outer(f)|, |H_chamber(f)|, |H_bar(f)|)`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn thermal_cascade_transfer_mags(
    c1: f64,
    g_ext: f64,
    c2: f64,
    g12: f64,
    c3: f64,
    g23: f64,
    freq_hz: f64,
) -> (f64, f64, f64) {
    let omega = 2.0 * PI * freq_hz;
    let i_w = |c: f64| Complex::new(0.0, omega * c);

    // Exact ladder admittance reduction from inner node 3 outward:
    // Node 3: (G23 + iω C3) T3 = G23 T2  =>  H32 = T3 / T2 = G23 / (G23 + iω C3)
    let y3 = Complex::new(g23, omega * c3);
    let h32 = Complex::new(g23, 0.0) / y3;
    // Equivalent load admittance seen by node 2 looking into node 3:
    // Y_load2 = G23 * (1 - H32) = (iω C3 * G23) / (G23 + iω C3)
    let y_load2 = Complex::new(g23, 0.0) * (Complex::new(1.0, 0.0) - h32);

    // Node 2: (G12 + iω C2 + Y_load2) T2 = G12 T1  =>  H21 = T2 / T1
    let y2_tot = Complex::new(g12, 0.0) + i_w(c2) + y_load2;
    let h21 = Complex::new(g12, 0.0) / y2_tot;
    let y_load1 = Complex::new(g12, 0.0) * (Complex::new(1.0, 0.0) - h21);

    // Node 1: (G_ext + iω C1 + Y_load1) T1 = G_ext T_amb  =>  H10 = T1 / T_amb
    let y1_tot = Complex::new(g_ext, 0.0) + i_w(c1) + y_load1;
    let h10 = Complex::new(g_ext, 0.0) / y1_tot;

    let h_outer = h10;
    let h_chamber = h10 * h21;
    let h_bar = h_chamber * h32;
    (h_outer.norm(), h_chamber.norm(), h_bar.norm())
}

/// Complete first-principles Diamond D5 thermal enclosure & laser heating report.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ThermalReport {
    /// Vacuum-gap radiative conductance between shield and Invar chamber, W/K.
    pub g_rad_12_w_k: f64,
    /// Parallel conductive standoff conductance across vacuum gap, W/K.
    pub g_cond_12_w_k: f64,
    /// Total chamber-to-bar conductance (2 taut-band silica ribbons + internal radiation), W/K.
    pub g_23_w_k: f64,
    /// Outer shell thermal time constant `C1 / G_ext`, s.
    pub tau_outer_s: f64,
    /// Invar chamber thermal time constant `C2 / G_12`, s.
    pub tau_chamber_s: f64,
    /// Suspended bar thermal time constant `C3 / G_23`, s.
    pub tau_bar_s: f64,
    /// Thermal transfer attenuation `|H_chamber|` at 10-minute external field gust (`1/600 Hz`).
    pub gust_attenuation: f64,
    /// Combined 2-shell cylindrical gradient homogenization factor `∇T_chamber / ∇T_amb`.
    pub gradient_homogenization: f64,
    /// Derived Invar chamber temperature fluctuation over `dwell_s`, K.
    pub chamber_delta_temp_k: f64,
    /// Derived asymmetric gradient across Invar chamber over `dwell_s`, K.
    pub chamber_grad_temp_k: f64,
    /// Steady-state bar temperature rise from absorbed optical readout power, K.
    pub bar_laser_temp_rise_k: f64,
    /// Dwell-window bar temperature drift driven by optical power fluctuation, K.
    pub bar_laser_drift_k: f64,
    /// Steady-state active TEC/heater electrical power (`0.0` for purely passive portable), W.
    pub active_power_w: f64,
}

/// External ambient thermal disturbance profile inferred from deployment environment.
fn external_ambient_profile(env: &Environment) -> (f64, f64, f64) {
    // Returns (diurnal_peak_to_peak_k, gust_10min_amp_k, external_asym_grad_k)
    match env.id {
        "portable_quiet" => (10.0, 1.5, 2.0),  // rural outdoor sun/wind/diurnal
        "portable_urban" => (4.0, 2.0, 1.5),   // indoor HVAC cycling + drafts
        "fixed_portal" => (6.0, 1.0, 1.0),     // sheltered pier / portal housing
        "mobile_vehicle" => (12.0, 3.0, 3.0),  // vehicle cabin / outdoor sun
        _ => (8.0, 1.5, 2.0),
    }
}

/// Derive full first-principles thermal enclosure dynamics, dwell-window internal `ΔT` & `∇T`,
/// laser absorption heating, and active power budget for a crossed-bar torsion head.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn analyze_crossed_bar_thermal(
    spec: &ThermalEnclosureSpec,
    env: &Environment,
    dwell_s: f64,
    chamber_radius_mm: f64,
    chamber_wall_mm: f64,
    chamber_mass_kg: f64,
    housing_mat: &Material,
    flexure_mat: &Material,
    mass_mat: &Material,
    bar_length_m: f64,
    end_mass_kg: f64,
    bob_radius_mm: f64,
    ribbon_height_mm: f64,
    ribbon_width_mm: f64,
    ribbon_thickness_mm: f64,
    absorbed_laser_power_w: f64,
) -> ThermalReport {
    let t_k = env.temp_k;
    let r_ch = chamber_radius_mm * MM;
    let t_ch = chamber_wall_mm * MM;
    let r_out = spec.outer_shell_radius_mm.max(chamber_radius_mm + 8.0) * MM;
    let t_out = spec.outer_shell_thick_mm * MM;

    // 1:1 cylinder total exterior surface area: side 2π R (2R) + 2 caps (2π R²) = 6π R²
    let a_ch = 6.0 * PI * r_ch * r_ch;
    let a_out = 6.0 * PI * r_out * r_out;

    // Stage 1 -> 2: Vacuum gap radiative + standoff conduction
    let eps_eff_12 = grey_body_effective_emissivity(
        spec.eps_chamber_outer,
        spec.eps_shield_inner,
        (a_ch / a_out).min(1.0),
    );
    let g_rad_12 = radiative_conductance_w_k(eps_eff_12, a_ch, t_k);
    let g_12 = g_rad_12 + spec.standoff_g_w_k;

    // Stage 2 -> 3: Chamber to suspended dumbbell bar (2 taut-band ribbons + radiative surface)
    let a_rib = (ribbon_width_mm * MM) * (ribbon_thickness_mm * MM);
    let g_rib = 2.0 * flexure_mat.thermal_cond * a_rib / (ribbon_height_mm * MM);
    let r_bob = bob_radius_mm * MM;
    let a_bar = 2.0 * (4.0 * PI * r_bob * r_bob) + bar_length_m * 2.0 * (0.008 + 0.006);
    let eps_eff_23 = grey_body_effective_emissivity(spec.eps_bar, spec.eps_chamber_outer, (a_bar / a_ch).min(1.0));
    let g_rad_23 = radiative_conductance_w_k(eps_eff_23, a_bar, t_k);
    let g_23 = g_rib + g_rad_23;

    // Thermal capacitances (J/K)
    let c1 = spec.outer_shell_mass_kg * spec.outer_shell_cp;
    let c2 = chamber_mass_kg * housing_mat.specific_heat;
    let beam_mass = bar_length_m * 0.008 * 0.006 * flexure_mat.density;
    let c3 = 2.0 * end_mass_kg * mass_mat.specific_heat + beam_mass * flexure_mat.specific_heat;

    let tau_outer = c1 / spec.outer_insulation_g_w_k;
    let tau_chamber = c2 / g_12;
    let tau_bar = c3 / g_23;

    // Frequency-domain attenuation at diurnal (86400 s) & 10-minute field gust (600 s)
    let f_diurnal = 1.0 / 86_400.0;
    let f_gust = 1.0 / 600.0;
    let (_, h_ch_diurnal, _) =
        thermal_cascade_transfer_mags(c1, spec.outer_insulation_g_w_k, c2, g_12, c3, g_23, f_diurnal);
    let (_, h_ch_gust, _) =
        thermal_cascade_transfer_mags(c1, spec.outer_insulation_g_w_k, c2, g_12, c3, g_23, f_gust);

    let (diurnal_p2p, gust_amp, ext_grad) = external_ambient_profile(env);
    let pid_atten = 1.0 / (1.0 + spec.active_pid_gain.max(0.0));

    // Worst-case dwell temperature excursion `ΔT(dwell) = A * |H(f)| * min(1, 2π f dwell)`
    let dt_diurnal = 0.5 * diurnal_p2p * h_ch_diurnal * (2.0 * PI * f_diurnal * dwell_s).min(1.0);
    let dt_gust = gust_amp * h_ch_gust * (2.0 * PI * f_gust * dwell_s).min(1.0);
    let chamber_delta_temp_k = dt_diurnal.hypot(dt_gust) * pid_atten;

    // 2-stage cylindrical Biot homogenization of asymmetric external thermal gradient
    let h_ext_area = spec.outer_insulation_g_w_k / a_out;
    let h_12_area = g_12 / a_ch;
    let atten_shell_1 =
        cylindrical_gradient_attenuation(h_ext_area, r_out, t_out, spec.outer_shell_k_w_mk);
    let atten_shell_2 =
        cylindrical_gradient_attenuation(h_12_area, r_ch, t_ch, housing_mat.thermal_cond);
    let gradient_homogenization = atten_shell_1 * atten_shell_2;
    // Time-varying gradient drift over dwell (slow sun/wind shift over ~1800 s + gust)
    let f_grad = 1.0 / 1800.0;
    let grad_dwell_frac = (2.0 * PI * f_grad * dwell_s).min(1.0);
    let chamber_grad_temp_k = ext_grad * gradient_homogenization * grad_dwell_frac * pid_atten;

    // Laser absorption heating on suspended bar
    let bar_laser_temp_rise_k = absorbed_laser_power_w / g_23;
    let bar_laser_drift_k = bar_laser_temp_rise_k * spec.laser_power_rel_drift;

    // Active TEC electrical power (only if active PID control is enabled)
    let active_power_w = if spec.active_pid_gain > 0.0 {
        spec.outer_insulation_g_w_k * (0.5 * diurnal_p2p + gust_amp) / spec.tec_cop.max(0.1)
    } else {
        0.0
    };

    ThermalReport {
        g_rad_12_w_k: g_rad_12,
        g_cond_12_w_k: spec.standoff_g_w_k,
        g_23_w_k: g_23,
        tau_outer_s: tau_outer,
        tau_chamber_s: tau_chamber,
        tau_bar_s: tau_bar,
        gust_attenuation: h_ch_gust,
        gradient_homogenization,
        chamber_delta_temp_k,
        chamber_grad_temp_k,
        bar_laser_temp_rise_k,
        bar_laser_drift_k,
        active_power_w,
    }
}
