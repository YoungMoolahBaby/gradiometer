//! Diamond D2: Electromagnetic coupling, paramagnetic/remanent magnetic-gradient spoofing,
//! eddy-current damping (`Q_eddy`), and exact multi-shell Mu-Metal shielding (Sumner 1987).
//!
//! Citations:
//! - Sumner, Pendlebury & Smith, J. Phys. D: Appl. Phys. 20, 1095 (1987) (coaxial cylindrical shields).
//! - Landau & Lifshitz, *Electrodynamics of Continuous Media* (eddy-current drag on a sphere).
//! - CRC Handbook (tungsten `χ_m = +6.8e-5`, `σ = 1.82e7 S/m`; Earth mid-latitude `B = 50 µT`).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::gravity::{EOTVOS, MM};

/// Vacuum magnetic permeability `μ_0 = 4π × 10⁻⁷`, H/m.
pub const MU0: f64 = 4.0 * PI * 1e-7;
/// Nominal mid-latitude geomagnetic field, T (50 µT).
pub const EARTH_B_T: f64 = 50.0e-6;
/// Sintered tungsten volume magnetic susceptibility `χ_W` (dimensionless SI, paramagnetic).
pub const TUNGSTEN_CHI_SI: f64 = 6.8e-5;
/// Sintered tungsten electrical conductivity at 293 K, S/m.
pub const TUNGSTEN_SIGMA_S_M: f64 = 1.82e7;

/// Magnetic shield configuration (0, 1, or 2 concentric annealed Mu-Metal cylindrical shells).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MagneticShieldSpec {
    /// Relative permeability `μ_r` of annealed Mu-Metal (typically 20,000–50,000).
    pub mu_r: f64,
    /// Number of concentric shells (`0`, `1`, or `2`).
    pub layers: u8,
    /// Inner shell radius, mm.
    pub r1_mm: f64,
    /// Outer shell radius (used when `layers == 2`), mm.
    pub r2_mm: f64,
    /// Wall thickness of each Mu-Metal shell, mm.
    pub thickness_mm: f64,
    /// Residual magnetized field inside a degaussed Invar-36 chamber wall, T (e.g. `100 nT` after
    /// thermal anneal + AC degaussing; `3 mT` if un-degaussed!).
    pub chamber_remanent_b_t: f64,
    /// Residual trace-Fe remanent magnetization of tungsten proof masses, A/m
    /// (clean high-purity sintered W ≈ `1e-3 A/m`; contaminated/machined tool contact ≈ `0.1 A/m`).
    pub bob_remanent_m_a_m: f64,
}

impl MagneticShieldSpec {
    /// Dual-layer annealed Mu-Metal shield (`1 mm` walls, `μ_r = 25,000`) + degaussed Invar-36 chamber.
    pub const DUAL_MUMETAL_DEGAUSSED: Self = Self {
        mu_r: 25_000.0,
        layers: 2,
        r1_mm: 85.0,
        r2_mm: 96.0,
        thickness_mm: 1.0,
        chamber_remanent_b_t: 1.0e-7, // 100 nT after anneal + AC degauss
        bob_remanent_m_a_m: 1.0e-3,   // high-purity non-magnetic-tooled sintered W
    };

    /// Unshielded, un-degaussed baseline (demonstrates why EM shielding & degaussing are mandatory).
    pub const UNSHIELDED_UNDEGAUSSED: Self = Self {
        mu_r: 1.0,
        layers: 0,
        r1_mm: 85.0,
        r2_mm: 96.0,
        thickness_mm: 0.0,
        chamber_remanent_b_t: 3.0e-3, // 3 mT un-degaussed ferromagnetic Invar-36 wall!
        bob_remanent_m_a_m: 1.0e-2,
    };

    /// Exact transverse cylindrical magnetic shielding factor `S_B = B_ext / B_int`
    /// (Sumner, Pendlebury & Smith, J. Phys. D 1987).
    #[must_use]
    pub fn shielding_factor(&self) -> f64 {
        match self.layers {
            0 => 1.0,
            1 => 1.0 + (self.mu_r * self.thickness_mm) / (2.0 * self.r1_mm),
            _ => {
                let s1 = (self.mu_r * self.thickness_mm) / (2.0 * self.r1_mm);
                let s2 = (self.mu_r * self.thickness_mm) / (2.0 * self.r2_mm);
                let gap = (1.0 - (self.r1_mm / self.r2_mm).powi(2)).max(0.0);
                1.0 + s1 + s2 + s1 * s2 * gap
            }
        }
    }

    /// Shielding factor in dB (`20 log10(S_B)`).
    #[must_use]
    pub fn shielding_db(&self) -> f64 {
        20.0 * self.shielding_factor().log10()
    }
}

/// Magnetic field, gradient, and curvature of a steel vehicle dipole `m_dip` (A·m²) at distance `r_m`.
/// Returns `(B_t, dB_dr_t_m, d2B_dr2_t_m2)` along the dipole axis.
#[must_use]
pub fn vehicle_magnetic_dipole(m_dip_a_m2: f64, r_m: f64) -> (f64, f64, f64) {
    let pref = MU0 * m_dip_a_m2 / (2.0 * PI);
    let b = pref / r_m.powi(3);
    let grad_b = 3.0 * pref / r_m.powi(4);
    let curv_b = 12.0 * pref / r_m.powi(5);
    (b, grad_b, curv_b)
}

/// Complete electromagnetic & magnetic-spoofing budget for a crossed-bar torsion head.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MagneticsReport {
    /// Shielding factor `S_B = B_ext / B_int`.
    pub shielding_factor: f64,
    /// Shielding attenuation in dB.
    pub shielding_db: f64,
    /// Total internal residual DC magnetic field at the proof masses, T.
    pub internal_b_t: f64,
    /// Eddy-current rotational + translational quality factor `Q_eddy`.
    pub q_eddy: f64,
    /// Equivalent fake gravity gradient (Eötvös) caused by a passing 1,800 kg steel SUV
    /// (`m_dip = 500 A·m²` at `3 m`) via tungsten paramagnetism + remanent dipole coupling.
    pub vehicle_mag_spoof_e: f64,
    /// Unshielded (`S_B = 1`) magnetic spoof from the same steel SUV, for comparison, E.
    pub unshielded_spoof_e: f64,
    /// True if magnetic spoof `< 0.01 E` and `Q_eddy >= 10 * Q_struct` (`>= 1e7`).
    pub em_clean: bool,
}

/// Evaluate exact tungsten eddy-current damping (`Q_eddy`) and steel-vehicle magnetic gradient
/// spoofing inside `shield` for a crossed-bar dumbbell.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn analyze_crossed_bar_magnetics(
    shield: &MagneticShieldSpec,
    bar_length_m: f64,
    bob_radius_mm: f64,
    izz_kg_m2: f64,
    quadrupole_kg_m2: f64,
    f0_hz: f64,
    vehicle_dipole_a_m2: f64,
    vehicle_dist_m: f64,
) -> MagneticsReport {
    let r_arm = 0.5 * bar_length_m;
    let r_bob = bob_radius_mm * MM;
    let v_bob = (4.0 / 3.0) * PI * r_bob.powi(3);
    let omega0 = 2.0 * PI * f0_hz;

    let sb = shield.shielding_factor();
    let (b_veh, grad_veh, curv_veh) = vehicle_magnetic_dipole(vehicle_dipole_a_m2, vehicle_dist_m);

    // Internal static field = shielded Earth field + residual magnetized chamber wall
    let b_int = (EARTH_B_T / sb).hypot(shield.chamber_remanent_b_t);
    let grad_int = grad_veh / sb;

    // 1. Eddy-current torsional damping (2 tungsten spheres):
    //    - Rotational drag in uniform field: 2 * (2π/15) σ R^5 B_int² (Landau & Lifshitz)
    //    - Translational drag in gradient: 2 * R_arm² * (4π/15) σ R^5 (∇B_int)²
    let b_rot = 2.0 * (2.0 * PI / 15.0) * TUNGSTEN_SIGMA_S_M * r_bob.powi(5) * b_int * b_int;
    let b_trans = 2.0
        * r_arm
        * r_arm
        * (4.0 * PI / 15.0)
        * TUNGSTEN_SIGMA_S_M
        * r_bob.powi(5)
        * grad_int
        * grad_int;
    let inv_q_eddy = (b_rot + b_trans) / (izz_kg_m2 * omega0);
    let q_eddy = 1.0 / inv_q_eddy.max(1e-30);

    // 2. Magnetic-gradient spoofing torque from a passing 1,800 kg steel SUV at `vehicle_dist_m`:
    let spoof_for = |s_factor: f64, b_rem: f64, m_rem: f64| -> f64 {
        let bi = (EARTH_B_T / s_factor).hypot(b_rem);
        let db_v = b_veh / s_factor;
        let gi = grad_veh / s_factor;
        let ci = curv_veh / s_factor;
        // (a) Paramagnetic quadrupole torque on 2 bobs at ±R_arm:
        //     τ_quad = (χ V / μ_0) * R_arm² * (g_i² + B_i * c_i)
        let tau_quad = (TUNGSTEN_CHI_SI * v_bob / MU0) * r_arm * r_arm * (gi * gi + bi * ci);
        // (b) 1% susceptibility mismatch between bobs in field gradient:
        let tau_chi_mis = (0.01 * TUNGSTEN_CHI_SI * v_bob / MU0) * r_arm * bi * gi;
        // (c) Trace-Fe remanent magnetic dipole moment (μ_rem = M_rem * V_bob) torque in ΔB_veh:
        let tau_rem = (m_rem * v_bob) * db_v * 2f64.sqrt();
        let tau_tot = (tau_quad.powi(2) + tau_chi_mis.powi(2) + tau_rem.powi(2)).sqrt();
        (tau_tot / quadrupole_kg_m2) / EOTVOS
    };

    let vehicle_mag_spoof_e = spoof_for(sb, shield.chamber_remanent_b_t, shield.bob_remanent_m_a_m);
    let unshielded_spoof_e = spoof_for(
        1.0,
        MagneticShieldSpec::UNSHIELDED_UNDEGAUSSED.chamber_remanent_b_t,
        MagneticShieldSpec::UNSHIELDED_UNDEGAUSSED.bob_remanent_m_a_m,
    );

    MagneticsReport {
        shielding_factor: sb,
        shielding_db: shield.shielding_db(),
        internal_b_t: b_int,
        q_eddy,
        vehicle_mag_spoof_e,
        unshielded_spoof_e,
        em_clean: vehicle_mag_spoof_e < 0.01 && q_eddy >= 1.0e7,
    }
}
