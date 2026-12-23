//! Diamond D5: First-principles optical homodyne / Fabry-Pérot interferometric readout physics.
//!
//! Derives displacement noise ASD and radiation-pressure back-action from laser wavelength,
//! optical power, cavity finesse, photodiode quantum efficiency, arm-length mismatch, laser
//! frequency noise, and relative intensity noise (RIN), while supplying absorbed mirror power
//! to the D5 thermal enclosure network.
//!
//! Citations:
//! - Caves, Phys. Rev. D 23, 1693 (1981) (shot noise vs radiation pressure, SQL).
//! - Saulson, *Fundamentals of Interferometric Gravitational Wave Detectors* (1994).
//! - Speake & Aston, Class. Quantum Grav. 22, S269 (2005) (compact homodyne interferometry).
//! - Armano et al. (LISA Pathfinder), PRL 116, 231101 (2016) (RIN & frequency-noise coupling).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::gravity::EOTVOS;
use crate::noise::boxcar_rms;

/// Reduced Planck constant `ħ`, J·s (CODATA 2018).
pub const HBAR: f64 = 1.054_571_817e-34;
/// Exact SI speed of light in vacuum `c`, m/s.
pub const C_LIGHT: f64 = 299_792_458.0;

/// Optical interferometer topology on each bar end-mirror.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum OpticsTopology {
    /// Compact balanced homodyne / Michelson single-bounce interferometer (`gain = 1`).
    HomodyneSingleBounce,
    /// Impedance-matched resonant Fabry-Pérot cavity with optical gain `2 F / π`.
    FabryPerot { finesse: f64 },
}

impl OpticsTopology {
    /// Optical phase & circulating-power buildup factor `g` (`1.0` single-bounce; `2 F / π` FP).
    #[must_use]
    pub fn optical_gain(&self) -> f64 {
        match *self {
            Self::HomodyneSingleBounce => 1.0,
            Self::FabryPerot { finesse } => (2.0 * finesse / PI).max(1.0),
        }
    }
}

/// First-principles optical interferometric readout specification.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct OpticalReadoutSpec {
    /// Laser vacuum wavelength `λ`, m (e.g. `1550e-9` m telecom C-band).
    pub wavelength_m: f64,
    /// Incident laser power per sensing mirror arm `P`, W (e.g. `0.5e-3` W = 0.5 mW).
    pub laser_power_w: f64,
    /// Interferometer topology (single-bounce homodyne vs Fabry-Pérot).
    pub topology: OpticsTopology,
    /// Photodiode quantum efficiency `η ∈ (0, 1]` (InGaAs @ 1550 nm ≈ 0.85).
    pub photodiode_qe: f64,
    /// Differential interferometer arm-length mismatch `ΔL`, m (Invar-matched ≈ 0.2 mm).
    pub arm_mismatch_m: f64,
    /// Laser frequency noise ASD at 1 Hz, `Hz / √Hz` (stabilized narrow-linewidth fiber/NPRO).
    pub laser_freq_noise_1hz: f64,
    /// Laser relative intensity noise (RIN) ASD at 1 Hz, `1 / √Hz`.
    pub rin_1hz: f64,
    /// Low-frequency `1/f` flicker corner for laser frequency, RIN, and electronics, Hz.
    pub flicker_corner_hz: f64,
    /// Balanced homodyne photodiode common-mode intensity rejection ratio (e.g. `100` = 40 dB).
    pub balanced_cmrr: f64,
    /// Optical coating absorption fraction on bar mirror (e.g. `1e-4` = 100 ppm HR dielectric).
    pub mirror_absorption: f64,
    /// Photodiode TIA / bench white electronic floor, `m / √Hz`.
    pub electronic_floor_m_rthz: f64,
}

impl OpticalReadoutSpec {
    /// Compact field-portable 1550 nm balanced homodyne interferometer (`0.5 mW`, HR dielectric mirror).
    pub const COMPACT_HOMODYNE_1550NM: Self = Self {
        wavelength_m: 1550.0e-9,
        laser_power_w: 0.5e-3,
        topology: OpticsTopology::HomodyneSingleBounce,
        photodiode_qe: 0.85,
        arm_mismatch_m: 0.2e-3,
        laser_freq_noise_1hz: 30.0,
        rin_1hz: 1.0e-7,
        flicker_corner_hz: 0.1,
        balanced_cmrr: 100.0,
        mirror_absorption: 1.0e-4,
        electronic_floor_m_rthz: 2.0e-15,
    };

    /// High-finesse Fabry-Pérot reference (`F = 50`, `1 mW`) for back-action / SQL trade studies.
    pub const FABRY_PEROT_F50: Self = Self {
        wavelength_m: 1550.0e-9,
        laser_power_w: 1.0e-3,
        topology: OpticsTopology::FabryPerot { finesse: 50.0 },
        photodiode_qe: 0.90,
        arm_mismatch_m: 0.1e-3,
        laser_freq_noise_1hz: 10.0,
        rin_1hz: 5.0e-8,
        flicker_corner_hz: 0.1,
        balanced_cmrr: 100.0,
        mirror_absorption: 5.0e-5,
        electronic_floor_m_rthz: 5.0e-16,
    };

    /// Optical wavenumber `k = 2π / λ`, 1/m.
    #[must_use]
    pub fn wavenumber(&self) -> f64 {
        2.0 * PI / self.wavelength_m
    }

    /// Optical carrier frequency `ν_0 = c / λ`, Hz.
    #[must_use]
    pub fn carrier_freq_hz(&self) -> f64 {
        C_LIGHT / self.wavelength_m
    }

    /// Single-sided quantum shot-noise displacement ASD `sqrt(S_x^shot)`, `m / √Hz`:
    /// `S_x^shot = ħ c / (8 η k g² P)`.
    #[must_use]
    pub fn shot_noise_asd_m_rthz(&self) -> f64 {
        let k = self.wavenumber();
        let g = self.topology.optical_gain();
        (HBAR * C_LIGHT / (8.0 * self.photodiode_qe * k * g * g * self.laser_power_w)).sqrt()
    }

    /// Single-sided quantum radiation-pressure force ASD `sqrt(S_F^RP,q)`, `N / √Hz`:
    /// `S_F^RP,q = 8 ħ k g² P / c`.
    /// Satisfies exact single-sided Heisenberg limit: `sqrt(S_x^shot * S_F^RP,q) = ħ / sqrt(η) >= ħ`.
    #[must_use]
    pub fn quantum_rp_force_asd_n_rthz(&self) -> f64 {
        let k = self.wavenumber();
        let g = self.topology.optical_gain();
        (8.0 * HBAR * k * g * g * self.laser_power_w / C_LIGHT).sqrt()
    }

    fn flicker_scale(&self, freq_hz: f64) -> f64 {
        let f = freq_hz.max(1e-4);
        1.0_f64.hypot(self.flicker_corner_hz / f)
    }

    /// Laser frequency noise mapped into displacement via arm mismatch `ΔL`, `m / √Hz`.
    #[must_use]
    pub fn freq_noise_asd_m_rthz(&self, freq_hz: f64) -> f64 {
        let s_nu = self.laser_freq_noise_1hz * self.flicker_scale(freq_hz);
        self.arm_mismatch_m * (s_nu / self.carrier_freq_hz())
    }

    /// Laser RIN leakage into balanced homodyne phase readout, `m / √Hz`.
    #[must_use]
    pub fn rin_readout_asd_m_rthz(&self, freq_hz: f64) -> f64 {
        let rin = self.rin_1hz * self.flicker_scale(freq_hz);
        let k = self.wavenumber();
        let g = self.topology.optical_gain();
        rin / (2.0 * k * g * self.balanced_cmrr)
    }

    /// Classical radiation-pressure force noise driven by laser RIN, `N / √Hz`:
    /// `sqrt(S_F^RP,RIN) = (2 g P / c) * RIN(f)`.
    #[must_use]
    pub fn rin_rp_force_asd_n_rthz(&self, freq_hz: f64) -> f64 {
        let g = self.topology.optical_gain();
        (2.0 * g * self.laser_power_w / C_LIGHT) * self.rin_1hz * self.flicker_scale(freq_hz)
    }

    /// Total displacement readout ASD `sqrt(S_x(f))`, `m / √Hz`.
    #[must_use]
    pub fn displacement_asd_at(&self, freq_hz: f64) -> f64 {
        let shot = self.shot_noise_asd_m_rthz();
        let freq = self.freq_noise_asd_m_rthz(freq_hz);
        let rin = self.rin_readout_asd_m_rthz(freq_hz);
        let elec = self.electronic_floor_m_rthz * self.flicker_scale(freq_hz);
        (shot * shot + freq * freq + rin * rin + elec * elec).sqrt()
    }

    /// Total radiation-pressure back-action force ASD (quantum + RIN), `N / √Hz`.
    #[must_use]
    pub fn rp_force_asd_at(&self, freq_hz: f64) -> f64 {
        let q = self.quantum_rp_force_asd_n_rthz();
        let r = self.rin_rp_force_asd_n_rthz(freq_hz);
        q.hypot(r)
    }

    /// Continuous optical power absorbed by ONE bar sensing mirror, W:
    /// `P_abs = α_coat * g * P`.
    #[must_use]
    pub fn absorbed_power_w(&self) -> f64 {
        self.mirror_absorption * self.topology.optical_gain() * self.laser_power_w
    }

    /// Equivalent acceleration ASD on an oscillator of resonance `f0_hz` at frequency `freq_hz`,
    /// `(m/s²) / √Hz`.
    #[must_use]
    pub fn equiv_accel_asd(&self, f0_hz: f64, freq_hz: f64) -> f64 {
        let omega0 = 2.0 * PI * f0_hz;
        let omega = 2.0 * PI * freq_hz;
        let transfer = (omega0 * omega0 - omega * omega)
            .abs()
            .max(omega0 * omega0 * 1e-3);
        self.displacement_asd_at(freq_hz) * transfer
    }
}

/// First-principles optical readout & back-action budget for a crossed-bar torsion head.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct OpticsReport {
    /// Incident laser power per mirror arm, W.
    pub laser_power_w: f64,
    /// Shot-noise displacement floor, `m / √Hz`.
    pub shot_noise_m_rthz: f64,
    /// Total displacement ASD evaluated at `f0_hz`, `m / √Hz`.
    pub total_disp_asd_at_f0_m_rthz: f64,
    /// Quantum radiation-pressure force ASD, `N / √Hz`.
    pub quantum_rp_force_n_rthz: f64,
    /// Heisenberg uncertainty product `sqrt(S_x^shot * S_F^RP,q) / ħ` (`= 1 / sqrt(η) >= 1`).
    pub sql_product_over_hbar: f64,
    /// Dwell-integrated readout displacement equivalent gradient noise, E.
    pub readout_noise_e: f64,
    /// Dwell-integrated radiation-pressure (quantum + RIN) back-action gradient noise, E.
    pub rp_back_action_e: f64,
    /// Optical power absorbed by one suspended bar mirror, W (feeds D5 thermal network).
    pub absorbed_power_w: f64,
    /// Optimal laser power `P*` (W) balancing shot noise against RP back-action.
    pub optimal_power_w: f64,
}

/// Evaluate complete first-principles optical readout, quantum + RIN radiation-pressure
/// back-action, and absorbed mirror power for a crossed-bar torsion gradiometer.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn analyze_crossed_bar_optics(
    spec: &OpticalReadoutSpec,
    bar_length_m: f64,
    izz_kg_m2: f64,
    quadrupole_kg_m2: f64,
    f0_hz: f64,
    dwell_s: f64,
) -> OpticsReport {
    let quad_ratio = quadrupole_kg_m2 / izz_kg_m2;
    let r_arm = 0.5 * bar_length_m;

    let readout_noise_e = boxcar_rms(
        |f| {
            let a_eq = spec.equiv_accel_asd(f0_hz, f);
            (a_eq / (quad_ratio * bar_length_m)) / EOTVOS
        },
        dwell_s,
        None,
    );

    // Scissors differential radiation-pressure torque ASD:
    // Each bar experiences independent beam RP torque `R_arm * F_rp`; differential `(τ1 - τ2)/2`
    // has ASD `R_arm * F_rp / sqrt(2)`.
    let rp_back_action_e = boxcar_rms(
        |f| {
            let tau_asd = r_arm * spec.rp_force_asd_at(f);
            (tau_asd / (2f64.sqrt() * quadrupole_kg_m2)) / EOTVOS
        },
        dwell_s,
        None,
    );

    let shot = spec.shot_noise_asd_m_rthz();
    let q_rp = spec.quantum_rp_force_asd_n_rthz();

    // Closed-form quantum SQL power `P_SQL` where shot-noise gradient equals quantum RP gradient
    // at `f0` (capped/searched over practical mW..W range with RIN included):
    let mut best_p = spec.laser_power_w;
    let mut best_tot = f64::INFINITY;
    for i in 0..=40 {
        let p = 1.0e-5 * (1.0e5_f64).powf(i as f64 / 40.0); // 10 µW .. 1 W log grid
        let mut trial = *spec;
        trial.laser_power_w = p;
        let f_ref = (1.0 / (2.0 * dwell_s)).max(1e-3);
        let r_e = (trial.equiv_accel_asd(f0_hz, f_ref) / (quad_ratio * bar_length_m)) / EOTVOS;
        let b_e = (r_arm * trial.rp_force_asd_at(f_ref) / (2f64.sqrt() * quadrupole_kg_m2)) / EOTVOS;
        let tot = r_e.hypot(b_e);
        if tot < best_tot {
            best_tot = tot;
            best_p = p;
        }
    }

    OpticsReport {
        laser_power_w: spec.laser_power_w,
        shot_noise_m_rthz: shot,
        total_disp_asd_at_f0_m_rthz: spec.displacement_asd_at(f0_hz),
        quantum_rp_force_n_rthz: q_rp,
        sql_product_over_hbar: (shot * q_rp) / HBAR,
        readout_noise_e,
        rp_back_action_e,
        absorbed_power_w: spec.absorbed_power_w(),
        optimal_power_w: best_p,
    }
}
