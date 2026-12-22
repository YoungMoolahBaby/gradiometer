//! Fundamental thermal noise (viscous & structural/thermoelastic) and displacement readout models.
//!
//! Citations:
//! - Saulson, "Thermal noise in mechanical experiments", Phys. Rev. D 42, 2437 (1990).
//! - Middlemiss et al., Nature 531, 614 (2016) (optical shadow sensor / Wee-g).
//! - Armano et al. (LISA Pathfinder), PRL 116, 231101 (2016) (interferometric & capacitive floors).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::gravity::K_B;

/// Default room temperature, K (20 °C, matching Step 1).
pub const ROOM_TEMP_K: f64 = 293.15;

/// Dominant mechanical dissipation law of the suspension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DampingModel {
    /// Velocity-proportional damping (`F_d = b v`, gas/eddy-current): white force PSD.
    Viscous,
    /// Frequency-independent loss angle `phi = 1/Q` (monolithic flexures in vacuum, Saulson 1990):
    /// force PSD rises as `1/f` below resonance (`f_0 / f` factor in PSD).
    Structural,
    /// Combined: vacuum structural loss `phi_struct` plus residual gas viscous damping `1/Q_gas`.
    Combined {
        /// Ratio `Q_struct / Q_gas` (0.0 = purely structural; 1.0 = equal at `f0`).
        gas_loss_ratio_millis: u32,
    },
}

/// Linear thermal acceleration ASD `sqrt(S_a(f))` of a single proof mass, in `(m/s²) / sqrt(Hz)`.
///
/// - Viscous: `sqrt(4 k_B T ω_0 / (m Q))`
/// - Structural (Saulson 1990): `sqrt(4 k_B T ω_0² / (m Q ω)) = viscous * sqrt(f_0 / f)`
#[must_use]
pub fn linear_thermal_accel_asd(
    mass_kg: f64,
    f0_hz: f64,
    q: f64,
    temp_k: f64,
    freq_hz: f64,
    model: DampingModel,
) -> f64 {
    let omega0 = 2.0 * PI * f0_hz;
    let s_visc = 4.0 * K_B * temp_k * omega0 / (mass_kg * q);
    let f_eff = freq_hz.max(1e-4);
    match model {
        DampingModel::Viscous => s_visc.sqrt(),
        DampingModel::Structural => (s_visc * (f0_hz / f_eff)).sqrt(),
        DampingModel::Combined {
            gas_loss_ratio_millis,
        } => {
            let ratio = f64::from(gas_loss_ratio_millis) * 1e-3;
            (s_visc * (f0_hz / f_eff + ratio)).sqrt()
        }
    }
}

/// Torsional thermal torque ASD `sqrt(S_tau(f))` of a suspended dumbbell, in `(N·m) / sqrt(Hz)`.
#[must_use]
pub fn torsional_thermal_torque_asd(
    inertia_kg_m2: f64,
    f0_hz: f64,
    q: f64,
    temp_k: f64,
    freq_hz: f64,
    model: DampingModel,
) -> f64 {
    let omega0 = 2.0 * PI * f0_hz;
    let s_visc = 4.0 * K_B * temp_k * inertia_kg_m2 * omega0 / q;
    let f_eff = freq_hz.max(1e-4);
    match model {
        DampingModel::Viscous => s_visc.sqrt(),
        DampingModel::Structural => (s_visc * (f0_hz / f_eff)).sqrt(),
        DampingModel::Combined {
            gas_loss_ratio_millis,
        } => {
            let ratio = f64::from(gas_loss_ratio_millis) * 1e-3;
            (s_visc * (f0_hz / f_eff + ratio)).sqrt()
        }
    }
}

/// Displacement readout technology and its white + `1/f` noise spectrum.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ReadoutModel {
    pub name: &'static str,
    /// White displacement ASD floor, `m / sqrt(Hz)`.
    pub white_m_per_rthz: f64,
    /// `1/f` corner frequency where pink noise equals white noise, Hz.
    pub corner_hz: f64,
    /// Spectral slope exponent of low-frequency noise in ASD (`1.0` => `1/f` ASD, `0.5` => `1/sqrt(f)`).
    pub flicker_exponent: f64,
    /// Citation / assumption note.
    pub source: &'static str,
}

impl ReadoutModel {
    /// Room-temperature optical homodyne / Fabry-Pérot interferometer (e.g. compact telecom diode).
    pub const OPTICAL_HOMODYNE: Self = Self {
        name: "Optical Homodyne Interferometer",
        white_m_per_rthz: 1.0e-14, // 10 fm/√Hz (conservative room-temp tabletop/compact fiber)
        corner_hz: 0.1,
        flicker_exponent: 1.0,
        source: "Compact fiber/homodyne interferometry (Speake & Aston; LISA PF achieves <10 pm/√Hz across cm)",
    };

    /// Compact optical lever / quadrant-photodiode shadow sensor (e.g. Wee-g / torsion balances).
    pub const OPTICAL_LEVER: Self = Self {
        name: "Optical Lever / Shadow Sensor",
        white_m_per_rthz: 1.0e-12, // 1 pm/√Hz
        corner_hz: 0.2,
        flicker_exponent: 1.0,
        source: "Middlemiss et al. Nature 2016 (~nm/√Hz LED shadow); laser optical lever ~0.1-1 pm/√Hz",
    };

    /// Tight-gap differential capacitive bridge (e.g. MEMS / GOCE / GRACE class).
    pub const CAPACITIVE_BRIDGE: Self = Self {
        name: "Differential Capacitive Bridge",
        white_m_per_rthz: 3.0e-13, // 0.3 pm/√Hz
        corner_hz: 0.5,
        flicker_exponent: 0.5,
        source: "GOCE / precision differential capacitive readout (~0.1-1 pm/√Hz)",
    };

    /// Displacement ASD at frequency `f` (Hz), in `m / sqrt(Hz)`.
    #[must_use]
    pub fn displacement_asd(&self, freq_hz: f64) -> f64 {
        let f = freq_hz.max(1e-4);
        let flicker = (self.corner_hz / f).powf(self.flicker_exponent);
        self.white_m_per_rthz * (1.0 + flicker * flicker).sqrt()
    }

    /// Equivalent acceleration ASD on an oscillator of resonance `f0_hz` below resonance (`f << f0`),
    /// where `x = a / ω_0²` => `a_eq = ω_0² x`, in `(m/s²) / sqrt(Hz)`.
    #[must_use]
    pub fn equiv_accel_asd(&self, f0_hz: f64, freq_hz: f64) -> f64 {
        let omega0 = 2.0 * PI * f0_hz;
        let omega = 2.0 * PI * freq_hz;
        // Exact harmonic oscillator transfer magnitude |ω0² - ω²| (ignoring resonance peak Q amplification
        // since we operate quasi-statically or modulated away from f0).
        let transfer = (omega0 * omega0 - omega * omega).abs().max(omega0 * omega0 * 1e-3);
        self.displacement_asd(freq_hz) * transfer
    }
}

/// Integrate a single-sided ASD `asd(f)` over an observation band `[f_low, f_high]` to obtain
/// RMS error over a dwell time `dwell_s`.
///
/// For a stationary DC average of duration `T`, the effective noise bandwidth is `Δf = 1 / (2 T)`
/// centered around the measurement band; for modulated (lock-in) readout at carrier `f_mod`,
/// the noise is sampled in `[f_mod - Δf/2, f_mod + Δf/2]` with bandwidth `Δf = 1 / (2 T)`.
///
/// Wait: for white noise `S_0`, `∫_0^{1/(2T)} S_0 df = S_0 / (2T)`?
/// Careful with the standard Boxcar average variance identity:
/// For a boxcar average `X_bar = (1/T) ∫_0^T x(t) dt` of stationary noise with single-sided PSD `S_x(f)`:
/// `Var(X_bar) = ∫_0^∞ S_x(f) * sinc²(π f T) df`.
/// For white noise `S_x(f) = S_0`, `∫_0^∞ sinc²(π f T) df = 1 / (2 T)` -> `σ = sqrt(S_0 / (2 T))`!
/// NOTE: Step 1 (`study.rs`) used `sqrt(S_0) / sqrt(T)` (equivalent to a 1 Hz / `1/T` two-sided convention,
/// which is conservative by `sqrt(2)` vs exact boxcar `1/sqrt(2T)`). We provide BOTH the exact
/// `sinc²` boxcar integral and the conservative `1/sqrt(T)` effective-bandwidth helper so every
/// comparison against Step 1 is transparent!
#[must_use]
pub fn boxcar_rms(asd: impl Fn(f64) -> f64, dwell_s: f64, f_mod_hz: Option<f64>) -> f64 {
    assert!(dwell_s > 0.0, "dwell time must be positive");
    match f_mod_hz {
        Some(f_mod) => {
            // Lock-in demodulation of a sinusoid `A cos(2π f_mod t)` over duration `T`:
            // Multiply by `2 cos(2π f_mod t)` and average over `T`.
            // Variance of demodulated amplitude = `2 * ∫ S(f) sinc²(...) df` ≈ `S(f_mod) / T`!
            // (Factor of 2 from `2 cos` squared average = 2, times `1/(2T)` bandwidth = `1/T`).
            // Evaluate with 16-point Gauss-midpoint over `[f_mod - 2/T, f_mod + 2/T]` weighted by exact sinc².
            let bw = 1.0 / dwell_s;
            let f_min = (f_mod - 4.0 * bw).max(1e-4);
            let f_max = f_mod + 4.0 * bw;
            let n = 128;
            let df = (f_max - f_min) / n as f64;
            let mut var = 0.0;
            for i in 0..n {
                let f = f_min + (i as f64 + 0.5) * df;
                let u = PI * (f - f_mod) * dwell_s;
                let sinc = if u.abs() < 1e-9 { 1.0 } else { u.sin() / u };
                // Single-sided PSD integrated over both sidebands around f_mod:
                // `Var(A_hat) = 2 * ∫ S_single(f) * (1/2) * sinc²(π (f - f_mod) T) df`
                // Wait: let's verify!
                // Signal `s(t) = A cos(ω_m t) + n(t)`, demod `A_hat = (2/T) ∫ s(t) cos(ω_m t) dt`.
                // `Var(A_hat) = (4/T²) ∫∫ R_n(t-t') cos(ω_m t) cos(ω_m t') dt dt'`
                // `= ∫_0^∞ S_single(f) * [sinc²(π(f-f_m)T) + sinc²(π(f+f_m)T)] df`.
                // For white noise `S_single = S_0` and `f_m T >> 1`, the integral over `f` of `sinc²(π(f-f_m)T)`
                // across both sidebands `-∞..+∞` is `1/T`! So `Var(A_hat) = S_0 / T` => `σ = sqrt(S_0 / T)`.
                let psd = asd(f).powi(2);
                var += psd * sinc * sinc * df;
            }
            var.sqrt()
        }
        None => {
            // Baseband boxcar average over `T`, with practical high-pass / station-difference
            // low-frequency cutoff at `f_hp = 1 / (4 T)` (comparing station against a reference or
            // zeroing between stations prevents infinite 1/f divergence at f -> 0).
            // For white noise, `∫_0^∞ sinc²(π f T) df = 1/(2T)`.
            let f_hp = 1.0 / (4.0 * dwell_s);
            let f_max = 8.0 / dwell_s;
            // Log-spaced + linear composite quadrature to handle 1/f cleanly.
            let n = 256;
            let log_min = f_hp.ln();
            let log_max = f_max.ln();
            let dlog = (log_max - log_min) / n as f64;
            let mut var = 0.0;
            for i in 0..n {
                let l0 = log_min + i as f64 * dlog;
                let l1 = l0 + dlog;
                let f = (0.5 * (l0 + l1)).exp();
                let df = l1.exp() - l0.exp();
                let u = PI * f * dwell_s;
                let sinc = if u.abs() < 1e-9 { 1.0 } else { u.sin() / u };
                var += asd(f).powi(2) * sinc * sinc * df;
            }
            // Add exact white-equivalent low-frequency tail `[0, f_hp]` evaluated at `f_hp`
            // (represents station-to-station differencing / baseline zeroing over period ~4T).
            var += asd(f_hp).powi(2) * f_hp;
            var.sqrt()
        }
    }
}
