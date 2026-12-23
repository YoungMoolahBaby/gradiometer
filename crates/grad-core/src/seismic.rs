//! Diamond D4: Exact USGS Peterson (1993) New Low Noise Model (NLNM) and New High Noise Model
//! (NHNM) ground acceleration power spectral density.
//!
//! Citation:
//! - J. Peterson, "Observations and Modeling of Seismic Background Noise",
//!   U.S. Geological Survey Open-File Report 93-322 (1993), Tables 1 & 2.
//!
//! Model formula: `PSD_dB(T) = A + B * log10(T)` in `dB rel 1 (m/s²)² / Hz`, piecewise over period
//! `T = 1 / f` (s). Captures both the primary (~0.07 Hz) and secondary (~0.15–0.20 Hz) ocean
//! microseism peaks that sit directly near sub-Hz gravity gradiometer passbands.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::gravity::G0;

/// Piecewise `(T_min_s, A_dB, B_dB)` table for Peterson (1993) NLNM (`10^((A + B log10 T)/10)`).
const NLNM_TABLE: &[(f64, f64, f64)] = &[
    (0.10, -162.36, 5.64),
    (0.17, -166.70, 0.00),
    (0.40, -170.00, -8.30),
    (0.80, -166.40, 28.90),
    (1.24, -168.60, 52.48),
    (2.40, -159.98, 29.81),
    (4.30, -141.10, 0.00),
    (5.00, -71.36, -99.77),
    (6.00, -97.26, -66.49),
    (10.00, -132.18, -31.57),
    (12.00, -205.27, 36.16),
    (15.60, -37.65, -104.33),
    (21.90, -114.37, -47.10),
    (31.60, -160.58, -16.28),
    (45.00, -187.50, 0.00),
    (70.00, -216.47, 15.70),
    (101.00, -185.00, 0.00),
    (154.00, -168.34, -7.61),
    (328.00, -217.43, 11.90),
    (600.00, -258.28, 26.60),
    (10_000.0, -346.88, 48.75),
];

/// Piecewise `(T_min_s, A_dB, B_dB)` table for Peterson (1993) NHNM.
const NHNM_TABLE: &[(f64, f64, f64)] = &[
    (0.10, -108.73, -17.23),
    (0.22, -150.34, -80.50),
    (0.32, -122.31, -23.87),
    (0.80, -116.85, 32.51),
    (3.80, -108.48, 18.08),
    (4.60, -74.66, -32.95),
    (6.30, 0.66, -127.18),
    (7.90, -93.37, -22.42),
    (15.40, 73.54, -162.98),
    (20.00, -151.52, 10.01),
    (354.80, -206.66, 31.63),
];

fn eval_peterson_db(table: &[(f64, f64, f64)], freq_hz: f64) -> f64 {
    let t = (1.0 / freq_hz.max(1e-4)).clamp(0.10, 10_000.0);
    let mut row = table[0];
    for &entry in table {
        if t >= entry.0 * (1.0 - 1e-12) {
            row = entry;
        } else {
            break;
        }
    }
    row.1 + row.2 * t.log10()
}

/// USGS Peterson (1993) NLNM acceleration PSD in `dB rel 1 (m/s²)² / Hz`.
#[must_use]
pub fn nlnm_db(freq_hz: f64) -> f64 {
    eval_peterson_db(NLNM_TABLE, freq_hz)
}

/// USGS Peterson (1993) NHNM acceleration PSD in `dB rel 1 (m/s²)² / Hz`.
#[must_use]
pub fn nhnm_db(freq_hz: f64) -> f64 {
    eval_peterson_db(NHNM_TABLE, freq_hz)
}

/// USGS Peterson (1993) NLNM acceleration ASD in `(m/s²) / sqrt(Hz)`.
#[must_use]
pub fn nlnm_asd(freq_hz: f64) -> f64 {
    10.0_f64.powf(nlnm_db(freq_hz) / 20.0)
}

/// USGS Peterson (1993) NHNM acceleration ASD in `(m/s²) / sqrt(Hz)`.
#[must_use]
pub fn nhnm_asd(freq_hz: f64) -> f64 {
    10.0_f64.powf(nhnm_db(freq_hz) / 20.0)
}

/// Frequency-dependent seismic spectrum model attached to a deployment `Environment`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeismicProfile {
    /// USGS Peterson NHNM (conservative quiet field ground, peaks at 0.15–0.20 Hz microseism).
    PetersonNhnm,
    /// Quiet isolated concrete pier: NHNM below 1 Hz + 3× NHNM cultural traffic above 1 Hz.
    IsolatedPier,
    /// Urban / building interior floor: 20× NHNM + structural floor cultural hump (1–10 Hz).
    UrbanBuilding,
    /// Mobile rover / vehicle chassis: broadband vibration + 1.5 Hz suspension bounce resonance.
    MobileChassis,
}

impl SeismicProfile {
    /// Linear ground/platform acceleration ASD at `freq_hz`, in `(m/s²) / sqrt(Hz)`.
    #[must_use]
    pub fn linear_asd(&self, freq_hz: f64, scale_floor: f64) -> f64 {
        let f = freq_hz.max(1e-4);
        match self {
            Self::PetersonNhnm => nhnm_asd(f),
            Self::IsolatedPier => {
                let cultural = if f > 0.5 { scale_floor } else { 0.0 };
                nhnm_asd(f).hypot(cultural)
            }
            Self::UrbanBuilding => {
                // Real building floor: amplified NHNM microseism + HVAC/footstep cultural band
                let cultural = scale_floor * (f / 1.0).clamp(0.15, 2.0);
                (20.0 * nhnm_asd(f)).hypot(cultural)
            }
            Self::MobileChassis => {
                // Vehicle suspension peak at 1.5 Hz (Q ≈ 2) on top of broadband road vibration
                let r = f / 1.5;
                let susp = 1.0 / ((1.0 - r * r).powi(2) + (0.5 * r).powi(2)).sqrt();
                scale_floor * susp.clamp(0.3, 2.5)
            }
        }
    }

    /// Angular acceleration ASD at `freq_hz`, in `(rad/s²) / sqrt(Hz)`.
    #[must_use]
    pub fn angular_asd(&self, freq_hz: f64, base_ang_asd: f64) -> f64 {
        let f = freq_hz.max(1e-4);
        match self {
            // Surface Rayleigh wave ground tilt scales proportionally with NHNM microseism shape
            Self::PetersonNhnm | Self::IsolatedPier => {
                let shape = (nhnm_asd(f) / nhnm_asd(0.2)).clamp(0.1, 3.0);
                base_ang_asd * shape
            }
            Self::UrbanBuilding => {
                let shape = (nhnm_asd(f) / nhnm_asd(0.2)).clamp(0.2, 3.0);
                base_ang_asd * shape
            }
            Self::MobileChassis => base_ang_asd,
        }
    }

    /// Diamond D9: Low-frequency tilt-to-horizontal apparent acceleration ASD `a_tilt(f) = g_0 * θ(f)`,
    /// `(m/s²) / √Hz`, combining Rayleigh surface-wave dispersion (`θ_R = a_z / (2π f v_R)`) and
    /// Sorrells (1971) barometric / structural floor tilt (`θ_0 / √(f / 0.01 Hz)`).
    #[must_use]
    pub fn tilt_to_horiz_asd(&self, freq_hz: f64, scale_floor: f64) -> f64 {
        let f = freq_hz.max(1e-4);
        let a_lin = self.linear_asd(f, scale_floor);
        let (v_rayleigh, theta_at_10mhz) = match self {
            Self::PetersonNhnm => (200.0, 1.0e-8),  // rural soil v_R=200 m/s + Sorrells barometric tilt
            Self::IsolatedPier => (1200.0, 3.0e-9), // bedrock concrete pier
            Self::UrbanBuilding => (100.0, 3.0e-7), // concrete slab flexural waves + wind/HVAC sway
            Self::MobileChassis => (80.0, 2.0e-5),  // residual stabilized gimbal tilt jitter
        };
        let theta_rayleigh = a_lin / (2.0 * PI * f * v_rayleigh);
        let theta_local = theta_at_10mhz * (0.01 / f).sqrt().min(10.0);
        G0 * theta_rayleigh.hypot(theta_local)
    }
}
