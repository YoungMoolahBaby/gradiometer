//! Deterministic Monte Carlo tolerance engine and machining grade specifications (Gate 1).
//!
//! Uses a self-contained SplitMix64 + Box-Muller PRNG so tolerance runs are bit-exact reproducible
//! across runs and machines.

use serde::{Deserialize, Serialize};

/// Deterministic, zero-dependency PRNG (SplitMix64) for reproducible Monte Carlo tolerance studies.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
    spare_normal: Option<f64>,
}

impl Rng {
    #[must_use]
    pub fn seeded(seed: u64) -> Self {
        Self {
            state: seed,
            spare_normal: None,
        }
    }

    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `(0, 1)`.
    #[must_use]
    pub fn uniform_open(&mut self) -> f64 {
        // 53 bits of precision, shifted away from 0.0
        let bits = self.next_u64() >> 11;
        (bits as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    #[must_use]
    pub fn normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.uniform_open();
        let u2 = self.uniform_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }
}

/// Manufacturing / trimming precision class.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FabricationGrade {
    pub name: &'static str,
    /// 1-sigma dimensional tolerance on machined/etched flexure thickness & mass dimensions, mm.
    pub dim_sigma_mm: f64,
    /// 1-sigma angular misalignment between axes / sensitive directions, rad.
    pub angle_sigma_rad: f64,
    /// 1-sigma relative scale-factor / Young's modulus spatial non-uniformity across two parts.
    pub modulus_mismatch_sigma: f64,
    /// Active closed-loop / electrostatic / trim-tab rejection factor applied after fabrication
    /// (e.g., `1e-3` means active trim reduces raw mismatch by 1000x, `1.0` = untrimmed).
    pub trim_factor: f64,
    /// Source / process note.
    pub notes: &'static str,
}

impl FabricationGrade {
    /// Standard CNC machining, untrimmed.
    pub const CNC_RAW: Self = Self {
        name: "Precision CNC (untrimmed)",
        dim_sigma_mm: 0.010,           // ±10 µm
        angle_sigma_rad: 5.0e-4,       // ~0.03 deg
        modulus_mismatch_sigma: 1.0e-3,
        trim_factor: 1.0,
        notes: "5-axis precision CNC, no post-assembly balance trim",
    };

    /// Wire-EDM monolithic steel/Ti flexure + manual balance screws (1 in 1,000 to 10,000).
    pub const WIRE_EDM_TRIMMED: Self = Self {
        name: "Wire-EDM + Mechanical Trim",
        dim_sigma_mm: 0.002,           // ±2 µm
        angle_sigma_rad: 1.0e-4,       // ~20 arcsec
        modulus_mismatch_sigma: 3.0e-4,
        trim_factor: 1.0e-2,           // 100x mechanical trim
        notes: "Submerged wire-EDM + trim masses/screws",
    };

    /// Monolithic fused silica / DRIE silicon + active electrostatic/laser trim (high-tier).
    pub const MONOLITHIC_ACTIVE_TRIM: Self = Self {
        name: "Monolithic Laser/DRIE + Electrostatic Trim",
        dim_sigma_mm: 0.0005,          // ±0.5 µm (ultrasonic/laser-machined silica or DRIE Si)
        angle_sigma_rad: 2.0e-5,       // ~4 arcsec monolithic co-machining
        modulus_mismatch_sigma: 5.0e-5, // single boule / single wafer
        trim_factor: 1.0e-3,           // 1000x electrostatic/shaker-calibrated trim
        notes: "Single-boule fused silica / single-wafer Si + closed-loop electrostatic balance",
    };
}

/// Summary statistics from a Monte Carlo tolerance ensemble.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ToleranceStats {
    pub samples: usize,
    /// Median (50th percentile) absolute fractional mismatch (inverse of CMRR).
    pub median_mismatch: f64,
    /// 95th percentile absolute fractional mismatch (design-grade worst case).
    pub p95_mismatch: f64,
    /// Equivalent linear CMRR at 95th percentile (`1 / p95_mismatch`).
    pub cmrr_p95: f64,
}

impl ToleranceStats {
    #[must_use]
    pub fn from_abs_samples(mut values: Vec<f64>) -> Self {
        assert!(!values.is_empty(), "need at least one tolerance sample");
        values.sort_by(|a, b| a.total_cmp(b));
        let n = values.len();
        let median = values[n / 2];
        let p95 = values[((n as f64 * 0.95) as usize).min(n - 1)];
        let cmrr_p95 = if p95 > 0.0 { 1.0 / p95 } else { f64::INFINITY };
        Self {
            samples: n,
            median_mismatch: median,
            p95_mismatch: p95,
            cmrr_p95,
        }
    }
}
