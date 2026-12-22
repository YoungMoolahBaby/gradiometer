//! Security deployment environments: seismic vibration, rotational jitter, centrifugal coupling,
//! and thermal drift.
//!
//! References:
//! - Peterson (1993), USGS Open-File Report 93-322 (New Low/High Noise Models: NLNM / NHNM).
//! - Airborne/mobile gravity gradiometry centrifugal coupling: `Γ_centrifugal = Ω²` (1 E = 1e-9 s⁻²).

use serde::{Deserialize, Serialize};

use crate::gravity::EOTVOS;

/// Operating environment for a security gradiometer deployment.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Environment {
    pub id: &'static str,
    pub name: &'static str,
    /// Typical linear acceleration ASD in the measurement band, `(m/s²) / sqrt(Hz)`.
    pub linear_vib_asd: f64,
    /// Typical angular acceleration ASD of the platform, `(rad/s²) / sqrt(Hz)`.
    pub angular_accel_asd: f64,
    /// Mean platform rotation rate `Ω` (rad/s) during measurement (drives `Ω²` centrifugal fake gradient).
    pub rotation_rate_rad_s: f64,
    /// Residual gyro knowledge error `δΩ` (rad/s) after IMU/FOG subtraction (if mobile/gimbaled).
    /// Fake centrifugal gradient residual is `|2 Ω δΩ + δΩ²|` (in 1/s²).
    pub gyro_residual_rad_s: f64,
    /// RMS temperature fluctuation over a dwell window, K (inside thermal enclosure).
    pub delta_temp_k: f64,
    /// Asymmetric temperature gradient across the housing over a dwell window, K.
    pub grad_temp_k: f64,
    /// Ambient temperature, K.
    pub temp_k: f64,
    /// Default dwell time per measurement station, s.
    pub default_dwell_s: f64,
    /// Maximum portable envelope baseline allowed (guidance), m.
    pub max_baseline_m: f64,
    /// Source / assumption notes.
    pub notes: &'static str,
}

impl Environment {
    /// Quiet field tripod (border/rural site, remote operator, modest thermal jacket).
    pub const PORTABLE_QUIET: Self = Self {
        id: "portable_quiet",
        name: "Portable Tripod (Quiet Field)",
        linear_vib_asd: 1.0e-5,    // ~1 µg/√Hz (between USGS NLNM ~1e-8 and NHNM ~1e-5 at 0.1-1 Hz)
        angular_accel_asd: 1.0e-6, // ~1 µrad/s²/√Hz ground tilt microseisms
        rotation_rate_rad_s: 1.0e-7,
        gyro_residual_rad_s: 1.0e-7, // ~0.1 deg compass heading error against Earth's Ω_E = 7.29e-5 rad/s
        delta_temp_k: 0.01,          // 10 mK over 100 s inside passive insulated shell
        grad_temp_k: 0.002,          // 2 mK differential across housing
        temp_k: 293.15,
        default_dwell_s: 60.0,
        max_baseline_m: 0.5,
        notes: "USGS NHNM-class rural ground; passive multi-layer thermal enclosure",
    };

    /// Urban / building interior tripod (footsteps, HVAC, nearby traffic).
    pub const PORTABLE_URBAN: Self = Self {
        id: "portable_urban",
        name: "Portable Tripod (Urban / Building)",
        linear_vib_asd: 1.0e-3,    // ~100 µg/√Hz typical floor vibration
        angular_accel_asd: 5.0e-5, // floor rocking
        rotation_rate_rad_s: 5.0e-6,
        gyro_residual_rad_s: 5.0e-6,
        delta_temp_k: 0.02, // 20 mK
        grad_temp_k: 0.005, // 5 mK
        temp_k: 295.15,
        default_dwell_s: 60.0,
        max_baseline_m: 0.5,
        notes: "Typical concrete building floor with HVAC / nearby traffic",
    };

    /// Fixed perimeter station or drive-through cargo checkpoint portal.
    pub const FIXED_PORTAL: Self = Self {
        id: "fixed_portal",
        name: "Fixed Perimeter / Cargo Portal",
        linear_vib_asd: 3.0e-5,    // isolated concrete plinth near road/portal
        angular_accel_asd: 2.0e-6, // rigid pier
        rotation_rate_rad_s: 1.0e-7,
        gyro_residual_rad_s: 1.0e-7,
        delta_temp_k: 0.001, // 1 mK active Peltier/PID thermal control
        grad_temp_k: 0.0002, // 0.2 mK across ovenized enclosure
        temp_k: 298.15,
        default_dwell_s: 30.0, // vehicle pass or continuous integration window
        max_baseline_m: 1.2,
        notes: "Vibration-isolated concrete pier + active mK thermal enclosure",
    };

    /// Mobile vehicle / rover with stabilized gimbal + navigation-grade FOG gyro compensation.
    pub const MOBILE_VEHICLE: Self = Self {
        id: "mobile_vehicle",
        name: "Mobile Rover / Vehicle (Gimbal + FOG)",
        linear_vib_asd: 1.0e-1,    // ~10 mg/√Hz after passive vehicle suspension isolation
        angular_accel_asd: 1.0e-3, // residual gimbal jitter
        rotation_rate_rad_s: 1.0e-3, // ~0.057 deg/s residual gimbal drift/turning
        gyro_residual_rad_s: 5.0e-7, // ~0.1 deg/hr navigation-grade FOG residual
        delta_temp_k: 0.005,         // 5 mK active enclosure
        grad_temp_k: 0.001,
        temp_k: 298.15,
        default_dwell_s: 10.0, // moving spatial averaging window
        max_baseline_m: 0.5,
        notes: "Isolated gimbal + 0.1 deg/hr FOG compensation; assumes active rotation subtraction",
    };

    /// All standard deployment environments.
    #[must_use]
    pub fn all() -> [Self; 4] {
        [
            Self::PORTABLE_QUIET,
            Self::PORTABLE_URBAN,
            Self::FIXED_PORTAL,
            Self::MOBILE_VEHICLE,
        ]
    }

    /// Residual uncompensated centrifugal fake gradient, in Eötvös:
    /// `δΓ_cent = (2 |Ω| δΩ + δΩ²) / EOTVOS`.
    #[must_use]
    pub fn centrifugal_residual_e(&self) -> f64 {
        let w = self.rotation_rate_rad_s.abs();
        let dw = self.gyro_residual_rad_s.abs();
        (2.0 * w * dw + dw * dw) / EOTVOS
    }
}
