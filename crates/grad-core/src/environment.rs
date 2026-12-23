//! Security deployment environments: seismic vibration, rotational jitter, centrifugal coupling,
//! and thermal drift.
//!
//! References:
//! - Peterson (1993), USGS Open-File Report 93-322 (New Low/High Noise Models: NLNM / NHNM).
//! - Airborne/mobile gravity gradiometry centrifugal coupling: `Γ_centrifugal = Ω²` (1 E = 1e-9 s⁻²).

use serde::{Deserialize, Serialize};

use crate::gimbal::GimbalImuSpec;
use crate::gravity::EOTVOS;
use crate::seismic::SeismicProfile;

/// Operating environment for a security gradiometer deployment.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Environment {
    pub id: &'static str,
    pub name: &'static str,
    /// Frequency-dependent seismic/platform vibration spectrum model (Diamond D4).
    pub seismic: SeismicProfile,
    /// Optional mobile stabilized 3-axis gyro-gimbal + isolator + IMU feedforward deck (Diamond D12).
    pub gimbal: Option<GimbalImuSpec>,
    /// Reference linear acceleration ASD scale, `(m/s²) / sqrt(Hz)`.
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
        name: "Portable Tripod (Quiet Field, USGS NHNM)",
        seismic: SeismicProfile::PetersonNhnm,
        gimbal: None,
        linear_vib_asd: 1.0e-5,    // reference scale; actual spectrum follows USGS Peterson NHNM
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
        seismic: SeismicProfile::UrbanBuilding,
        gimbal: None,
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
        seismic: SeismicProfile::IsolatedPier,
        gimbal: None,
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
        name: "Mobile Rover / Vehicle (Unassisted Chassis)",
        seismic: SeismicProfile::MobileChassis,
        gimbal: None,
        linear_vib_asd: 1.0e-1,    // ~10 mg/√Hz after passive vehicle suspension isolation
        angular_accel_asd: 1.0e-3, // residual gimbal jitter
        rotation_rate_rad_s: 1.0e-3, // ~0.057 deg/s residual gimbal drift/turning
        gyro_residual_rad_s: 5.0e-7, // ~0.1 deg/hr navigation-grade FOG residual
        delta_temp_k: 0.005,         // 5 mK active enclosure
        grad_temp_k: 0.001,
        temp_k: 298.15,
        default_dwell_s: 10.0, // moving spatial averaging window
        max_baseline_m: 0.5,
        notes: "Unassisted chassis vibration (no active gyro-gimbal or IMU linear feedforward)",
    };

    /// Mobile rover with compact tactical 3-axis gyro-gimbal + 1 Hz isolator + tactical IMU FF
    /// (`+18 kg`, `+45 W`, Diamond D12).
    pub const MOBILE_TACTICAL_GIMBAL: Self = Self {
        id: "mobile_tactical_gimbal",
        name: "Mobile Rover (Tactical Gimbal + IMU FF)",
        gimbal: Some(GimbalImuSpec::TACTICAL_ROVER),
        notes: "1.0 Hz isolator + 10 Hz tactical FOG gimbal + 80 µg/√Hz IMU feedforward (+18 kg, +45 W)",
        ..Self::MOBILE_VEHICLE
    };

    /// Mobile vehicle with navigation-grade RLG/FOG 3-axis gyro-gimbal + 0.5 Hz isolator +
    /// QA-3000 quartz IMU feedforward (`+42 kg`, `+110 W`, Bell/Lockheed FTG class, Diamond D12).
    pub const MOBILE_NAV_GIMBAL: Self = Self {
        id: "mobile_nav_gimbal",
        name: "Mobile Vehicle (Nav-Grade Gimbal + QA-3000 FF)",
        gimbal: Some(GimbalImuSpec::NAV_GRADE_FTG),
        notes: "0.5 Hz isolator + 25 Hz nav RLG gimbal + QA-3000 IMU feedforward (+42 kg, +110 W)",
        ..Self::MOBILE_VEHICLE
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
        if let Some(g) = self.gimbal {
            return g.centrifugal_residual_e();
        }
        let w = self.rotation_rate_rad_s.abs();
        let dw = self.gyro_residual_rad_s.abs();
        (2.0 * w * dw + dw * dw) / EOTVOS
    }

    /// Frequency-dependent linear acceleration ASD at `freq_hz`, `(m/s²) / sqrt(Hz)` (Diamond D4+D12).
    #[must_use]
    pub fn linear_vib_asd_at(&self, freq_hz: f64) -> f64 {
        let raw = self.seismic.linear_asd(freq_hz, self.linear_vib_asd);
        match self.gimbal {
            Some(g) => g.effective_linear_asd(raw, freq_hz),
            None => raw,
        }
    }

    /// Diamond D9+D12: Apparent horizontal acceleration ASD from ground/platform tilt `g_0 * θ(f)`,
    /// `(m/s²) / sqrt(Hz)` (Rayleigh-wave dispersion + Sorrells tilt, attenuated by gyro-gimbal).
    #[must_use]
    pub fn tilt_to_horiz_asd_at(&self, freq_hz: f64) -> f64 {
        let raw = self.seismic.tilt_to_horiz_asd(freq_hz, self.linear_vib_asd);
        match self.gimbal {
            Some(g) => g.effective_tilt_to_horiz_asd(raw, freq_hz),
            None => raw,
        }
    }

    /// Diamond D9+D12: Combined effective horizontal linear acceleration ASD `sqrt(a_lin² + (g_0 θ)²)`.
    #[must_use]
    pub fn effective_horiz_vib_asd_at(&self, freq_hz: f64) -> f64 {
        self.linear_vib_asd_at(freq_hz)
            .hypot(self.tilt_to_horiz_asd_at(freq_hz))
    }

    /// Frequency-dependent angular acceleration ASD at `freq_hz`, `(rad/s²) / sqrt(Hz)` (Diamond D4+D12).
    #[must_use]
    pub fn angular_accel_asd_at(&self, freq_hz: f64) -> f64 {
        let raw = self.seismic.angular_asd(freq_hz, self.angular_accel_asd);
        match self.gimbal {
            Some(g) => g.effective_angular_asd(raw, freq_hz),
            None => raw,
        }
    }

    /// Additional mobile gimbal/isolator/IMU subsystem mass (kg) and power (W) required by this
    /// deployment environment (`(0.0, 0.0)` for stationary tripod/portal).
    #[must_use]
    pub fn gimbal_swap(&self) -> (f64, f64) {
        match self.gimbal {
            Some(g) => (g.subsystem_mass_kg, g.subsystem_power_w),
            None => (0.0, 0.0),
        }
    }
}
