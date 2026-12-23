//! Diamond D12: Mobile Stabilized 3-Axis Gyro-Gimbal, 6-DOF Linear Isolator, and
//! Navigation-Grade IMU Feedforward Subsystem.
//!
//! Layer 5B proved honestly that unassisted `MOBILE_VEHICLE` operation fails `<= 0.25 m` CRLB
//! across every instrument class (`crossed_bar_opt` 162 E, `rag_ftg` 17.9 E). Real airborne and
//! vehicle-mounted FTGs (Bell Geospace / Lockheed Martin Air-FTG) close mobile operation with:
//! 1. **6-DOF Translational Isolator** (`f_iso = 0.5–1.0 Hz`): attenuates the `1.5 Hz` chassis
//!    suspension bounce peak (`-19 dB` at `3 f_spin = 1.5 Hz` for RAG).
//! 2. **Closed-Loop 3-Axis Gyro-Stabilized Gimbal** (`f_gb = 10–25 Hz` torque servo driven by a
//!    tactical or nav-grade FOG/RLG): rejects chassis pitch/roll/yaw (`|S_gb(f)|`) down to the
//!    gyro ARW + INS Schuler-aided tilt floor, eliminating both `g_0 θ(f)` tilt-to-horiz noise,
//!    angular accel leakage, and `Ω²` centrifugal drift.
//! 3. **Rigidly-Mounted 3-Axis Quartz IMU Linear Feedforward** (QA-3000 / tactical MEMS):
//!    identifies and subtracts `c_lin · a_imu(t)` online via RLS/Wiener regression, limited by
//!    physical IMU self-noise, timing sync jitter `2π f δt`, and calibration estimation residual.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::gravity::{EOTVOS, G0};
use crate::seismic::SeismicProfile;
use crate::tolerance::Rng;
use crate::twin::synthesize_colored_noise;

/// Physical specification of a mobile stabilized gimbal + linear isolator + IMU feedforward deck.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GimbalImuSpec {
    pub id: &'static str,
    pub name: &'static str,
    /// Additional mechanical + electronics mass of gimbal, isolator & nav-IMU deck, kg.
    pub subsystem_mass_kg: f64,
    /// Additional steady-state electrical power (torque motors + FOG/RLG + IMU + DSP), W.
    pub subsystem_power_w: f64,
    /// 6-DOF passive/active translational isolator corner frequency, Hz (`0.0` = rigid mount).
    pub lin_iso_hz: f64,
    /// Translational isolator damping quality factor `Q` (e.g. `1.0` -> `ζ = 0.5`).
    pub lin_iso_q: f64,
    /// Closed-loop 3-axis gyro-gimbal servo unity-gain bandwidth, Hz (`0.0` = unstabilized).
    pub gimbal_bw_hz: f64,
    /// Closed-loop gimbal servo damping ratio `ζ` (typically `0.707`).
    pub gimbal_damping: f64,
    /// Gyro Angle Random Walk (rate white noise ASD), `(rad/s) / √Hz`.
    pub gyro_arw_rad_s_rthz: f64,
    /// Gyro bias instability `δΩ` (residual after navigation alignment), rad/s.
    pub gyro_bias_instab_rad_s: f64,
    /// Residual gimbal inertial rotation rate `|Ω_res|` during a straight corridor pass, rad/s.
    pub residual_turn_rate_rad_s: f64,
    /// Feedforward 3-axis accelerometer self-noise ASD, `(m/s²) / √Hz`.
    pub imu_accel_asd_m_s2_rthz: f64,
    /// Online RLS/Wiener linear feedforward calibration residual fraction (`1.0` = disabled).
    pub ff_cal_residual: f64,
    /// IMU-to-gradiometer sampling synchronization jitter `δt`, s.
    pub ff_sync_jitter_s: f64,
}

impl GimbalImuSpec {
    /// Unassisted vehicle chassis (rigid mount, no gimbal, no IMU feedforward).
    pub const UNASSISTED: Self = Self {
        id: "unassisted",
        name: "Unassisted Vehicle Chassis",
        subsystem_mass_kg: 0.0,
        subsystem_power_w: 0.0,
        lin_iso_hz: 0.0,
        lin_iso_q: 1.0,
        gimbal_bw_hz: 0.0,
        gimbal_damping: 0.707,
        gyro_arw_rad_s_rthz: 0.0,
        gyro_bias_instab_rad_s: 5.0e-7,
        residual_turn_rate_rad_s: 1.0e-3,
        imu_accel_asd_m_s2_rthz: 0.0,
        ff_cal_residual: 1.0,
        ff_sync_jitter_s: 0.0,
    };

    /// Compact tactical rover stabilization deck (`+18 kg`, `+45 W`):
    /// `1.0 Hz` elastomer/pneumatic isolator + `10 Hz` 3-axis gimbal + tactical FOG
    /// (`0.015 °/√hr` = `4.36e-6 rad/s/√Hz`, `0.05 °/hr` bias) + tactical IMU (`80 µg/√Hz`,
    /// `3%` online RLS residual, `200 µs` sync).
    pub const TACTICAL_ROVER: Self = Self {
        id: "tactical_rover",
        name: "Tactical Gimbal + MEMS/FOG IMU (+18 kg, +45 W)",
        subsystem_mass_kg: 18.0,
        subsystem_power_w: 45.0,
        lin_iso_hz: 1.0,
        lin_iso_q: 1.2,
        gimbal_bw_hz: 10.0,
        gimbal_damping: 0.707,
        gyro_arw_rad_s_rthz: 4.36e-6,     // 0.015 deg/sqrt(hr)
        gyro_bias_instab_rad_s: 2.42e-7,  // 0.05 deg/hr
        residual_turn_rate_rad_s: 2.0e-4, // 0.011 deg/s straight-pass gimbal hold
        imu_accel_asd_m_s2_rthz: 7.85e-4, // 80 µg/√Hz tactical quartz/MEMS accel
        ff_cal_residual: 0.03,            // -30 dB online RLS linear feedforward
        ff_sync_jitter_s: 2.0e-4,         // 200 µs sync
    };

    /// Navigation-grade mobile FTG stabilization deck (Bell Geospace / Lockheed Air-FTG class,
    /// `+42 kg`, `+110 W`): `0.5 Hz` active pneumatic/hexapod isolator + `25 Hz` 3-axis torque
    /// gimbal + nav-grade RLG/FOG (`0.001 °/√hr` = `2.91e-7 rad/s/√Hz`, `0.003 °/hr` bias) +
    /// Honeywell QA-3000 quartz accelerometer triad (`5 µg/√Hz`, `1%` RLS residual, `50 µs` sync).
    pub const NAV_GRADE_FTG: Self = Self {
        id: "nav_grade_ftg",
        name: "Nav-Grade RLG Gimbal + QA-3000 FF + 0.5 Hz Iso (+42 kg, +110 W)",
        subsystem_mass_kg: 42.0,
        subsystem_power_w: 110.0,
        lin_iso_hz: 0.5,
        lin_iso_q: 1.0,
        gimbal_bw_hz: 25.0,
        gimbal_damping: 0.707,
        gyro_arw_rad_s_rthz: 2.91e-7,     // 0.001 deg/sqrt(hr) HG9900 / iXblue Phins class
        gyro_bias_instab_rad_s: 1.45e-8,  // 0.003 deg/hr nav-grade bias instability
        residual_turn_rate_rad_s: 1.0e-4, // inertial gimbal hold on straight corridor pass
        imu_accel_asd_m_s2_rthz: 4.90e-5, // 5 µg/√Hz Honeywell QA-3000 quartz accel
        ff_cal_residual: 0.01,            // -40 dB online RLS/Wiener linear feedforward
        ff_sync_jitter_s: 5.0e-5,         // 50 µs FPGA hardware-triggered sync
    };

    /// Exact 2nd-order translational isolator transmissibility `|T_lin(f)|`.
    #[must_use]
    pub fn lin_isolator_gain(&self, freq_hz: f64) -> f64 {
        if self.lin_iso_hz <= 0.0 {
            return 1.0;
        }
        let r = freq_hz.max(1e-4) / self.lin_iso_hz;
        let two_zeta_r = r / self.lin_iso_q.max(0.25);
        ((1.0 + two_zeta_r * two_zeta_r)
            / ((1.0 - r * r).powi(2) + two_zeta_r * two_zeta_r))
            .sqrt()
    }

    /// Exact 2nd-order closed-loop gyro-gimbal disturbance sensitivity `|S_gb(f)| = |1 / (1 + L)|`.
    /// Rejects chassis tilt & angular accel below `gimbal_bw_hz` as `(f / f_gb)²`.
    #[must_use]
    pub fn gimbal_disturbance_sensitivity(&self, freq_hz: f64) -> f64 {
        if self.gimbal_bw_hz <= 0.0 {
            return 1.0;
        }
        let r = freq_hz.max(1e-4) / self.gimbal_bw_hz;
        let d = 2.0 * self.gimbal_damping * r;
        (r * r) / ((1.0 - r * r).powi(2) + d * d).sqrt()
    }

    /// Effective fractional linear-acceleration feedforward residual `hypot(cal_res, 2π f δt)`.
    #[must_use]
    pub fn ff_residual_factor(&self, freq_hz: f64) -> f64 {
        if self.ff_cal_residual >= 1.0 {
            return 1.0;
        }
        let phase_err = 2.0 * PI * freq_hz.max(1e-4) * self.ff_sync_jitter_s;
        self.ff_cal_residual.hypot(phase_err).min(1.0)
    }

    /// Effective residual linear acceleration ASD seen by the gradiometer head after translational
    /// isolation and online IMU feedforward cancellation, `(m/s²) / √Hz`.
    #[must_use]
    pub fn effective_linear_asd(&self, raw_chassis_lin_asd: f64, freq_hz: f64) -> f64 {
        let a_iso = raw_chassis_lin_asd * self.lin_isolator_gain(freq_hz);
        if self.ff_cal_residual >= 1.0 {
            return a_iso;
        }
        let a_res_chassis = a_iso * self.ff_residual_factor(freq_hz);
        a_res_chassis.hypot(self.imu_accel_asd_m_s2_rthz)
    }

    /// Effective residual tilt angle ASD `θ_res(f)` (rad/√Hz) on the stabilized gimbal platform:
    /// combines gimbal-rejected chassis tilt with gyro ARW integrated tilt (clamped at the `0.01 Hz`
    /// INS/Schuler vertical-aiding corner).
    #[must_use]
    pub fn residual_tilt_rad_asd(&self, raw_chassis_tilt_to_horiz_asd: f64, freq_hz: f64) -> f64 {
        let theta_chassis = raw_chassis_tilt_to_horiz_asd / G0;
        if self.gimbal_bw_hz <= 0.0 {
            return theta_chassis;
        }
        let s_gb = self.gimbal_disturbance_sensitivity(freq_hz);
        let f_aid = freq_hz.max(0.01); // INS Schuler/GNSS vertical-aiding loop corner
        let theta_gyro = self.gyro_arw_rad_s_rthz / (2.0 * PI * f_aid);
        (s_gb * theta_chassis).hypot(theta_gyro)
    }

    /// Effective apparent horizontal acceleration ASD from residual gimbal tilt `g_0 * θ_res(f)`,
    /// `(m/s²) / √Hz`.
    #[must_use]
    pub fn effective_tilt_to_horiz_asd(
        &self,
        raw_chassis_tilt_to_horiz_asd: f64,
        freq_hz: f64,
    ) -> f64 {
        G0 * self.residual_tilt_rad_asd(raw_chassis_tilt_to_horiz_asd, freq_hz)
    }

    /// Effective residual angular acceleration ASD on the stabilized gimbal, `(rad/s²) / √Hz`.
    #[must_use]
    pub fn effective_angular_asd(&self, raw_chassis_ang_asd: f64, freq_hz: f64) -> f64 {
        if self.gimbal_bw_hz <= 0.0 {
            return raw_chassis_ang_asd;
        }
        let s_gb = self.gimbal_disturbance_sensitivity(freq_hz);
        let alpha_gyro = 2.0 * PI * freq_hz.max(1e-4) * self.gyro_arw_rad_s_rthz;
        (s_gb * raw_chassis_ang_asd).hypot(alpha_gyro)
    }

    /// Residual uncompensated centrifugal fake gradient on the inertially held gimbal, Eötvös:
    /// `δΓ_cent = (2 |Ω_res| δΩ + δΩ²) / EOTVOS`.
    #[must_use]
    pub fn centrifugal_residual_e(&self) -> f64 {
        let w = self.residual_turn_rate_rad_s.abs();
        let dw = self.gyro_bias_instab_rad_s.abs();
        (2.0 * w * dw + dw * dw) / EOTVOS
    }

    /// Residual Earth `3086 E` vertical-gradient tilt leak ASD `4629 E/rad * θ_res(f)`, `E / √Hz`.
    #[must_use]
    pub fn earth_tilt_leak_asd_e(&self, raw_chassis_tilt_to_horiz_asd: f64, freq_hz: f64) -> f64 {
        4629.0 * self.residual_tilt_rad_asd(raw_chassis_tilt_to_horiz_asd, freq_hz)
    }
}

/// Time-domain stochastic verification of online IMU linear acceleration feedforward cancellation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ImuFeedforwardSimReport {
    /// Raw uncompensated mobile gradiometer RMS under `MobileChassis` vibration, E.
    pub raw_rms_e: f64,
    /// Post-feedforward compensated RMS (after online OLS/Wiener subtraction of `c_hat * a_imu`), E.
    pub compensated_rms_e: f64,
    /// Achieved broadband vibration cancellation ratio `20 log10(raw_rms / comp_rms)`, dB.
    pub cancellation_db: f64,
    /// Recovered mean gravity gradient over the `40.96 s` run, E (vs `true_gradient_e`).
    pub recovered_gradient_e: f64,
    /// Relative identification error `|c_hat - c_true| / c_true` of the linear CMRR coupling vector.
    pub coupling_est_rel_err: f64,
}

/// Time-domain stochastic verification of online IMU linear acceleration feedforward cancellation:
/// synthesizes Parseval-exact colored `MobileChassis` acceleration (filtered through `spec`'s
/// translational isolator), injects a large linear-vibration leak `c_true * a(t)` on top of
/// `true_gradient_e`, corrupts the IMU stream with real accelerometer self-noise + timing sync
/// jitter `δt`, and verifies online Wiener/OLS cancellation & gradient recovery.
#[must_use]
pub fn verify_imu_feedforward_rls(
    spec: &GimbalImuSpec,
    chassis_scale_m_s2_rthz: f64,
    coupling_e_per_m_s2: f64,
    true_gradient_e: f64,
    sensor_white_e_rthz: f64,
    seed: u64,
) -> ImuFeedforwardSimReport {
    let n = 4096usize;
    let fs = 100.0;
    let dt = 1.0 / fs;
    let mut rng = Rng::seeded(seed);

    let a_iso = synthesize_colored_noise(
        n,
        fs,
        |f| {
            SeismicProfile::MobileChassis.linear_asd(f, chassis_scale_m_s2_rthz)
                * spec.lin_isolator_gain(f)
        },
        &mut rng,
    );

    let sigma_sensor_sample = sensor_white_e_rthz * (0.5 * fs).sqrt();
    let sigma_imu_sample = spec.imu_accel_asd_m_s2_rthz * (0.5 * fs).sqrt();

    let mut y_raw = vec![0.0; n];
    let mut a_imu = vec![0.0; n];
    for i in 0..n {
        y_raw[i] = true_gradient_e + coupling_e_per_m_s2 * a_iso[i] + rng.normal() * sigma_sensor_sample;
        // Exact fractional timing sync lag δt via central finite difference `a(t - δt) ≈ a(t) - δt a'(t)`
        let da_dt = if i > 0 && i + 1 < n {
            (a_iso[i + 1] - a_iso[i - 1]) / (2.0 * dt)
        } else {
            0.0
        };
        a_imu[i] = (a_iso[i] - spec.ff_sync_jitter_s * da_dt) + rng.normal() * sigma_imu_sample;
    }

    // Online OLS / Wiener identification of `[mean_grad, c_hat]` from `(y_raw, a_imu)`
    let nf = n as f64;
    let y_bar = y_raw.iter().sum::<f64>() / nf;
    let a_bar = a_imu.iter().sum::<f64>() / nf;
    let mut cov_ay = 0.0;
    let mut var_a = 0.0;
    for i in 0..n {
        let da = a_imu[i] - a_bar;
        let dy = y_raw[i] - y_bar;
        cov_ay += da * dy;
        var_a += da * da;
    }
    let c_hat = if var_a > 1e-18 { cov_ay / var_a } else { 0.0 };
    let grad_hat = y_bar - c_hat * a_bar;

    let mut raw_ssr = 0.0;
    let mut comp_ssr = 0.0;
    for i in 0..n {
        let er = y_raw[i] - true_gradient_e;
        let ec = (y_raw[i] - c_hat * a_imu[i]) - true_gradient_e;
        raw_ssr += er * er;
        comp_ssr += ec * ec;
    }
    let raw_rms_e = (raw_ssr / nf).sqrt();
    let compensated_rms_e = (comp_ssr / nf).sqrt();
    let cancellation_db = 20.0 * (raw_rms_e / compensated_rms_e.max(1e-12)).log10();

    ImuFeedforwardSimReport {
        raw_rms_e,
        compensated_rms_e,
        cancellation_db,
        recovered_gradient_e: grad_hat,
        coupling_est_rel_err: ((c_hat - coupling_e_per_m_s2) / coupling_e_per_m_s2).abs(),
    }
}
