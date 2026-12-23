//! Variation 3: Rotating Accelerometer Gradiometer (RAG / Lockheed-Bell FTG class).
//!
//! Diamond D10 hardened to full D1–D9 physics & SWaP rigor:
//! - Exact `1ω` / `3ω` heterodyne linear-vibration mixing (`0.5 Hz` & `1.5 Hz` into `2ω = 1.0 Hz`
//!   carrier) using D9 `effective_horiz_vib_asd_at` (USGS Peterson + `g_0 θ` tilt coupling).
//! - Dynamic `0.816 g` `1ω` canted-umbrella (`54.74°`) Lorentz voice-coil force rebalance,
//!   $I^2 R$ rotor Joule heating, and quadratic nonlinearity $k_2 a^2 \to 2\omega$ rectification
//!   bias (`k_2 g_⊥² / B`) + thermal ovenization drift.
//! - First-principles D1 Lifshitz-Roukes silicon flexure TED, D2 dual Mu-Metal shielding against
//!   1,800 kg steel SUV `2ω` magnetic spoofing, and D5 1550 nm optical homodyne readout.
//! - True all-up 3-disk umbrella SWaP closure matching the 5-part CortenForge CAD BOM in
//!   `fabrication::build_rag_fabrication_package`.
//! - Time-domain deterministic AND stochastic `2ω` lock-in demodulation verification.

use std::f64::consts::PI;

use cortenforge::cf_design::Solid;
use nalgebra::{Matrix3, Point3, Vector3};
use serde::{Deserialize, Serialize};

use grad_core::dissipation::lifshitz_roukes_ted_inv_q;
use grad_core::environment::Environment;
use grad_core::gravity::{EOTVOS, G0, MM};
use grad_core::magnetics::{EARTH_B_T, MagneticShieldSpec, vehicle_magnetic_dipole};
use grad_core::materials::{AL_6061, INVAR_36, MU_METAL, Material, SILICON, TUNGSTEN};
use grad_core::noise::{DampingModel, ReadoutModel, boxcar_rms, linear_thermal_accel_asd};
use grad_core::optics::OpticalReadoutSpec;
use grad_core::self_gravity::analyze_housing;
use grad_core::tolerance::{FabricationGrade, Rng, ToleranceStats};
use grad_core::twin::synthesize_colored_noise;
use grad_core::variant::{GradiometerVariant, NoiseBudget, Scorecard, TensorChannel};

/// Complete Diamond D10 first-principles physics & SWaP breakdown for a 3-disk FTG `rag_ftg`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RagPhysicsReport {
    /// Peak `1ω` tangential rebalance force per proof mass on `54.74°` canted disk, N.
    pub rebalance_force_1w_n: f64,
    /// Total Lorentz voice-coil Joule heating across all accelerometers (all disks), W.
    pub coil_joule_heat_w: f64,
    /// Static `2ω` fake gravity gradient from quadratic nonlinearity `k_2 g_⊥² / B`, E.
    pub k2_rectification_bias_e: f64,
    /// Residual `2ω` thermal drift from `dk_2/dT` over dwell inside active mK oven, E.
    pub k2_thermal_drift_e: f64,
    /// Silicon flexure Lifshitz-Roukes TED quality factor `Q_TED` at `accel_f0_hz`.
    pub q_ted_silicon: f64,
    /// Combined silicon flexure quality factor `1 / (1/Q_struct + 1/Q_TED)`.
    pub q_total_silicon: f64,
    /// Dual 1 mm Mu-Metal magnetic shielding factor `S_B` around each spinning disk.
    pub shield_factor_sb: f64,
    /// Passing 1,800 kg steel SUV (`500 A·m²` @ `3 m`) `2ω` magnetic spoof (shielded), E.
    pub suv_mag_spoof_e: f64,
    /// Same steel SUV magnetic spoof unshielded (`S_B = 1`), E.
    pub suv_mag_spoof_unshielded_e: f64,
    /// Derived D5 1550 nm optical homodyne readout noise at `2ω` carrier over dwell, E.
    pub optics_readout_e: f64,
    /// True heterodyne linear-vib noise mixed from `f_spin` & `3 f_spin` (incl. `g_0 θ` tilt), E.
    pub heterodyne_lin_vib_e: f64,
    /// Derived linear CMRR from built-in 1ω Earth-gravity (`0.816 g`) scale-factor self-cal (no magic trim!).
    pub derived_lin_cmrr: f64,
    /// Derived angular CMRR from quadrature pair scale-factor self-cal.
    pub derived_ang_cmrr: f64,
    /// True all-up 3-disk system electrical power (motors + encoders + voice-coils + mK oven), W.
    pub system_power_w: f64,
}

/// Time-domain stochastic `2ω` lock-in verification summary for one spinning disk.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RagStochasticDemodReport {
    pub recovered_gxy_e: f64,
    pub recovered_half_diff_e: f64,
    /// Measured `2ω` bias induced purely by `k_2` quadratic nonlinearity on `0.816 g`, E.
    pub measured_k2_bias_e: f64,
    /// Exact analytical `k_2 g_⊥² / B` bias, E.
    pub analytic_k2_bias_e: f64,
    /// Measured amplitude of `1ω`/`3ω` heterodyne leakage from a `1 m/s²` tone at `3 f_spin`, E.
    pub measured_3w_heterodyne_e: f64,
    /// Exact analytical `3ω` heterodyne leakage `|δs0 - δs2| / (4 B) * A`, E.
    pub analytic_3w_heterodyne_e: f64,
}

/// Design parameters for a Rotating Accelerometer Gradiometer (1 disk or 3-disk FTG umbrella).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RotatingAccelerometer {
    pub id: &'static str,
    pub name: &'static str,
    /// Proof mass per tangential accelerometer (4 per disk), kg.
    pub proof_mass_kg: f64,
    /// Disk radius `R`, m (diameter / baseline `B = 2 R`).
    pub disk_radius_m: f64,
    /// Accelerometer internal resonant frequency `f_0`, Hz (must be `>> 2 f_spin`).
    pub accel_f0_hz: f64,
    /// Silicon hinge thickness (for Lifshitz-Roukes TED), mm.
    pub flexure_thickness_mm: f64,
    /// Disk spin rate `f_spin`, Hz (signal modulated at `2 f_spin`).
    pub spin_hz: f64,
    /// 3 canted disks (`54.74°` umbrella FTG) for full 5-component tensor vs 1 horizontal disk.
    pub three_disk_ftg: bool,
    /// Spin-rate fractional jitter ASD right at `2 f_spin`, `1 / sqrt(Hz)` (motor/encoder PLL).
    pub spin_jitter_2w_asd: f64,
    /// Bearing radial-tilt wobble ASD right at `2 f_spin`, `rad / sqrt(Hz)` (air/magnetic spindle).
    pub bearing_wobble_2w_asd: f64,
    /// Quadratic accelerometer nonlinearity `k_2` (`a_meas = a + k_2 a²`), s²/m (`5e-7` = 5 µg/g²).
    pub accel_k2_s2_m: f64,
    /// Fractional temperature sensitivity of `k_2` (`(1/k_2) dk_2/dT`), 1/K.
    pub k2_tempco_per_k: f64,
    /// Active rotor oven RMS temperature stability over dwell, K (`1e-3` K = 1 mK PID oven).
    pub rotor_oven_delta_t_k: f64,
    /// Voice-coil Lorentz motor constant `K_f = B L`, N/A, and coil resistance `R_c`, Ω.
    pub coil_kf_n_per_a: f64,
    pub coil_resistance_ohm: f64,
    /// First-principles D5 optical homodyne readout specification.
    pub optical_readout: OpticalReadoutSpec,
    /// Housing wall thickness, mm.
    pub housing_wall_mm: f64,
    pub flexure_material: Material,
    pub mass_material: Material,
    pub housing_material: Material,
    pub damping: DampingModel,
    pub readout: ReadoutModel,
    pub fab: FabricationGrade,
    pub voxel_mm: f64,
}

impl RotatingAccelerometer {
    /// High-tier 3-Disk Full-Tensor Rotating Accelerometer Gradiometer (air/magnetic bearing class).
    #[must_use]
    pub fn ftg_precision() -> Self {
        Self {
            id: "rag_ftg",
            name: "Rotating Accelerometer (3-Disk FTG, 2ω Lock-In)",
            proof_mass_kg: 0.050,     // 50 g tungsten masses (4/disk = 12 total)
            disk_radius_m: 0.15,      // 300 mm diameter disk (baseline B = 0.30 m)
            accel_f0_hz: 25.0,        // well above 2*f_spin = 1 Hz
            flexure_thickness_mm: 0.25, // 250 µm etched <100> Si guided hinge
            spin_hz: 0.5,             // 30 RPM -> 1.0 Hz lock-in carrier!
            three_disk_ftg: true,
            spin_jitter_2w_asd: 1.0e-7,    // high-inertia rotor + optical encoder PLL
            bearing_wobble_2w_asd: 5.0e-8, // ~0.01 arcsec/√Hz precision air/magnetic spindle
            accel_k2_s2_m: 5.0e-7,         // ~5 µg/g² navigation-grade closed-loop rebalance
            k2_tempco_per_k: 1.0e-5,       // 10 ppm/K pair-matched SmCo voice-coil tempco
            rotor_oven_delta_t_k: 1.0e-3,  // 1 mK active PID thermal oven around spinning disks
            coil_kf_n_per_a: 4.0,          // 4 N/A SmCo Lorentz voice-coil
            coil_resistance_ohm: 12.0,     // 12 Ω copper coil
            optical_readout: OpticalReadoutSpec::COMPACT_HOMODYNE_1550NM,
            housing_wall_mm: 3.0,
            flexure_material: SILICON,
            mass_material: TUNGSTEN,
            housing_material: INVAR_36,
            damping: DampingModel::Structural,
            readout: ReadoutModel::OPTICAL_HOMODYNE,
            fab: FabricationGrade::MONOLITHIC_ACTIVE_TRIM,
            voxel_mm: 5.0,
        }
    }

    /// Baseline diameter `B = 2 R`, m.
    #[must_use]
    pub fn baseline_m(&self) -> f64 {
        2.0 * self.disk_radius_m
    }

    /// Lock-in carrier frequency `2 f_spin`, Hz.
    #[must_use]
    pub fn carrier_hz(&self) -> f64 {
        2.0 * self.spin_hz
    }

    /// Dual 1 mm Mu-Metal magnetic shield radii sized around each spinning disk housing.
    #[must_use]
    pub fn effective_magnetic_shield(&self) -> MagneticShieldSpec {
        let r_out = self.disk_radius_m * 1e3 + 25.0 + self.housing_wall_mm;
        MagneticShieldSpec {
            mu_r: 25_000.0,
            layers: 2,
            r1_mm: r_out + 6.0,
            r2_mm: r_out + 22.0,
            thickness_mm: 1.5, // 1.5 mm Mu-Metal needed on wide 300 mm disks for >64 dB S_B
            chamber_remanent_b_t: 1.0e-7,
            bob_remanent_m_a_m: 1.0e-3,
        }
    }

    /// True all-up non-housing SWaP hardware mass (Diamond D10):
    /// 3× spinning rotor disks, 3× air/mag bearing spindles + brushless motors + encoders,
    /// 3× dual laminated 1+1 mm Mu-Metal/Al shields, 54.74° Al-6061 umbrella frame, and
    /// 2.5 kg PLL/servo/oven electronics payload, kg.
    #[must_use]
    pub fn auxiliary_swap_mass_kg(&self) -> f64 {
        let disks = if self.three_disk_ftg { 3.0 } else { 1.0 };
        let shield = self.effective_magnetic_shield();
        // Rotor disk (Al-6061 Ø320 mm x 8 mm lightened ~65% fill):
        let r_disk = self.disk_radius_m + 0.010;
        let rotor_kg = disks * (0.65 * PI * r_disk * r_disk * 0.008 * AL_6061.density);
        // Precision spindle + brushless torque motor + optical encoder (~1.35 kg / disk)
        let spindle_kg = disks * 1.35;
        // Dual laminated 1+1 mm Mu-Metal/Al cylindrical shields around each disk housing
        let rho_lam = 0.5 * (MU_METAL.density + AL_6061.density);
        let t_lam = (shield.thickness_mm + 1.0) * MM;
        let h_sh = 0.072; // 72 mm axial height around 56 mm housing
        let cyl_area = |r_mm: f64| -> f64 {
            let r = r_mm * MM;
            2.0 * PI * r * h_sh + 2.0 * PI * r * r
        };
        let shields_kg = disks * rho_lam * t_lam * (cyl_area(shield.r1_mm) + cyl_area(shield.r2_mm));
        // 54.74° CNC Al-6061 umbrella carrier frame + tripod/gimbal interface
        let frame_kg = if self.three_disk_ftg { 2.4 } else { 0.8 };
        // Motor drives + encoder PLLs + 12x voice-coil servos + mK thermal oven electronics
        let electronics_kg = 2.5;
        rotor_kg + spindle_kg + shields_kg + frame_kg + electronics_kg
    }

    /// Exact Diamond D10+D10b physics breakdown for this RAG configuration under `env` and `dwell_s`.
    /// Derives post-trim linear/angular CMRR directly from built-in `1ω` (`0.816 g`) Earth-gravity
    /// self-calibration + 20-bit gain-trim DAC + ovenized SmCo scale-factor drift (zero magic `trim_factor`!).
    #[must_use]
    pub fn rag_physics_report(&self, env: &Environment, dwell_s: f64, raw_lin_mismatch: f64) -> RagPhysicsReport {
        let disks = if self.three_disk_ftg { 3.0 } else { 1.0 };
        let b = self.baseline_m();
        let f_spin = self.spin_hz;
        let f_mod = self.carrier_hz();
        let g_perp = if self.three_disk_ftg {
            G0 * (2.0_f64 / 3.0).sqrt()
        } else {
            0.0
        };

        // 1. Dynamic 1ω Lorentz voice-coil force & Joule heating
        let f_1w_peak = self.proof_mass_kg * g_perp;
        let i_rms = (f_1w_peak / 2f64.sqrt()) / self.coil_kf_n_per_a;
        let coil_joule_heat_w = disks * 4.0 * i_rms * i_rms * self.coil_resistance_ohm;

        // 2. Quadratic nonlinearity k_2 * a² -> constructive 2ω rectification bias & thermal drift
        let k2_rect_bias_e = (self.accel_k2_s2_m * g_perp * g_perp / b) / EOTVOS;
        let eff_oven_dt = self.rotor_oven_delta_t_k * (env.delta_temp_k / 0.01).clamp(0.2, 3.0);
        let k2_thermal_drift_e = k2_rect_bias_e * self.k2_tempco_per_k * eff_oven_dt;

        // 3. Silicon flexure Lifshitz-Roukes TED at accel_f0_hz
        let inv_q_ted = lifshitz_roukes_ted_inv_q(
            &self.flexure_material,
            self.flexure_thickness_mm * MM,
            self.accel_f0_hz,
            env.temp_k,
        );
        let q_ted_silicon = 1.0 / inv_q_ted.max(1e-30);
        let q_total_silicon = 1.0 / (self.flexure_material.loss_angle + inv_q_ted);

        // 3b. Diamond D10b: First-principles online 1ω Earth-gravity scale-factor self-calibration!
        //     On a 54.74° canted disk, g_⊥ = 8.0 m/s² at 1ω provides a continuous calibration tone
        //     (or 0.05 m/s² shaker on a flat 1-disk unit). Residual scale-factor mismatch is bounded by:
        //     (a) 15 s cal SNR against environment 1ω seismic + thermal/optical floor,
        //     (b) 20-bit gain-trim DAC quantization (~1e-6),
        //     (c) ovenized SmCo magnet dB/dT pair drift (k2_tempco * eff_oven_dt * 10) over dwell.
        let a_cal_ref = g_perp.max(0.05);
        let cal_t: f64 = 15.0;
        // Pre-mission stationary 15 s self-calibration against 1ω Earth gravity (8.0 m/s²),
        // matching crossed_bar's stationary self-cal assumption; operational env drives oven thermal drift!
        let noise_1w_asd = Environment::PORTABLE_QUIET
            .effective_horiz_vib_asd_at(f_spin)
            .mul_add(raw_lin_mismatch, 0.0)
            .hypot(linear_thermal_accel_asd(
                self.proof_mass_kg,
                self.accel_f0_hz,
                q_total_silicon,
                env.temp_k,
                f_spin,
                self.damping,
            ))
            .hypot(self.optical_readout.equiv_accel_asd(self.accel_f0_hz, f_spin));
        let cal_snr_floor = noise_1w_asd / (a_cal_ref * cal_t.sqrt());
        let gain_dac_floor = raw_lin_mismatch / (1u64 << 18) as f64;
        // SmCo pair-matched scale-factor thermal drift (~10 ppm/K * oven ΔT) + 20-bit ADC linearity (5e-7)
        let sf_thermal_drift = (10.0 * self.k2_tempco_per_k * eff_oven_dt).hypot(5.0e-7);
        let derived_lin_mismatch = cal_snr_floor
            .hypot(gain_dac_floor)
            .hypot(sf_thermal_drift)
            .min(raw_lin_mismatch);
        // Angular pair match uses both orthogonal pairs -> sqrt(2) higher residual floor
        let derived_ang_mismatch = (derived_lin_mismatch * 2f64.sqrt()).min(raw_lin_mismatch);
        let derived_lin_cmrr = 1.0 / derived_lin_mismatch.max(1e-12);
        let derived_ang_cmrr = 1.0 / derived_ang_mismatch.max(1e-12);

        // 4. D2 Dual Mu-Metal shielding against steel SUV (500 A·m² @ 3 m) 2ω Lorentz/eddy pickup
        let shield = self.effective_magnetic_shield();
        let sb = shield.shielding_factor();
        let (b_veh, grad_veh, _) = vehicle_magnetic_dipole(500.0, 3.0);
        let l_eff_coil = self.coil_kf_n_per_a / 0.4; // ~10 m wire in 0.4 T SmCo airgap
        let stray_factor = 1.0e-3; // 0.1% closed-pot magnetic circuit fringe-field leakage
        let spoof_for = |s_b: f64| -> f64 {
            let db_across = (grad_veh * b + 0.02 * b_veh) / s_b;
            let f_mag = stray_factor * i_rms * l_eff_coil * db_across;
            let a_mag = f_mag / self.proof_mass_kg;
            let a_earth = if s_b <= 1.5 {
                (stray_factor * i_rms * l_eff_coil * (0.01 * EARTH_B_T)) / self.proof_mass_kg
            } else {
                0.0
            };
            (a_mag.hypot(a_earth) / b) / EOTVOS
        };
        let suv_mag_spoof_e = spoof_for(sb);
        let suv_mag_spoof_unshielded_e = spoof_for(1.0);

        // 5. D5 First-principles 1550 nm optical homodyne readout at 2ω carrier
        let optics_readout_e = boxcar_rms(
            |f| self.optical_readout.equiv_accel_asd(self.accel_f0_hz, f) / (b * EOTVOS),
            dwell_s,
            Some(f_mod),
        );

        // 6. Exact heterodyne linear-vib mixing from f_spin (1ω) and 3 f_spin (3ω) into 2ω
        //    using derived CMRR & D9 effective_horiz_vib_asd_at (includes g_0 θ low-f tilt coupling!)
        let mix_1w = boxcar_rms(
            |f| env.effective_horiz_vib_asd_at(f) * derived_lin_mismatch / (b * EOTVOS),
            dwell_s,
            Some(f_spin),
        );
        let mix_3w = boxcar_rms(
            |f| env.effective_horiz_vib_asd_at(f) * derived_lin_mismatch / (b * EOTVOS),
            dwell_s,
            Some(3.0 * f_spin),
        );
        let heterodyne_lin_vib_e = (0.5 * (mix_1w * mix_1w + mix_3w * mix_3w)).sqrt();

        // 7. Real system electrical power: 3 spin motors+PLLs (45 W) + active mK ovens (36 W) +
        //    laser/servo electronics (14 W) + Lorentz coil Joule heat
        let system_power_w = disks * 15.0 + disks * 12.0 + 14.0 + coil_joule_heat_w;

        RagPhysicsReport {
            rebalance_force_1w_n: f_1w_peak,
            coil_joule_heat_w,
            k2_rectification_bias_e: k2_rect_bias_e,
            k2_thermal_drift_e,
            q_ted_silicon,
            q_total_silicon,
            shield_factor_sb: sb,
            suv_mag_spoof_e,
            suv_mag_spoof_unshielded_e,
            optics_readout_e,
            heterodyne_lin_vib_e,
            derived_lin_cmrr,
            derived_ang_cmrr,
            system_power_w,
        }
    }

    /// Exact time-domain demodulation of one spinning disk over `n_samples` across `n_turns` turns
    /// in a known gravity gradient `gamma`, linear accel `a_lin`, angular accel `alpha_z`, and DC
    /// accelerometer biases `biases`. Returns `(gamma_xy_hat, half_gxx_minus_gyy_hat)` in SI (`1/s²`).
    #[must_use]
    pub fn simulate_disk_demod(
        &self,
        gamma: &Matrix3<f64>,
        a_lin: &Vector3<f64>,
        alpha_z: f64,
        biases: [f64; 4],
        n_turns: usize,
        samples_per_turn: usize,
    ) -> (f64, f64) {
        let omega_s = 2.0 * PI * self.spin_hz;
        let total_n = n_turns * samples_per_turn;
        let dt = 1.0 / (self.spin_hz * samples_per_turn as f64);
        let r = self.disk_radius_m;

        let mut acc_cos = 0.0;
        let mut acc_sin = 0.0;
        for step in 0..total_n {
            let t = step as f64 * dt;
            let phi0 = omega_s * t;
            let mut a = [0.0; 4];
            for k in 0..4 {
                let phi = phi0 + k as f64 * (PI / 2.0);
                let r_hat = Vector3::new(phi.cos(), phi.sin(), 0.0);
                let t_hat = Vector3::new(-phi.sin(), phi.cos(), 0.0);
                let grav_vec = gamma * (r_hat * r);
                a[k] = t_hat.dot(&(a_lin + grav_vec)) + r * alpha_z + biases[k];
            }
            let s = (a[0] + a[2]) - (a[1] + a[3]);
            acc_cos += s * (2.0 * phi0).cos();
            acc_sin += s * (2.0 * phi0).sin();
        }
        let norm = 2.0 * r * total_n as f64;
        let gamma_xy_hat = acc_cos / norm;
        let half_diff_hat = -acc_sin / norm;
        (gamma_xy_hat, half_diff_hat)
    }

    /// Diamond D10 time-domain stochastic & nonlinear `2ω` spinning-disk verification:
    /// 1. Verifies exact `k_2` quadratic `2ω` rectification of `0.816 g` `1ω` umbrella gravity.
    /// 2. Verifies exact `3 f_spin` heterodyne mixing of linear vibration into the `2ω` passband.
    /// 3. Recovers `true_gxy_e` under colored USGS/environment seismic + scale-factor mismatch.
    #[must_use]
    pub fn simulate_disk_stochastic_demod(
        &self,
        env: &Environment,
        true_gxy_e: f64,
        lin_pair_mismatch: f64,
        seed: u64,
    ) -> RagStochasticDemodReport {
        let n = 4096usize; // 40.96 s at 100 Hz (20.48 full turns -> use exact integer 20 turns = 4000 samples)
        let fs = 100.0;
        let dt = 1.0 / fs;
        let n_turns = 20usize;
        let total_n = ((n_turns as f64 / self.spin_hz) * fs).round() as usize; // 4000 exact integer turns
        let omega_s = 2.0 * PI * self.spin_hz;
        let r = self.disk_radius_m;
        let b = self.baseline_m();
        let g_perp = if self.three_disk_ftg {
            G0 * (2.0_f64 / 3.0).sqrt()
        } else {
            0.0
        };

        // 1. Exact k_2 quadratic rectification test on pure 1ω umbrella gravity (a_k = g_perp * cos(φ_k))
        let mut acc_k2_cos = 0.0;
        for step in 0..total_n {
            let phi0 = omega_s * (step as f64 * dt);
            let mut a = [0.0; 4];
            for (k, ak) in a.iter_mut().enumerate() {
                let phi = phi0 + k as f64 * (PI / 2.0);
                let a_1w = g_perp * phi.sin();
                *ak = a_1w + self.accel_k2_s2_m * a_1w * a_1w;
            }
            let s = (a[0] + a[2]) - (a[1] + a[3]);
            acc_k2_cos += s * (2.0 * phi0).cos();
        }
        let measured_k2_bias_e = (acc_k2_cos / (2.0 * r * total_n as f64)).abs() / EOTVOS;
        let analytic_k2_bias_e = (self.accel_k2_s2_m * g_perp * g_perp / b) / EOTVOS;

        // 2. Exact 3ω heterodyne mixing test: pure linear tone `A cos(3 ω_s t)` along Y with
        //    scale-factor mismatch `ds0 - ds2 = 4 * lin_pair_mismatch` -> exact `A * eps / B`!
        let a_tone = 1.0; // 1 m/s² test tone at 3 f_spin = 1.5 Hz
        let ds_pair = 4.0 * lin_pair_mismatch;
        let s_fac = [1.0 + 0.5 * ds_pair, 1.0, 1.0 - 0.5 * ds_pair, 1.0];
        let mut acc_3w_cos = 0.0;
        for step in 0..total_n {
            let t = step as f64 * dt;
            let phi0 = omega_s * t;
            let a_y = a_tone * (3.0 * omega_s * t).cos();
            let mut a = [0.0; 4];
            for (k, ak) in a.iter_mut().enumerate() {
                let phi = phi0 + k as f64 * (PI / 2.0);
                // t_hat = (-sin phi, cos phi) -> t_hat · (0, a_y) = a_y cos(phi)
                *ak = s_fac[k] * (a_y * phi.cos());
            }
            let s = (a[0] + a[2]) - (a[1] + a[3]);
            acc_3w_cos += s * (2.0 * phi0).cos();
        }
        // Exact integral: (1/T) ∫ (ds_pair * A cos(3ωt) cos(ωt)) cos(2ωt) dt = (ds_pair * A) / 4
        // Divided by 2 R = B: (ds_pair * A) / (4 B) = (lin_pair_mismatch * A) / B!
        let measured_3w_heterodyne_e = (acc_3w_cos / (2.0 * r * total_n as f64)).abs() / EOTVOS;
        let analytic_3w_heterodyne_e = (lin_pair_mismatch * a_tone / b) / EOTVOS;

        // 3. Full colored stochastic recovery of true_gxy_e under USGS + tilt horizontal vibration
        let mut rng = Rng::seeded(seed);
        let ax = synthesize_colored_noise(n, fs, |f| env.effective_horiz_vib_asd_at(f), &mut rng);
        let ay = synthesize_colored_noise(n, fs, |f| env.effective_horiz_vib_asd_at(f), &mut rng);
        let gamma = Matrix3::new(
            0.0,
            true_gxy_e * EOTVOS,
            0.0,
            true_gxy_e * EOTVOS,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        );
        let mut acc_cos = 0.0;
        let mut acc_sin = 0.0;
        for step in 0..total_n {
            let t = step as f64 * dt;
            let phi0 = omega_s * t;
            let a_lin = Vector3::new(ax[step], ay[step], 0.0);
            let mut a = [0.0; 4];
            for (k, ak) in a.iter_mut().enumerate() {
                let phi = phi0 + k as f64 * (PI / 2.0);
                let r_hat = Vector3::new(phi.cos(), phi.sin(), 0.0);
                let t_hat = Vector3::new(-phi.sin(), phi.cos(), 0.0);
                *ak = s_fac[k] * t_hat.dot(&(a_lin + gamma * (r_hat * r)));
            }
            let s = (a[0] + a[2]) - (a[1] + a[3]);
            acc_cos += s * (2.0 * phi0).cos();
            acc_sin += s * (2.0 * phi0).sin();
        }
        let norm = 2.0 * r * total_n as f64;
        RagStochasticDemodReport {
            recovered_gxy_e: (acc_cos / norm) / EOTVOS,
            recovered_half_diff_e: (-acc_sin / norm) / EOTVOS,
            measured_k2_bias_e,
            analytic_k2_bias_e,
            measured_3w_heterodyne_e,
            analytic_3w_heterodyne_e,
        }
    }

    #[must_use]
    pub fn housing_solid(&self) -> Solid {
        let r_in = self.disk_radius_m * 1e3 + 25.0;
        let h_in = 28.0;
        let wall = self.housing_wall_mm;
        Solid::cylinder(r_in + wall, h_in + wall).subtract(Solid::cylinder(r_in, h_in))
    }

    /// Raw (untrimmed!) Monte Carlo machining tolerance ensemble — Diamond D10b derives the online
    /// 1ω Earth-gravity scale-factor trim from first principles instead of multiplying by `trim_factor`.
    fn run_raw_tolerance_mc(&self, samples: usize) -> (ToleranceStats, ToleranceStats, f64) {
        let mut rng = Rng::seeded(0x2A60_F760_0000_0004);
        let mut lin = Vec::with_capacity(samples);
        let mut ang = Vec::with_capacity(samples);
        let mut rad_misalign_sq_sum = 0.0;

        for _ in 0..samples {
            let mut ds = [0.0; 4];
            for item in &mut ds {
                *item = rng.normal() * self.fab.modulus_mismatch_sigma;
            }
            let lin_err = 0.25 * (ds[0] - ds[2]).hypot(ds[1] - ds[3]);
            let ang_err = 0.25 * ((ds[0] + ds[2]) - (ds[1] + ds[3])).abs();
            // Mechanical axis orthogonality on precision ground rotor (~20 µrad after optical alignment)
            let dtheta = (rng.normal() * self.fab.angle_sigma_rad * 0.2).abs();
            lin.push(lin_err);
            ang.push(ang_err);
            rad_misalign_sq_sum += dtheta * dtheta;
        }
        let rms_misalign = (rad_misalign_sq_sum / samples as f64).sqrt();
        (
            ToleranceStats::from_abs_samples(lin),
            ToleranceStats::from_abs_samples(ang),
            rms_misalign,
        )
    }
}

impl GradiometerVariant for RotatingAccelerometer {
    fn id(&self) -> &'static str {
        self.id
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn channel(&self) -> TensorChannel {
        if self.three_disk_ftg {
            TensorChannel::FullTensor
        } else {
            TensorChannel::HorizontalDifferential
        }
    }

    fn build_solid(&self) -> Solid {
        let r_mm = self.disk_radius_m * 1e3;
        let disk = Solid::cylinder(r_mm + 10.0, 4.0);
        let r_bob = (self.proof_mass_kg / self.mass_material.density * 3.0 / (4.0 * PI))
            .cbrt()
            * 1e3;
        let mut assembly = disk;
        for k in 0..4 {
            let phi = k as f64 * (PI / 2.0);
            let pos = Vector3::new(r_mm * phi.cos(), r_mm * phi.sin(), 0.0);
            assembly = assembly.union(Solid::sphere(r_bob).translate(pos));
        }
        assembly.union(self.housing_solid())
    }

    fn evaluate(&self, env: &Environment, dwell_s: f64, mc_samples: usize) -> Scorecard {
        let f0 = self.accel_f0_hz;
        let omega0 = 2.0 * PI * f0;
        let omega_s = 2.0 * PI * self.spin_hz;
        let f_mod = self.carrier_hz();
        let b = self.baseline_m();

        let (raw_lin, _raw_ang, rms_misalign) = self.run_raw_tolerance_mc(mc_samples);
        let rag_phys = self.rag_physics_report(env, dwell_s, raw_lin.p95_mismatch);
        let derived_lin_mis = 1.0 / rag_phys.derived_lin_cmrr;
        let derived_ang_mis = 1.0 / rag_phys.derived_ang_cmrr;
        let q = rag_phys.q_total_silicon;

        let dynamic_1w_mm = if self.three_disk_ftg {
            (0.8165 * G0 / (omega0 * omega0)) * 1e3
        } else {
            0.0
        };
        let sf = 10.0; // closed-loop force-rebalanced silicon hinge operates near null
        let disp_10e_m = (10.0 * EOTVOS * self.disk_radius_m) / (omega0 * omega0);

        // Lock-in demodulated thermal noise at f_mod = 2 f_spin using D10 real Q_total_silicon
        let thermal_e = boxcar_rms(
            |f| {
                linear_thermal_accel_asd(self.proof_mass_kg, f0, q, env.temp_k, f, self.damping)
                    / (b * EOTVOS)
            },
            dwell_s,
            Some(f_mod),
        );

        // D10 first-principles 1550 nm optical homodyne readout at 2ω carrier
        let readout_e = rag_phys.optics_readout_e;
        // D10+D10b exact heterodyne 1ω/3ω linear + D9 tilt-to-horiz seismic mixing (derived CMRR!)
        let linear_vib_e = rag_phys.heterodyne_lin_vib_e;
        let angular_vib_e = boxcar_rms(
            |f| env.angular_accel_asd_at(f) * derived_ang_mis / EOTVOS,
            dwell_s,
            Some(f_mod),
        );

        // RAG-specific excess noise at 2ω: spin-rate jitter + bearing wobble
        let spin_jitter_asd_e =
            (2.0 * omega_s * omega_s * self.spin_jitter_2w_asd * rms_misalign) / EOTVOS;
        let wobble_asd_e = (G0 * self.bearing_wobble_2w_asd * derived_lin_mis / b) / EOTVOS;
        let excess_e = boxcar_rms(|_| spin_jitter_asd_e.hypot(wobble_asd_e), dwell_s, Some(f_mod));

        // Housing self-gravity CTE drift + D10 quadratic k_2 thermal oven drift
        let sg = analyze_housing(
            &self.housing_solid(),
            &self.housing_material,
            self.voxel_mm,
            &Point3::new(self.disk_radius_m * 1e3, 0.0, 0.0),
            &Vector3::x(),
        );
        let sg_drift_e = sg.drift_e(env.delta_temp_k, env.grad_temp_k);
        let thermal_drift_e = sg_drift_e.hypot(rag_phys.k2_thermal_drift_e);
        let centrifugal_e = env.centrifugal_residual_e();

        let noise = NoiseBudget::from_terms(
            thermal_e,
            readout_e,
            linear_vib_e,
            angular_vib_e,
            centrifugal_e,
            thermal_drift_e,
            excess_e,
        );

        let disks = if self.three_disk_ftg { 3.0 } else { 1.0 };
        let mut warnings = Vec::new();
        if dwell_s * self.spin_hz < 2.0 {
            warnings.push(format!("short dwell ({:.1} turns)", dwell_s * self.spin_hz));
        }

        Scorecard {
            variant_id: self.id.to_string(),
            variant_name: self.name.to_string(),
            environment_id: env.id.to_string(),
            dwell_s,
            channel: self.channel(),
            f0_hz: f0,
            q_factor: q,
            baseline_m: b,
            active_mass_kg: disks * 4.0 * self.proof_mass_kg,
            housing_mass_kg: disks * sg.housing_mass_kg + self.auxiliary_swap_mass_kg(),
            static_sag_mm: dynamic_1w_mm,
            stress_safety_factor: sf,
            disp_10e_m,
            linear_cmrr_p95: rag_phys.derived_lin_cmrr,
            angular_cmrr_p95: rag_phys.derived_ang_cmrr,
            self_gravity_e: sg.static_gradient_e,
            min_parasitic_hz: None,
            mode_separation_ratio: None,
            servo: None,
            dissipation: None,
            vacuum_lifetime: None,
            magnetics: None,
            thermal: None,
            optics: None,
            shock: None,
            triaxial: None,
            system_power_w: Some(rag_phys.system_power_w),
            noise,
            warnings,
        }
    }
}
