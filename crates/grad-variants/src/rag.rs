//! Variation 3: Rotating Accelerometer Gradiometer (RAG / Lockheed-Bell FTG class).
//!
//! Four matched tangential accelerometers sit at 90° intervals on a disk of radius `R` spinning
//! at `f_spin` (carrier `f_mod = 2 f_spin`). Combining `S(t) = (a_0 + a_2) - (a_1 + a_3)` yields:
//!
//!   `S(t) = 4 R [ -½ (Γ_xx - Γ_yy) sin(2 ω_s t) + Γ_xy cos(2 ω_s t) ]`
//!
//! while cancelling DC bias drift, linear acceleration, and disk angular acceleration!
//! Explicitly models the real RAG bottlenecks: 2ω spin-rate jitter + bearing wobble coupling.

use std::f64::consts::PI;

use cortenforge::cf_design::Solid;
use nalgebra::{Matrix3, Point3, Vector3};
use serde::{Deserialize, Serialize};

use grad_core::environment::Environment;
use grad_core::gravity::{EOTVOS, G0};
use grad_core::materials::{INVAR_36, Material, SILICON, TUNGSTEN};
use grad_core::noise::{DampingModel, ReadoutModel, boxcar_rms, linear_thermal_accel_asd};
use grad_core::self_gravity::analyze_housing;
use grad_core::tolerance::{FabricationGrade, Rng, ToleranceStats};
use grad_core::variant::{GradiometerVariant, NoiseBudget, Scorecard, TensorChannel};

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
    /// Disk spin rate `f_spin`, Hz (signal modulated at `2 f_spin`).
    pub spin_hz: f64,
    /// 3 canted disks (umbrella FTG) for full 5-component tensor vs 1 horizontal disk.
    pub three_disk_ftg: bool,
    /// Spin-rate fractional jitter ASD right at `2 f_spin`, `1 / sqrt(Hz)` (motor/encoder control).
    pub spin_jitter_2w_asd: f64,
    /// Bearing radial-tilt wobble ASD right at `2 f_spin`, `rad / sqrt(Hz)` (air/magnetic bearing).
    pub bearing_wobble_2w_asd: f64,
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
            proof_mass_kg: 0.050,     // 50 g tungsten masses (horizontal tangential axis -> 0 vertical 1g sag!)
            disk_radius_m: 0.15,      // 300 mm diameter disk (baseline B = 0.30 m)
            accel_f0_hz: 25.0,        // well above 2*f_spin = 1 Hz; tangential axis has no 1g load
            spin_hz: 0.5,             // 30 RPM -> 1.0 Hz lock-in carrier!
            three_disk_ftg: true,
            spin_jitter_2w_asd: 1.0e-7,    // high-inertia rotor + optical encoder PLL
            bearing_wobble_2w_asd: 5.0e-8, // ~0.01 arcsec/√Hz precision air/magnetic spindle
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
        // S(t) = 4 R [ Γ_xy cos(2φ) - 0.5*(Γ_xx - Γ_yy) sin(2φ) ]
        // Average of S(t) * cos(2φ) = 2 R Γ_xy; average of S(t) * sin(2φ) = -R (Γ_xx - Γ_yy)
        let norm = 2.0 * r * total_n as f64;
        let gamma_xy_hat = acc_cos / norm;
        let half_diff_hat = -acc_sin / norm;
        (gamma_xy_hat, half_diff_hat)
    }

    #[must_use]
    pub fn housing_solid(&self) -> Solid {
        let r_in = self.disk_radius_m * 1e3 + 25.0;
        let h_in = 35.0;
        let wall = 4.0;
        Solid::cylinder(r_in + wall, h_in + wall).subtract(Solid::cylinder(r_in, h_in))
    }

    fn run_tolerance_mc(&self, samples: usize) -> (ToleranceStats, ToleranceStats, f64) {
        let mut rng = Rng::seeded(0x2A60_F760_0000_0004);
        let mut lin = Vec::with_capacity(samples);
        let mut ang = Vec::with_capacity(samples);
        let mut rad_misalign_sq_sum = 0.0;

        for _ in 0..samples {
            // 4 accelerometers with scale-factor errors s_k = 1 + δs_k
            let mut ds = [0.0; 4];
            for item in &mut ds {
                *item = rng.normal() * self.fab.modulus_mismatch_sigma * self.fab.trim_factor;
            }
            // Linear accel leaks as |(δs0 - δs2)| / 4 and |(δs1 - δs3)| / 4 (at 1ω; attenuated by
            // lock-in to sidebands; keep conservative pair mismatch for 2ω vib band).
            let lin_err = 0.25 * (ds[0] - ds[2]).hypot(ds[1] - ds[3]);
            // Angular accel leaks as |(δs0 + δs2) - (δs1 + δs3)| / 4
            let ang_err = 0.25 * ((ds[0] + ds[2]) - (ds[1] + ds[3])).abs();
            // Radial-to-tangential misalignment angle couples spin-rate centrifugal jitter into tangential axis
            let dtheta = (rng.normal() * self.fab.angle_sigma_rad * self.fab.trim_factor).abs();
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
        let disk = Solid::cylinder(r_mm + 12.0, 6.0);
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
        let q = self.flexure_material.q_factor();
        let b = self.baseline_m();

        // Tangential axis feels ZERO 1g vertical sag (centrifugal radial load is carried by stiff radial support).
        // On a 3-disk canted umbrella (tilt ~54.7 deg), tangential axis sees 1g sin(54.7°) cos(ω_s t) at 1ω_s:
        // dynamic amplitude = g0 * 0.816 / ω0² (held at null by closed-loop force rebalance).
        let dynamic_1w_mm = if self.three_disk_ftg {
            (0.816 * G0 / (omega0 * omega0)) * 1e3
        } else {
            0.0
        };
        let sf = 10.0; // force-rebalanced silicon flexure operates near null

        let disp_10e_m = (10.0 * EOTVOS * self.disk_radius_m) / (omega0 * omega0);

        // Lock-in demodulated thermal noise at f_mod = 2 f_spin!
        // For S(t)/(4R), noise ASD = sqrt(4 S_a) / (4 R) = sqrt(S_a) / B.
        // Lock-in demodulation integrates over bandwidth 1/T (boxcar_rms(..., Some(f_mod))).
        let thermal_e = boxcar_rms(
            |f| {
                linear_thermal_accel_asd(self.proof_mass_kg, f0, q, env.temp_k, f, self.damping)
                    / (b * EOTVOS)
            },
            dwell_s,
            Some(f_mod),
        );

        let readout_e = boxcar_rms(
            |f| self.readout.equiv_accel_asd(f0, f) / (b * EOTVOS),
            dwell_s,
            Some(f_mod),
        );

        let (lin_tol, ang_tol, rms_misalign) = self.run_tolerance_mc(mc_samples);
        let linear_vib_e = boxcar_rms(
            |f| env.linear_vib_asd_at(f) * lin_tol.p95_mismatch / (b * EOTVOS),
            dwell_s,
            Some(f_mod),
        );
        let angular_vib_e = boxcar_rms(
            |f| env.angular_accel_asd_at(f) * ang_tol.p95_mismatch / EOTVOS,
            dwell_s,
            Some(f_mod),
        );

        // RAG-specific excess noise right at the 2ω carrier:
        // 1. Spin-rate jitter δΩ(2ω) couples into misaligned radial centrifugal accel: 2 Ω_s² R (δΩ/Ω) δθ / (4R)
        // 2. Bearing tilt wobble δφ(2ω) modulates Earth's 1g horizontally, leaking via lin_tol mismatch
        let spin_jitter_asd_e =
            (2.0 * omega_s * omega_s * self.spin_jitter_2w_asd * rms_misalign) / EOTVOS;
        let wobble_asd_e =
            (G0 * self.bearing_wobble_2w_asd * lin_tol.p95_mismatch / b) / EOTVOS;
        let excess_e = boxcar_rms(
            |_| spin_jitter_asd_e.hypot(wobble_asd_e),
            dwell_s,
            Some(f_mod),
        );

        // Self-gravity of the stationary outer housing: rotates at 2ω in the disk frame!
        // Static housing self-gravity is calibrated out, so only its CTE thermal drift over dwell enters.
        let sg = analyze_housing(
            &self.housing_solid(),
            &self.housing_material,
            self.voxel_mm,
            &Point3::new(self.disk_radius_m * 1e3, 0.0, 0.0),
            &Vector3::x(),
        );
        // Lock-in at 2ω rejects DC spring dE/dT drift! Only housing self-gravity CTE drift remains.
        let thermal_drift_e = sg.drift_e(env.delta_temp_k, env.grad_temp_k);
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
            housing_mass_kg: disks * sg.housing_mass_kg,
            static_sag_mm: dynamic_1w_mm,
            stress_safety_factor: sf,
            disp_10e_m,
            linear_cmrr_p95: lin_tol.cmrr_p95,
            angular_cmrr_p95: ang_tol.cmrr_p95,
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
            system_power_w: Some(85.0), // 3 precision spin motors + optical encoders + oven
            noise,
            warnings,
        }
    }
}
