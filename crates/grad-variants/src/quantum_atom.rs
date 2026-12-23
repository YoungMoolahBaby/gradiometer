//! Variation 4 (Layer 4A): Differential Cold-Atom Interferometer Gradiometer (⁸⁷Rb Mach-Zehnder).
//!
//! Reference physics:
//! - Snadden et al., PRL 81, 971 (1998) (first cold-atom gravity gradiometer).
//! - Stray et al., Nature 602, 590 (2022) (portable field-deployed ⁸⁷Rb tunnel/void gradiometer).
//!
//! Key physics:
//! - Differential Mach-Zehnder phase: `Δφ = (N_LMT * k_eff) * (Γ_zz * B) * T²`
//! - Quantum Projection Noise (QPN) per shot: `σ_φ = sqrt(2) / (C * sqrt(N_atoms))`
//! - Zero mechanical springs => zero 1g static sag and zero thermoelastic spring drift;
//!   trade-off is vacuum drop-tube height (`B + 2 g0 T²`), laser/magnetic-shield mass, and
//!   Coriolis coupling (`2 k_eff Ω δv_trans T²`).

use cortenforge::cf_design::Solid;
use nalgebra::{Point3, Vector3};
use serde::{Deserialize, Serialize};

use grad_core::environment::Environment;
use grad_core::gravity::{EOTVOS, G0};
use grad_core::materials::{AL_6061, INVAR_36, Material};
use grad_core::noise::boxcar_rms;
use grad_core::self_gravity::analyze_housing;
use grad_core::variant::{GradiometerVariant, NoiseBudget, Scorecard, TensorChannel};

/// ⁸⁷Rb D2 line effective two-photon Raman wavevector `k_eff = 4π / 780.241 nm`, rad/m.
pub const RB87_K_EFF: f64 = 4.0 * std::f64::consts::PI / 780.241_2e-9;

/// Design parameters for a differential cold-atom interferometer gravity gradiometer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColdAtomQuantum {
    pub id: &'static str,
    pub name: &'static str,
    /// Vertical separation between upper and lower atom clouds, m.
    pub baseline_m: f64,
    /// Free-fall Raman pulse separation time `T`, s (total interrogation = `2 T`).
    pub interrogation_t_s: f64,
    /// Measurement cycle repetition period `T_cyc`, s (includes MOT loading + launch + detection).
    pub cycle_time_s: f64,
    /// Detected atoms per cloud per shot `N_a`.
    pub atoms_per_cloud: f64,
    /// Interferometer fringe contrast `C ∈ (0, 1]`.
    pub contrast: f64,
    /// Large-Momentum-Transfer (LMT) Bragg order (`1` = standard 2-photon Raman).
    pub lmt_order: f64,
    /// Technical fluorescence/detection phase noise floor per shot (rad, in addition to QPN).
    pub tech_phase_noise_rad: f64,
    /// Residual common-mode vibration rejection inverse (finite cloud-velocity/contrast mismatch).
    pub vib_cmrr: f64,
    /// Residual differential transverse launch velocity mismatch `δv_trans`, m/s (Coriolis coupling).
    pub delta_v_trans_m_s: f64,
    /// Residual quadratic Zeeman magnetic-gradient drift (after mu-metal shield + k-reversal), E.
    pub mag_drift_e: f64,
    /// Laser, electronics, vacuum pump & mu-metal rack support mass, kg.
    pub support_mass_kg: f64,
    pub tube_material: Material,
    pub voxel_mm: f64,
}

impl ColdAtomQuantum {
    /// Field-portable ⁸⁷Rb quantum gradiometer (Stray et al. Nature 2022 Birmingham class).
    #[must_use]
    pub fn portable_rb87_field() -> Self {
        Self {
            id: "quantum_rb87",
            name: "Cold-Atom Quantum ⁸⁷Rb (Field Portable, Nature 2022 class)",
            baseline_m: 1.0,
            interrogation_t_s: 0.085, // 85 ms -> 14.2 cm free-fall drop
            cycle_time_s: 0.50,       // 2 Hz shot rate
            atoms_per_cloud: 1.0e6,
            contrast: 0.50,
            lmt_order: 1.0,
            tech_phase_noise_rad: 2.0e-3, // 2 mrad technical phase floor
            vib_cmrr: 1.0e6,              // shared retro-reflection mirror!
            delta_v_trans_m_s: 1.0e-3,    // 1 mm/s launch velocity mismatch
            mag_drift_e: 0.25,            // residual Zeeman drift in field mu-metal shield
            support_mass_kg: 45.0,        // laser bench + ion pump + mu-metal + tripod
            tube_material: AL_6061,
            voxel_mm: 12.0,
        }
    }

    /// Next-gen LMT quantum gradiometer (4ħk Bragg, 10^7 atoms, 120 ms interrogation).
    #[must_use]
    pub fn nextgen_lmt4() -> Self {
        Self {
            id: "quantum_lmt4",
            name: "Cold-Atom Quantum ⁸⁷Rb (Next-Gen 4ħk LMT, Fixed/Van)",
            baseline_m: 1.0,
            interrogation_t_s: 0.120,
            cycle_time_s: 0.50,
            atoms_per_cloud: 1.0e7,
            contrast: 0.70,
            lmt_order: 4.0,
            tech_phase_noise_rad: 5.0e-4,
            vib_cmrr: 3.0e6,
            delta_v_trans_m_s: 3.0e-4,
            mag_drift_e: 0.05,
            support_mass_kg: 65.0,
            tube_material: INVAR_36,
            voxel_mm: 12.0,
        }
    }

    /// Phase scale factor `S_φ = ∂(Δφ)/∂Γ = N_LMT * k_eff * B * T²`, rad / (1/s²).
    #[must_use]
    pub fn phase_scale_factor(&self) -> f64 {
        self.lmt_order * RB87_K_EFF * self.baseline_m * self.interrogation_t_s.powi(2)
    }

    /// Single-shot differential phase noise (QPN + technical detection floor), rad.
    #[must_use]
    pub fn single_shot_phase_noise_rad(&self) -> f64 {
        let qpn = 2f64.sqrt() / (self.contrast * self.atoms_per_cloud.sqrt());
        qpn.hypot(self.tech_phase_noise_rad)
    }

    /// Free-fall drop distance of each cloud during `2 T` interrogation: `2 g0 T²`, m.
    #[must_use]
    pub fn drop_height_m(&self) -> f64 {
        2.0 * G0 * self.interrogation_t_s.powi(2)
    }

    /// Single-shot quantum projection noise gradient floor, Eötvös.
    #[must_use]
    pub fn single_shot_qpn_e(&self) -> f64 {
        let qpn = 2f64.sqrt() / (self.contrast * self.atoms_per_cloud.sqrt());
        (qpn / self.phase_scale_factor()) / EOTVOS
    }

    #[must_use]
    pub fn vacuum_tube_solid(&self) -> Solid {
        let total_h_mm = (self.baseline_m + 2.0 * self.drop_height_m() + 0.15) * 1e3;
        let r_in = 45.0;
        let wall = 4.0;
        Solid::cylinder(r_in + wall, 0.5 * total_h_mm)
            .subtract(Solid::cylinder(r_in, 0.5 * total_h_mm - 5.0))
    }
}

impl GradiometerVariant for ColdAtomQuantum {
    fn id(&self) -> &'static str {
        self.id
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn channel(&self) -> TensorChannel {
        TensorChannel::VerticalZZ
    }

    fn build_solid(&self) -> Solid {
        let tube = self.vacuum_tube_solid();
        let shield = Solid::cylinder(75.0, 0.5 * (self.baseline_m * 1e3 + 250.0))
            .subtract(Solid::cylinder(72.0, 0.5 * (self.baseline_m * 1e3 + 240.0)));
        tube.union(shield)
    }

    fn evaluate(&self, env: &Environment, dwell_s: f64, _mc_samples: usize) -> Scorecard {
        let n_shots = (dwell_s / self.cycle_time_s).max(1.0);
        let scale = self.phase_scale_factor();

        // Fundamental Quantum Projection Noise (plays the role of thermal floor in the scorecard)
        let qpn_e = self.single_shot_qpn_e() / n_shots.sqrt();
        // Technical fluorescence / laser-readout phase noise
        let readout_e = ((self.tech_phase_noise_rad / scale) / EOTVOS) / n_shots.sqrt();

        // Vibration leakage through finite shared-mirror CMRR (Diamond D4 USGS seismic PSD)
        let linear_vib_e = boxcar_rms(
            |f| env.linear_vib_asd_at(f) / (self.vib_cmrr * self.baseline_m * EOTVOS),
            dwell_s,
            None,
        );
        // Coriolis phase error from residual rotation rate δΩ × δv_trans:
        // Δφ_cor = 2 N_LMT k_eff δΩ δv_trans T² => Γ_cor = 2 δΩ δv_trans / B
        let coriolis_e = (2.0 * env.gyro_residual_rad_s * self.delta_v_trans_m_s / self.baseline_m)
            / EOTVOS;
        let angular_vib_e = coriolis_e;

        // Housing vacuum-tube self-gravity CTE drift + residual Zeeman magnetic drift
        let sg = analyze_housing(
            &self.vacuum_tube_solid(),
            &self.tube_material,
            self.voxel_mm,
            &Point3::new(0.0, 0.0, 0.5 * self.baseline_m * 1e3),
            &Vector3::z(),
        );
        let thermal_drift_e = sg
            .drift_e(env.delta_temp_k, env.grad_temp_k)
            .hypot(self.mag_drift_e);
        let centrifugal_e = env.centrifugal_residual_e();

        let noise = NoiseBudget::from_terms(
            qpn_e,
            readout_e,
            linear_vib_e,
            angular_vib_e,
            centrifugal_e,
            thermal_drift_e,
            0.0,
        );

        // Effective "displacement" equivalent of 10 E over free fall: 1/2 * (10E * B) * (2T)²
        let disp_10e_m = 2.0 * (10.0 * EOTVOS * self.baseline_m) * self.interrogation_t_s.powi(2);

        let mut warnings = Vec::new();
        if env.linear_vib_asd > 1e-2 {
            warnings.push("high mobile vib washes out fringes without active mirror isolation".into());
        }

        Scorecard {
            variant_id: self.id.to_string(),
            variant_name: self.name.to_string(),
            environment_id: env.id.to_string(),
            dwell_s,
            channel: self.channel(),
            f0_hz: 1.0 / self.cycle_time_s, // shot cadence
            q_factor: f64::INFINITY,        // free-falling atoms!
            baseline_m: self.baseline_m,
            active_mass_kg: 1.44e-19 * 2.0 * self.atoms_per_cloud, // literal ⁸⁷Rb atom cloud mass!
            housing_mass_kg: sg.housing_mass_kg + self.support_mass_kg,
            static_sag_mm: 0.0, // free fall -> zero spring sag
            stress_safety_factor: f64::INFINITY,
            disp_10e_m,
            linear_cmrr_p95: self.vib_cmrr,
            angular_cmrr_p95: 1.0 / (2.0 * self.delta_v_trans_m_s / self.baseline_m).max(1e-12),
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
            system_power_w: Some(450.0), // portable cold-atom laser/AOM/vacuum/coil controller rack
            noise,
            warnings,
        }
    }
}
