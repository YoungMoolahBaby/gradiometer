//! Variation 5 (Layer 4A): Cryogenic Superconducting Gravity Gradiometer (4.2 K Nb + DC-SQUID).
//!
//! Reference physics:
//! - Moody, Paik & Canavan, Rev. Sci. Instrum. 73, 3957 (2002) (Maryland 3-axis SGG).
//! - Operated at `T = 4.2 K` (liquid He / pulse-tube cryocooler):
//!   - 70x lower thermal energy `k_B T`, Niobium `Q ~ 1e6`, near-zero CTE (`~1e-8 /K`) and `dE/dT`
//!     (`~1e-7 /K`) by the 3rd Law of Thermodynamics!
//!   - Persistent superconducting current loop directly subtracts common-mode linear accel
//!     (`CMRR ~ 1e8`), read out by a DC-SQUID (`~1e-16 m/√Hz`).
//!   - Trade-off: ~65 kg cryostat + cryocooler compressor vibration (~1 kW power, fixed/van only).

use std::f64::consts::PI;

use cortenforge::cf_design::Solid;
use nalgebra::{Point3, Vector3};
use serde::{Deserialize, Serialize};

use grad_core::environment::Environment;
use grad_core::gravity::{EOTVOS, G0};
use grad_core::materials::Material;
use grad_core::noise::{DampingModel, ReadoutModel, boxcar_rms, linear_thermal_accel_asd};
use grad_core::self_gravity::analyze_housing;
use grad_core::variant::{GradiometerVariant, NoiseBudget, Scorecard, TensorChannel};

/// Cryogenic Niobium at 4.2 K (Moody, Paik & Canavan, RSI 2002).
pub const NIOBIUM_4K: Material = Material {
    name: "Superconducting Niobium (4.2 K)",
    density: 8570.0,
    youngs_modulus: 105.0e9,
    poisson: 0.40,
    design_stress: 250e6,
    cte: 1.0e-8,        // 3rd law of thermodynamics: CTE vanishes as T -> 0 (~0.01 ppm/K at 4.2 K)
    tc_modulus: 1.0e-7, // ~0.1 ppm/K at 4.2 K
    loss_angle: 1.0e-6, // Q ~ 1e6 in cryogenic vacuum
    specific_heat: 0.25, // ~0.25 J/(kg·K) at 4.2 K (Debye T^3 law)
    thermal_cond: 10.0,  // ~10 W/(m·K) at 4.2 K
    source: "Moody, Paik & Canavan, Rev. Sci. Instrum. 73, 3957 (2002)",
};

/// DC-SQUID inductive displacement readout at 4.2 K.
pub const DC_SQUID_READOUT: ReadoutModel = ReadoutModel {
    name: "Cryogenic DC-SQUID Inductive Readout",
    white_m_per_rthz: 2.0e-16, // 0.2 am/√Hz (Moody & Paik SGG)
    corner_hz: 0.05,
    flicker_exponent: 0.5,
    source: "Moody, Paik & Canavan, RSI 73, 3957 (2002) (~50 hbar SQUID coupled to Nb mass)",
};

/// Design parameters for a 3-axis 4.2 K Superconducting Gravity Gradiometer (SGG).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuperconductingSgg {
    pub id: &'static str,
    pub name: &'static str,
    /// Mass of each Niobium proof mass (2 per axis x 3 axes), kg.
    pub proof_mass_kg: f64,
    /// Baseline separation, m.
    pub baseline_m: f64,
    /// Differential mode resonant frequency, Hz.
    pub diff_f0_hz: f64,
    /// Operating cryostat temperature, K.
    pub cryo_temp_k: f64,
    /// Persistent-current magnetic circuit linear CMRR.
    pub linear_cmrr: f64,
    /// Angular acceleration CMRR (matched superconducting balance).
    pub angular_cmrr: f64,
    /// Cryostat & cryocooler mass (dewar, shields, pulse-tube head), kg.
    pub cryostat_mass_kg: f64,
    /// Residual cryocooler compressor vibration ASD at sensor stage, `(m/s²) / sqrt(Hz)`.
    pub cryocooler_vib_asd: f64,
    pub voxel_mm: f64,
}

impl SuperconductingSgg {
    /// Paik/Moody-class 4.2 K 3-Axis Full-Tensor Superconducting Gravity Gradiometer (benchmark).
    #[must_use]
    pub fn paik_4k_full_tensor() -> Self {
        Self {
            id: "sgg_4k_squid",
            name: "Superconducting SGG (4.2 K Nb + DC-SQUID, 3-Axis FT)",
            proof_mass_kg: 0.50,     // 500 g Nb proof masses
            baseline_m: 0.25,        // compact 250 mm baseline fits inside He dewar
            diff_f0_hz: 8.0,         // persistent-current levitated & softened differential mode
            cryo_temp_k: 4.2,
            linear_cmrr: 1.0e8,      // persistent superconducting flux balance
            angular_cmrr: 1.0e7,
            cryostat_mass_kg: 65.0,  // liquid-He / pulse-tube dewar + electronics
            cryocooler_vib_asd: 1.0e-4,
            voxel_mm: 5.0,
        }
    }

    #[must_use]
    pub fn dewar_shell_solid(&self) -> Solid {
        let r_in = 155.0;
        let h_in = 155.0;
        let wall = 4.0;
        Solid::cylinder(r_in + wall, h_in + wall).subtract(Solid::cylinder(r_in, h_in))
    }
}

impl GradiometerVariant for SuperconductingSgg {
    fn id(&self) -> &'static str {
        self.id
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn channel(&self) -> TensorChannel {
        TensorChannel::FullTensor
    }

    fn build_solid(&self) -> Solid {
        let half_b = self.baseline_m * 500.0;
        let m1 = Solid::cylinder(24.0, 20.0).translate(Vector3::new(0.0, 0.0, half_b));
        let m2 = Solid::cylinder(24.0, 20.0).translate(Vector3::new(0.0, 0.0, -half_b));
        self.dewar_shell_solid().union(m1).union(m2)
    }

    fn evaluate(&self, env: &Environment, dwell_s: f64, _mc_samples: usize) -> Scorecard {
        let omega0 = 2.0 * PI * self.diff_f0_hz;
        let q = NIOBIUM_4K.q_factor();

        // Cryogenic 4.2 K thermal floor (70x lower k_B T!)
        let thermal_e = boxcar_rms(
            |f| {
                2f64.sqrt()
                    * linear_thermal_accel_asd(
                        self.proof_mass_kg,
                        self.diff_f0_hz,
                        q,
                        self.cryo_temp_k,
                        f,
                        DampingModel::Structural,
                    )
                    / (self.baseline_m * EOTVOS)
            },
            dwell_s,
            None,
        );

        // DC-SQUID readout floor
        let readout_e = boxcar_rms(
            |f| {
                2f64.sqrt() * DC_SQUID_READOUT.equiv_accel_asd(self.diff_f0_hz, f)
                    / (self.baseline_m * EOTVOS)
            },
            dwell_s,
            None,
        );

        // Linear vibration includes USGS+tilt effective horizontal seismic PSD AND internal cryocooler vib
        let linear_vib_e = boxcar_rms(
            |f| {
                env.effective_horiz_vib_asd_at(f)
                    .hypot(self.cryocooler_vib_asd)
                    / (self.linear_cmrr * self.baseline_m * EOTVOS)
            },
            dwell_s,
            None,
        );
        let angular_vib_e = boxcar_rms(
            |f| env.angular_accel_asd_at(f) / (self.angular_cmrr * EOTVOS),
            dwell_s,
            None,
        );

        // Inside 4.2 K He bath, thermal fluctuations are ~10 µK (1000x quieter than room-temp!)
        let cryo_dt = env.delta_temp_k * 1e-3;
        let cryo_grad_t = env.grad_temp_k * 1e-3;
        let sg = analyze_housing(
            &self.dewar_shell_solid(),
            &NIOBIUM_4K,
            self.voxel_mm,
            &Point3::origin(),
            &Vector3::x(),
        );
        let sg_drift_e = sg.drift_e(cryo_dt, cryo_grad_t);
        let beta_k = NIOBIUM_4K.tc_modulus + NIOBIUM_4K.cte;
        let spring_drift_e = (G0 / (self.baseline_m * EOTVOS)) * beta_k * cryo_grad_t;
        let thermal_drift_e = sg_drift_e.hypot(spring_drift_e);
        let centrifugal_e = env.centrifugal_residual_e();

        let noise = NoiseBudget::from_terms(
            thermal_e,
            readout_e,
            linear_vib_e,
            angular_vib_e,
            centrifugal_e,
            thermal_drift_e,
            0.0,
        );

        let disp_10e_m = (10.0 * EOTVOS * self.baseline_m) / (omega0 * omega0);

        Scorecard {
            variant_id: self.id.to_string(),
            variant_name: self.name.to_string(),
            environment_id: env.id.to_string(),
            dwell_s,
            channel: self.channel(),
            f0_hz: self.diff_f0_hz,
            q_factor: q,
            baseline_m: self.baseline_m,
            active_mass_kg: 6.0 * self.proof_mass_kg,
            housing_mass_kg: self.cryostat_mass_kg,
            static_sag_mm: 0.0, // magnetically levitated on persistent supercurrent!
            stress_safety_factor: 15.0,
            disp_10e_m,
            linear_cmrr_p95: self.linear_cmrr,
            angular_cmrr_p95: self.angular_cmrr,
            self_gravity_e: sg.static_gradient_e,
            min_parasitic_hz: Some(120.0),
            mode_separation_ratio: Some(15.0),
            servo: None,
            dissipation: None,
            vacuum_lifetime: None,
            magnetics: None,
            thermal: None,
            optics: None,
            shock: None,
            triaxial: None,
            system_power_w: Some(1200.0), // 4.2 K pulse-tube cryocooler compressor + SQUID readout
            noise,
            warnings: vec!["cryogenic 4.2 K He / pulse-tube (~65 kg, ~1 kW, non-backpackable)".into()],
        }
    }
}
