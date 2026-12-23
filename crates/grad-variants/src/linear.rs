//! Variation 0: Vertical linear spring-mass accelerometer pair (Step 1 control benchmark).
//!
//! Two proof masses separated vertically by `baseline_m` on guided double-leaf cantilevers,
//! inside a symmetric cylindrical enclosure.

use std::f64::consts::PI;

use cortenforge::cf_design::Solid;
use nalgebra::{Point3, Vector3};
use serde::{Deserialize, Serialize};

use grad_core::environment::Environment;
use grad_core::gravity::{EOTVOS, G0};
use grad_core::materials::{AL_6061, Material, SILICON, TUNGSTEN};
use grad_core::noise::{DampingModel, ReadoutModel, boxcar_rms, linear_thermal_accel_asd};
use grad_core::self_gravity::analyze_housing;
use grad_core::tolerance::{FabricationGrade, Rng, ToleranceStats};
use grad_core::variant::{GradiometerVariant, NoiseBudget, Scorecard, TensorChannel};

/// Design parameters for the baseline vertical linear spring-mass gradiometer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearVertical {
    pub id: &'static str,
    pub name: &'static str,
    /// Each proof mass, kg.
    pub proof_mass_kg: f64,
    /// Vertical separation between mass centres, m.
    pub baseline_m: f64,
    /// Natural frequency of each vertical spring, Hz.
    pub f0_hz: f64,
    /// Guided leaf-spring length, mm (thickness solved from `f0_hz`, width = 10 mm).
    pub flexure_length_mm: f64,
    /// Guided leaf-spring width, mm.
    pub flexure_width_mm: f64,
    pub flexure_material: Material,
    pub mass_material: Material,
    pub housing_material: Material,
    pub damping: DampingModel,
    pub readout: ReadoutModel,
    pub fab: FabricationGrade,
    /// Override Q if `Some`, otherwise uses `flexure_material.q_factor()`.
    pub q_override: Option<f64>,
    /// Voxel cell size for housing self-gravity integration, mm.
    pub voxel_mm: f64,
}

impl LinearVertical {
    /// Original July 2026 study nominal (100 mg, 0.5 m, 1000 Hz, Q = 10,000, Al can).
    #[must_use]
    pub fn study_nominal() -> Self {
        Self {
            id: "linear_1000hz",
            name: "Linear Vertical (Study Baseline 1000 Hz)",
            proof_mass_kg: 100e-6,
            baseline_m: 0.5,
            f0_hz: 1000.0,
            flexure_length_mm: 20.0,
            flexure_width_mm: 4.0,
            flexure_material: SILICON,
            mass_material: TUNGSTEN,
            housing_material: AL_6061,
            damping: DampingModel::Structural,
            readout: ReadoutModel::OPTICAL_HOMODYNE,
            fab: FabricationGrade::WIRE_EDM_TRIMMED,
            q_override: Some(1e4),
            voxel_mm: 3.0,
        }
    }

    /// Softened linear vertical variant (10 Hz, heavier 10 g masses, optical homodyne).
    #[must_use]
    pub fn soft_10hz() -> Self {
        Self {
            id: "linear_10hz",
            name: "Linear Vertical (Softened 10 Hz, 10 g)",
            proof_mass_kg: 10e-3,
            baseline_m: 0.5,
            f0_hz: 10.0,
            flexure_length_mm: 45.0,
            flexure_width_mm: 8.0,
            flexure_material: SILICON,
            mass_material: TUNGSTEN,
            housing_material: AL_6061,
            damping: DampingModel::Structural,
            readout: ReadoutModel::OPTICAL_HOMODYNE,
            fab: FabricationGrade::MONOLITHIC_ACTIVE_TRIM,
            q_override: None,
            voxel_mm: 3.0,
        }
    }

    fn q(&self) -> f64 {
        self.q_override.unwrap_or_else(|| self.flexure_material.q_factor())
    }

    /// Required leaf-spring thickness (mm) for a 2-blade guided cantilever (`k = 2 E w t³ / L³`).
    #[must_use]
    pub fn flexure_thickness_mm(&self) -> f64 {
        let omega0 = 2.0 * PI * self.f0_hz;
        let k = self.proof_mass_kg * omega0 * omega0;
        let l = self.flexure_length_mm * 1e-3;
        let w = self.flexure_width_mm * 1e-3;
        let t_m = (k * l.powi(3) / (2.0 * self.flexure_material.youngs_modulus * w)).cbrt();
        t_m * 1e3
    }

    /// Static 1g sag, mm.
    #[must_use]
    pub fn sag_mm(&self) -> f64 {
        let omega0 = 2.0 * PI * self.f0_hz;
        (G0 / (omega0 * omega0)) * 1e3
    }

    /// Symmetric cylindrical housing around one proof mass (mm).
    #[must_use]
    pub fn housing_solid(&self) -> Solid {
        // Aspect ratio ~1:1 (60 x 60 mm inner cavity) minimizes static self-gravity (Step 1 finding!)
        let r_in = 30.0;
        let h_in = 30.0;
        let wall = 3.0;
        Solid::cylinder(r_in + wall, h_in + wall).subtract(Solid::cylinder(r_in, h_in))
    }

    fn run_tolerance_mc(&self, samples: usize) -> (ToleranceStats, ToleranceStats) {
        let mut rng = Rng::seeded(0x114E_A200_0000_0001);
        let t_mm = self.flexure_thickness_mm();
        let l_mm = self.flexure_length_mm;
        let w_mm = self.flexure_width_mm;
        let r_mass_mm = (self.proof_mass_kg / self.mass_material.density * 3.0 / (4.0 * PI))
            .cbrt()
            * 1e3;

        let mut lin_mismatches = Vec::with_capacity(samples);
        let mut ang_mismatches = Vec::with_capacity(samples);

        for _ in 0..samples {
            // Relative scale factor of each accelerometer: s_i = m_i / k_i
            let rel_scale = |rng: &mut Rng| -> f64 {
                let dt = (rng.normal() * self.fab.dim_sigma_mm) / t_mm;
                let dl = (rng.normal() * self.fab.dim_sigma_mm) / l_mm;
                let dw = (rng.normal() * self.fab.dim_sigma_mm) / w_mm;
                let de = rng.normal() * self.fab.modulus_mismatch_sigma;
                let dm = 3.0 * (rng.normal() * self.fab.dim_sigma_mm) / r_mass_mm;
                let dk = de + dw + 3.0 * dt - 3.0 * dl;
                1.0 + dm - dk
            };
            let s1 = rel_scale(&mut rng);
            let s2 = rel_scale(&mut rng);
            let lin_err = ((s1 - s2) / (0.5 * (s1 + s2))).abs() * self.fab.trim_factor;
            // Angular accel couples via sensitive-axis misalignment angle between the two heads
            let ang_err = (rng.normal() * self.fab.angle_sigma_rad * 2f64.sqrt()).abs()
                * self.fab.trim_factor;
            lin_mismatches.push(lin_err);
            ang_mismatches.push(ang_err);
        }

        (
            ToleranceStats::from_abs_samples(lin_mismatches),
            ToleranceStats::from_abs_samples(ang_mismatches),
        )
    }
}

impl GradiometerVariant for LinearVertical {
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
        let half_b = self.baseline_m * 500.0;
        let r_mass = (self.proof_mass_kg / self.mass_material.density * 3.0 / (4.0 * PI))
            .cbrt()
            .clamp(1.5e-3, 18e-3)
            * 1e3;
        let top_can = self.housing_solid().translate(Vector3::new(0.0, 0.0, half_b));
        let bot_can = self.housing_solid().translate(Vector3::new(0.0, 0.0, -half_b));
        let top_mass = Solid::sphere(r_mass).translate(Vector3::new(0.0, 0.0, half_b));
        let bot_mass = Solid::sphere(r_mass).translate(Vector3::new(0.0, 0.0, -half_b));
        let strut = Solid::cylinder(5.0, half_b - 33.0);
        top_can.union(bot_can).union(top_mass).union(bot_mass).union(strut)
    }

    fn evaluate(&self, env: &Environment, dwell_s: f64, mc_samples: usize) -> Scorecard {
        let omega0 = 2.0 * PI * self.f0_hz;
        let q = self.q();
        let sag_mm = self.sag_mm();
        let t_mm = self.flexure_thickness_mm();

        // Max bending stress in guided leaf flexure under 1g static sag: σ = 3 E t z_sag / L²
        let max_stress = 3.0
            * self.flexure_material.youngs_modulus
            * (t_mm * 1e-3)
            * (sag_mm * 1e-3)
            / (self.flexure_length_mm * 1e-3).powi(2);
        let safety_factor = self.flexure_material.design_stress / max_stress.max(1.0);

        let disp_10e_m = (10.0 * EOTVOS * self.baseline_m) / (omega0 * omega0);

        // Thermal floor (two independent masses => sqrt(2) factor)
        let thermal_e = boxcar_rms(
            |f| {
                2f64.sqrt()
                    * linear_thermal_accel_asd(
                        self.proof_mass_kg,
                        self.f0_hz,
                        q,
                        env.temp_k,
                        f,
                        self.damping,
                    )
                    / (self.baseline_m * EOTVOS)
            },
            dwell_s,
            None,
        );

        // Readout floor (two independent readouts => sqrt(2))
        let readout_e = boxcar_rms(
            |f| {
                2f64.sqrt() * self.readout.equiv_accel_asd(self.f0_hz, f)
                    / (self.baseline_m * EOTVOS)
            },
            dwell_s,
            None,
        );

        // Tolerance Monte Carlo (Gate 1) + Diamond D4 frequency-dependent USGS seismic PSD
        let (lin_tol, ang_tol) = self.run_tolerance_mc(mc_samples);
        let linear_vib_e = boxcar_rms(
            |f| env.linear_vib_asd_at(f) * lin_tol.p95_mismatch / (self.baseline_m * EOTVOS),
            dwell_s,
            None,
        );
        let angular_vib_e = boxcar_rms(
            |f| env.angular_accel_asd_at(f) * 0.5 * ang_tol.p95_mismatch / EOTVOS,
            dwell_s,
            None,
        );

        // Self-gravity + thermal drift (Gate 3)
        let sg = analyze_housing(
            &self.housing_solid(),
            &self.housing_material,
            self.voxel_mm,
            &Point3::origin(),
            &Vector3::x(),
        );
        let sg_drift_e = sg.drift_e(env.delta_temp_k, env.grad_temp_k);

        // Critical vertical-spring 1g thermal drift:
        // Δg_drift = g0 * (β_k * ΔT_grad + ε_lin * β_k * ΔT) -> Γ_drift = Δg_drift / B
        let beta_k = (self.flexure_material.tc_modulus + self.flexure_material.cte).abs();
        let spring_1g_drift_e = (G0 / (self.baseline_m * EOTVOS))
            * (beta_k * env.grad_temp_k).hypot(lin_tol.p95_mismatch * beta_k * env.delta_temp_k);

        let thermal_drift_e = sg_drift_e.hypot(spring_1g_drift_e);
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

        let mut warnings = Vec::new();
        if sag_mm > 2.0 {
            warnings.push(format!("excessive 1g sag ({sag_mm:.2} mm)"));
        }
        if safety_factor < 2.0 {
            warnings.push(format!("low stress margin (SF={safety_factor:.2})"));
        }
        if disp_10e_m < 1e-15 {
            warnings.push(format!("sub-femtometre 10E motion ({disp_10e_m:.1e} m)"));
        }
        if spring_1g_drift_e > 10.0 {
            warnings.push(format!("1g spring dE/dT drift ({spring_1g_drift_e:.1} E)"));
        }

        // Lowest parasitic mode of a double-leaf guided cantilever is transverse bending across width:
        // k_trans / k_vert = (w / t)² => f_trans = f0 * (w / t)
        let trans_hz = self.f0_hz * (self.flexure_width_mm / t_mm);

        Scorecard {
            variant_id: self.id.to_string(),
            variant_name: self.name.to_string(),
            environment_id: env.id.to_string(),
            dwell_s,
            channel: self.channel(),
            f0_hz: self.f0_hz,
            q_factor: q,
            baseline_m: self.baseline_m,
            active_mass_kg: 2.0 * self.proof_mass_kg,
            housing_mass_kg: 2.0 * sg.housing_mass_kg,
            static_sag_mm: sag_mm,
            stress_safety_factor: safety_factor,
            disp_10e_m,
            linear_cmrr_p95: lin_tol.cmrr_p95,
            angular_cmrr_p95: ang_tol.cmrr_p95,
            self_gravity_e: sg.static_gradient_e,
            min_parasitic_hz: Some(trans_hz),
            mode_separation_ratio: Some(trans_hz / self.f0_hz),
            servo: None,
            dissipation: None,
            vacuum_lifetime: None,
            magnetics: None,
            thermal: None,
            optics: None,
            shock: None,
            triaxial: None,
            system_power_w: None,
            noise,
            warnings,
        }
    }
}
