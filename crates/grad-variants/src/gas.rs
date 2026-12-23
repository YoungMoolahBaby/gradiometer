//! Variation 2: Geometric Anti-Spring (GAS) Vertical Differential Gradiometer
//! (Glasgow Wee-g / Virgo GAS isolator class).
//!
//! Preloaded curved flexures introduce geometric negative stiffness `k_geom` that cancels most of
//! the positive elastic stiffness `k_el`, yielding `k_eff = k_el - k_geom = k_el / η` (softening
//! factor `η > 1`). Achieves low `f_0` (~2-5 Hz) with sub-mm sag while measuring direct `Γ_zz`.
//!
//! Models the three real physical costs of GAS:
//! 1. Structural damping Q dilution: `Q_eff = Q_mat / η` (Cella et al. 2005).
//! 2. Tolerance amplification: `δk_eff / k_eff = η * δ(k_el - k_geom) / k_el`.
//! 3. Vertical 1g thermal `dE/dT` drift (mitigated via Ni-Span-C Elinvar or active thermal/ES trim).

use std::f64::consts::PI;

use cortenforge::cf_design::Solid;
use nalgebra::{Point3, Vector3};
use serde::{Deserialize, Serialize};

use grad_core::environment::Environment;
use grad_core::gravity::{EOTVOS, G0};
use grad_core::materials::{INVAR_36, Material, NI_SPAN_C, TUNGSTEN};
use grad_core::noise::{DampingModel, ReadoutModel, boxcar_rms, linear_thermal_accel_asd};
use grad_core::self_gravity::analyze_housing;
use grad_core::tolerance::{FabricationGrade, Rng, ToleranceStats};
use grad_core::variant::{GradiometerVariant, NoiseBudget, Scorecard, TensorChannel};

/// Design parameters for a Geometric Anti-Spring (GAS) vertical differential pair.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeometricAntiSpring {
    pub id: &'static str,
    pub name: &'static str,
    /// Proof mass per accelerometer, kg.
    pub proof_mass_kg: f64,
    /// Vertical baseline separation, m.
    pub baseline_m: f64,
    /// Bare (uncompressed) elastic natural frequency `f_el`, Hz (sets small static preload sag).
    pub bare_f_el_hz: f64,
    /// Anti-spring softening factor `η = k_el / k_eff > 1` (reduces `f0 = f_el / sqrt(η)`).
    pub softening_eta: f64,
    /// Curved blade length, mm.
    pub blade_length_mm: f64,
    /// Blade width, mm.
    pub blade_width_mm: f64,
    /// Active electrostatic stiffness servo matching factor (trims `η`-amplified `k_eff` mismatch).
    pub es_stiffness_trim: f64,
    pub flexure_material: Material,
    pub mass_material: Material,
    pub housing_material: Material,
    pub damping: DampingModel,
    pub readout: ReadoutModel,
    pub fab: FabricationGrade,
    pub voxel_mm: f64,
}

impl GeometricAntiSpring {
    /// High-tier Ni-Span-C 902 (zero-TC Elinvar) GAS vertical pair with Invar-36 enclosure.
    #[must_use]
    pub fn elinvar_portable() -> Self {
        Self {
            id: "gas_elinvar",
            name: "Geometric Anti-Spring (Ni-Span-C, Direct Γ_zz)",
            proof_mass_kg: 0.050,     // 50 g tungsten masses
            baseline_m: 0.40,         // 400 mm vertical baseline
            bare_f_el_hz: 30.0,       // static working sag only ~0.28 mm!
            softening_eta: 64.0,      // effective f0 = 30 / 8 = 3.75 Hz
            blade_length_mm: 35.0,
            blade_width_mm: 6.0,
            es_stiffness_trim: 1e-4,  // closed-loop electrostatic stiffness servo
            flexure_material: NI_SPAN_C,
            mass_material: TUNGSTEN,
            housing_material: INVAR_36,
            damping: DampingModel::Structural,
            readout: ReadoutModel::OPTICAL_HOMODYNE,
            fab: FabricationGrade::MONOLITHIC_ACTIVE_TRIM,
            voxel_mm: 3.5,
        }
    }

    /// Effective anti-spring resonant frequency `f_0 = f_el / sqrt(η)`, Hz.
    #[must_use]
    pub fn effective_f0_hz(&self) -> f64 {
        self.bare_f_el_hz / self.softening_eta.sqrt()
    }

    /// Effective structural quality factor `Q_eff = Q_mat / η` (Cella et al. 2005 GAS loss theorem).
    #[must_use]
    pub fn effective_q(&self) -> f64 {
        self.flexure_material.q_factor() / self.softening_eta
    }

    /// Static working sag at the compressed preload point (set by `bare_f_el_hz`), mm.
    #[must_use]
    pub fn static_sag_mm(&self) -> f64 {
        let omega_el = 2.0 * PI * self.bare_f_el_hz;
        (G0 / (omega_el * omega_el)) * 1e3
    }

    /// Required blade thickness (mm) for 3 symmetric radial GAS blades (`k_el = 3 E w t³ / L³`).
    #[must_use]
    pub fn blade_thickness_mm(&self) -> f64 {
        let omega_el = 2.0 * PI * self.bare_f_el_hz;
        let k_el = self.proof_mass_kg * omega_el * omega_el;
        let l = self.blade_length_mm * 1e-3;
        let w = self.blade_width_mm * 1e-3;
        (k_el * l.powi(3) / (3.0 * self.flexure_material.youngs_modulus * w)).cbrt() * 1e3
    }

    #[must_use]
    pub fn housing_solid(&self) -> Solid {
        let r_in = 38.0;
        let h_in = 38.0;
        let wall = 3.5;
        Solid::cylinder(r_in + wall, h_in + wall).subtract(Solid::cylinder(r_in, h_in))
    }

    fn run_tolerance_mc(&self, samples: usize) -> (ToleranceStats, ToleranceStats) {
        let mut rng = Rng::seeded(0x6A50_0000_0000_0003);
        let t_mm = self.blade_thickness_mm();
        let l_mm = self.blade_length_mm;
        let w_mm = self.blade_width_mm;
        let r_mass_mm = (self.proof_mass_kg / self.mass_material.density * 3.0 / (4.0 * PI))
            .cbrt()
            * 1e3;

        let mut lin = Vec::with_capacity(samples);
        let mut ang = Vec::with_capacity(samples);

        for _ in 0..samples {
            // Raw fractional shift in k_eff is amplified by η, then pulled in by electrostatic stiffness servo
            let rel_scale = |rng: &mut Rng| -> f64 {
                let dt = (rng.normal() * self.fab.dim_sigma_mm) / t_mm;
                let dl = (rng.normal() * self.fab.dim_sigma_mm) / l_mm;
                let dw = (rng.normal() * self.fab.dim_sigma_mm) / w_mm;
                let de = rng.normal() * self.fab.modulus_mismatch_sigma;
                let dm = 3.0 * (rng.normal() * self.fab.dim_sigma_mm) / r_mass_mm;
                let dk_el = de + dw + 3.0 * dt - 3.0 * dl;
                // Geometric stiffness depends on radial compression tolerance ~dl
                let dk_geom = 2.0 * (rng.normal() * self.fab.dim_sigma_mm) / l_mm;
                let dk_eff = self.softening_eta * (dk_el - dk_geom) * self.es_stiffness_trim;
                1.0 + dm * self.fab.trim_factor - dk_eff
            };
            let s1 = rel_scale(&mut rng);
            let s2 = rel_scale(&mut rng);
            lin.push(((s1 - s2) / (0.5 * (s1 + s2))).abs());
            ang.push(
                (rng.normal() * self.fab.angle_sigma_rad * 2f64.sqrt()).abs()
                    * self.fab.trim_factor,
            );
        }

        (
            ToleranceStats::from_abs_samples(lin),
            ToleranceStats::from_abs_samples(ang),
        )
    }
}

impl GradiometerVariant for GeometricAntiSpring {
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
            * 1e3;
        let top_can = self.housing_solid().translate(Vector3::new(0.0, 0.0, half_b));
        let bot_can = self.housing_solid().translate(Vector3::new(0.0, 0.0, -half_b));
        let top_m = Solid::sphere(r_mass).translate(Vector3::new(0.0, 0.0, half_b));
        let bot_m = Solid::sphere(r_mass).translate(Vector3::new(0.0, 0.0, -half_b));
        let column = Solid::cylinder(10.0, half_b - 41.5);
        top_can.union(bot_can).union(top_m).union(bot_m).union(column)
    }

    fn evaluate(&self, env: &Environment, dwell_s: f64, mc_samples: usize) -> Scorecard {
        let f0 = self.effective_f0_hz();
        let omega0 = 2.0 * PI * f0;
        let q_eff = self.effective_q();
        let sag_mm = self.static_sag_mm();
        let t_mm = self.blade_thickness_mm();

        // Preload bending stress (dominated by static compression + sag ~ 3x sag deflection)
        let max_stress = 3.0
            * self.flexure_material.youngs_modulus
            * (t_mm * 1e-3)
            * (3.0 * sag_mm * 1e-3)
            / (self.blade_length_mm * 1e-3).powi(2);
        let sf = self.flexure_material.design_stress / max_stress.max(1.0);

        let disp_10e_m = (10.0 * EOTVOS * self.baseline_m) / (omega0 * omega0);

        // Thermal floor (using exact Q_eff = Q_mat / η!)
        let thermal_e = boxcar_rms(
            |f| {
                2f64.sqrt()
                    * linear_thermal_accel_asd(
                        self.proof_mass_kg,
                        f0,
                        q_eff,
                        env.temp_k,
                        f,
                        self.damping,
                    )
                    / (self.baseline_m * EOTVOS)
            },
            dwell_s,
            None,
        );

        let readout_e = boxcar_rms(
            |f| {
                2f64.sqrt() * self.readout.equiv_accel_asd(f0, f) / (self.baseline_m * EOTVOS)
            },
            dwell_s,
            None,
        );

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

        let sg = analyze_housing(
            &self.housing_solid(),
            &self.housing_material,
            self.voxel_mm,
            &Point3::origin(),
            &Vector3::x(),
        );
        let sg_drift_e = sg.drift_e(env.delta_temp_k, env.grad_temp_k);

        // Vertical 1g thermal drift: even with Ni-Span-C (~10 ppm/K), static 1g bias is g0/B ~ 2.4e10 E.
        // In a GAS, static position drift from δk_el is Δz = (m g0 / k_el) * (δk_el / k_el) * η?
        // Careful! Exact derivation:
        //   At equilibrium: F_el(z) - F_geom(z) = m g0.
        //   Differentiating w.r.t. T at fixed force: k_eff * (dz/dT) + (∂F_el/∂T) = 0
        //   Since F_el ≈ m g0 + F_geom ~ m g0, ∂F_el/∂T ≈ β_E * m g0
        //   => dz/dT = - β_E * m g0 / k_eff  => equivalent accel = (k_eff/m) * (dz/dT) = - β_E * g0!
        //   (Exact same β_E * g0 as a linear spring — η cancels in equivalent acceleration, while
        //   stiffness-mismatch scale factor drift scales with η * β_E!)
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
        if sf < 2.0 {
            warnings.push(format!("blade stress margin low (SF={sf:.2})"));
        }
        if spring_1g_drift_e > 10.0 {
            warnings.push(format!("vertical 1g dE/dT drift ({spring_1g_drift_e:.1} E)"));
        }

        // Radial 3-blade GAS transverse stiffness is ~bare_f_el_hz * (w / t), well above f0
        let trans_hz = self.bare_f_el_hz * (self.blade_width_mm / t_mm).min(10.0);

        Scorecard {
            variant_id: self.id.to_string(),
            variant_name: self.name.to_string(),
            environment_id: env.id.to_string(),
            dwell_s,
            channel: self.channel(),
            f0_hz: f0,
            q_factor: q_eff,
            baseline_m: self.baseline_m,
            active_mass_kg: 2.0 * self.proof_mass_kg,
            housing_mass_kg: 2.0 * sg.housing_mass_kg,
            static_sag_mm: sag_mm,
            stress_safety_factor: sf,
            disp_10e_m,
            linear_cmrr_p95: lin_tol.cmrr_p95,
            angular_cmrr_p95: ang_tol.cmrr_p95,
            self_gravity_e: sg.static_gradient_e,
            min_parasitic_hz: Some(trans_hz),
            mode_separation_ratio: Some(trans_hz / f0),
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
