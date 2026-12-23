//! Variation 1: Monolithic Crossed-Bar / Torsion Scissors Gradiometer (Eötvös / UWA VK-1 class).
//!
//! Two rigid orthogonal dumbbells suspended on a shared central high-Q monolithic flexure ribbon
//! (fused silica or single-crystal silicon). Gravity loads the stiff vertical axis (sub-µm sag),
//! while the soft torsional axis senses horizontal gravity gradients (`Γ_xy` and `(Γ_xx-Γ_yy)/2`)
//! in the scissors (differential) mode—intrinsically rejecting both linear AND angular vibration.
//!
//! Supports single-axis horizontal scissors or a 3-axis triaxial full-tensor stack.

use std::f64::consts::PI;

use cortenforge::cf_design::Solid;
use nalgebra::{Point3, Vector3};
use serde::{Deserialize, Serialize};

use grad_core::dissipation::{
    DissipationReport, VacuumLifetimeReport, VacuumSystemSpec, analyze_crossed_bar_dissipation,
    analyze_vacuum_lifetime,
};
use grad_core::environment::Environment;
use grad_core::flexure::{RibbonSpec, SixDofModalReport, SuspensionTopology, analyze_ribbon_6dof};
use grad_core::gravity::{EOTVOS, G0, MM};
use grad_core::magnetics::{MagneticShieldSpec, MagneticsReport, analyze_crossed_bar_magnetics};
use grad_core::materials::{AL_6061, FUSED_SILICA, INVAR_36, MU_METAL, Material, TUNGSTEN};
use grad_core::noise::{DampingModel, ReadoutModel, boxcar_rms, torsional_thermal_torque_asd};
use grad_core::optics::{OpticalReadoutSpec, OpticsReport, analyze_crossed_bar_optics};
use grad_core::self_gravity::analyze_housing;
use grad_core::servo::{ElectrostaticActuatorSpec, analyze_crossed_bar_servo};
use grad_core::shock::{CagingSpec, ShockAndCagingReport, analyze_shock_and_caging};
use grad_core::thermal::{ThermalEnclosureSpec, ThermalReport, analyze_crossed_bar_thermal};
use grad_core::tolerance::{FabricationGrade, Rng, ToleranceStats};
use grad_core::triaxial::{TriaxialReport, analyze_triaxial_crossed_bar};
use grad_core::variant::{GradiometerVariant, NoiseBudget, Scorecard, TensorChannel};

/// Design parameters for a monolithic crossed-bar scissors gradiometer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossedBarTorsion {
    pub id: &'static str,
    pub name: &'static str,
    /// Full tip-to-tip bar length `L`, m (each tungsten end-mass sits at `±L/2`).
    pub bar_length_m: f64,
    /// Mass of EACH end-bob (4 end-bobs per crossed pair), kg.
    pub end_mass_kg: f64,
    /// Monolithic flexure ribbon height (length along torsion axis), mm.
    pub ribbon_height_mm: f64,
    /// Monolithic flexure ribbon width, mm.
    pub ribbon_width_mm: f64,
    /// Monolithic flexure ribbon thickness, mm.
    pub ribbon_thickness_mm: f64,
    /// Suspension topology (dual-sided preloaded taut-band enables true 3-axis Full Tensor).
    pub topology: SuspensionTopology,
    /// True = 3 orthogonal crossed-bar pairs for full 5-component tensor; false = 1 horizontal pair.
    pub full_tensor_3axis: bool,
    /// Residual platform tilt from true vertical (after bubble/electronic leveling), rad.
    pub level_tilt_rad: f64,
    /// Ambient static background gradient bias (e.g. terrain/building ~100 E) for stiffness-drift term.
    pub ambient_bias_e: f64,
    pub flexure_material: Material,
    pub mass_material: Material,
    pub housing_material: Material,
    pub damping: DampingModel,
    pub readout: ReadoutModel,
    pub fab: FabricationGrade,
    /// First-principles electrostatic force-rebalance & stiffness-trim actuator spec (Layer 2B).
    pub actuator: ElectrostaticActuatorSpec,
    /// Sealed vacuum chamber pressure, Pa (e.g. `1e-4 Pa` = `7.5e-7 Torr` via passive NEG getter).
    pub chamber_pressure_pa: f64,
    /// Sealed UHV outgassing & passive SAES NEG getter specification (Diamond D9).
    pub vacuum_system: VacuumSystemSpec,
    /// Multi-shell Mu-Metal magnetic shielding & Invar degaussing specification (Diamond D2).
    pub magnetic_shield: MagneticShieldSpec,
    /// First-principles optical homodyne/FP readout specification (Diamond D5).
    pub optical_readout: OpticalReadoutSpec,
    /// Multi-shell radiative + conductive thermal enclosure specification (Diamond D5).
    pub thermal_enclosure: ThermalEnclosureSpec,
    /// Invar-36 vacuum chamber wall thickness, mm (2.5 mm portable = >100x buckling SF; 4.0 mm portal).
    pub chamber_wall_mm: f64,
    /// 30g transport shock & 3-point kinematic caging clamp specification (Diamond D6).
    pub caging: CagingSpec,
    pub voxel_mm: f64,
}

impl CrossedBarTorsion {
    /// High-tier portable room-temp 3-axis Full-Tensor Monolithic Fused-Silica Crossed-Bar.
    #[must_use]
    pub fn portable_fused_silica() -> Self {
        Self {
            id: "crossed_bar_ft",
            name: "Crossed-Bar Torsion (Fused Silica, 3-Axis FT)",
            bar_length_m: 0.24,      // 240 mm bars fit cleanly in a ~300 mm portable head
            end_mass_kg: 0.050,      // 50 g tungsten end-bobs (100 g/bar, 200 g/pair)
            ribbon_height_mm: 22.0,  // wide monolithic fused-silica taut-band (edge-wise 1g SF >= 3!)
            ribbon_width_mm: 9.5,
            ribbon_thickness_mm: 0.055, // 55 µm fused-silica ribbon
            topology: SuspensionTopology::TautBand {
                preload_n: 3.0,          // > M g0 (~1.1 N) so all 3 orthogonal axes stay taut!
                hub_half_height_mm: 12.0,
            },
            full_tensor_3axis: true,
            level_tilt_rad: 1.0e-5,  // ~2 arcsec electronic tiltmeter leveling
            ambient_bias_e: 100.0,
            flexure_material: FUSED_SILICA,
            mass_material: TUNGSTEN,
            housing_material: INVAR_36,
            damping: DampingModel::Structural,
            readout: ReadoutModel::OPTICAL_HOMODYNE,
            fab: FabricationGrade::MONOLITHIC_ACTIVE_TRIM,
            actuator: ElectrostaticActuatorSpec::PRECISION_GOLD_WIDE_GAP,
            chamber_pressure_pa: 1.0e-4, // 7.5e-7 Torr sealed ConFlat + passive SAES NEG getter
            vacuum_system: VacuumSystemSpec::CLEAN_ALL_METAL_NEG,
            magnetic_shield: MagneticShieldSpec::DUAL_MUMETAL_DEGAUSSED,
            optical_readout: OpticalReadoutSpec::COMPACT_HOMODYNE_1550NM,
            thermal_enclosure: ThermalEnclosureSpec::FIELD_PORTABLE_VACUUM_GOLD,
            chamber_wall_mm: 2.5,
            caging: CagingSpec::MIL_30G_KINEMATIC_PEEK,
            voxel_mm: 4.0,
        }
    }

    /// Fixed-portal heavy-class Crossed-Bar (longer 0.5 m bar, 250 g tungsten bobs -> ultra-low floor).
    #[must_use]
    pub fn portal_heavy() -> Self {
        Self {
            id: "crossed_bar_portal",
            name: "Crossed-Bar Torsion (Portal Heavy 0.5 m, 3-Axis FT)",
            bar_length_m: 0.50,
            end_mass_kg: 0.250,
            ribbon_height_mm: 40.0,
            ribbon_width_mm: 5.0,
            ribbon_thickness_mm: 0.140,
            topology: SuspensionTopology::TautBand {
                preload_n: 10.0,
                hub_half_height_mm: 18.0,
            },
            full_tensor_3axis: true,
            level_tilt_rad: 5.0e-6,
            ambient_bias_e: 100.0,
            flexure_material: FUSED_SILICA,
            mass_material: TUNGSTEN,
            housing_material: INVAR_36,
            damping: DampingModel::Structural,
            readout: ReadoutModel::OPTICAL_HOMODYNE,
            fab: FabricationGrade::MONOLITHIC_ACTIVE_TRIM,
            actuator: ElectrostaticActuatorSpec::PRECISION_GOLD_WIDE_GAP,
            chamber_pressure_pa: 1.0e-4,
            vacuum_system: VacuumSystemSpec::CLEAN_ALL_METAL_NEG,
            magnetic_shield: MagneticShieldSpec::DUAL_MUMETAL_DEGAUSSED,
            optical_readout: OpticalReadoutSpec::COMPACT_HOMODYNE_1550NM,
            thermal_enclosure: ThermalEnclosureSpec::ACTIVE_OVENIZED_PORTAL,
            chamber_wall_mm: 4.0,
            caging: CagingSpec::MIL_30G_KINEMATIC_PEEK,
            voxel_mm: 6.0,
        }
    }

    /// End-bob sphere radius, mm.
    #[must_use]
    pub fn bob_radius_mm(&self) -> f64 {
        (self.end_mass_kg / self.mass_material.density * 3.0 / (4.0 * PI)).cbrt() * 1e3
    }

    /// Total suspended mass of ONE dumbbell bar (2 end-bobs + lightweight silica cross-beam), kg.
    #[must_use]
    pub fn bar_mass_kg(&self) -> f64 {
        let beam_vol = self.bar_length_m * 0.008 * 0.006; // 8 x 6 mm silica beam
        let beam_mass = beam_vol * self.flexure_material.density;
        2.0 * self.end_mass_kg + beam_mass
    }

    /// Moment of inertia `I_zz` of one dumbbell bar about the central pivot, kg·m².
    #[must_use]
    pub fn bar_inertia_zz(&self) -> f64 {
        let r_arm = 0.5 * self.bar_length_m;
        let r_bob = self.bob_radius_mm() * MM;
        let i_bobs = 2.0 * self.end_mass_kg * (r_arm * r_arm + 0.4 * r_bob * r_bob);
        let beam_mass = self.bar_mass_kg() - 2.0 * self.end_mass_kg;
        let i_beam = beam_mass * self.bar_length_m.powi(2) / 12.0;
        i_bobs + i_beam
    }

    /// Exact gravitational quadrupole factor `I_yy - I_xx` of a bar along X, kg·m².
    #[must_use]
    pub fn quadrupole_moment(&self) -> f64 {
        let r_arm = 0.5 * self.bar_length_m;
        let beam_mass = self.bar_mass_kg() - 2.0 * self.end_mass_kg;
        // For spheres at (±r_arm, 0, 0), their self-inertia 2/5 m r_bob² cancels in I_yy - I_xx!
        2.0 * self.end_mass_kg * r_arm * r_arm + beam_mass * self.bar_length_m.powi(2) / 12.0
    }

    /// Principal moments of inertia `[I_xx, I_yy, I_zz]` of one bar (along X) about its COM, kg·m².
    #[must_use]
    pub fn principal_inertias(&self) -> [f64; 3] {
        let r_arm = 0.5 * self.bar_length_m;
        let r_bob = self.bob_radius_mm() * MM;
        let beam_mass = self.bar_mass_kg() - 2.0 * self.end_mass_kg;
        let i_bob_self = 2.0 * self.end_mass_kg * (0.4 * r_bob * r_bob);
        let i_xx = i_bob_self + beam_mass * (0.008f64.powi(2) + 0.006f64.powi(2)) / 12.0;
        let i_yy = i_bob_self
            + 2.0 * self.end_mass_kg * r_arm * r_arm
            + beam_mass * (self.bar_length_m.powi(2) + 0.006f64.powi(2)) / 12.0;
        let i_zz = i_bob_self
            + 2.0 * self.end_mass_kg * r_arm * r_arm
            + beam_mass * (self.bar_length_m.powi(2) + 0.008f64.powi(2)) / 12.0;
        [i_xx, i_yy, i_zz]
    }

    /// Full 6-DOF modal & stiffness analysis (torsion + Vlasov warping + 2 pendulum + 2 rocking + bounce).
    #[must_use]
    pub fn modal_6dof(&self) -> SixDofModalReport {
        let spec = RibbonSpec {
            height_mm: self.ribbon_height_mm,
            width_mm: self.ribbon_width_mm,
            thickness_mm: self.ribbon_thickness_mm,
            topology: self.topology,
        };
        let (_, report) = analyze_ribbon_6dof(
            &spec,
            &self.flexure_material,
            self.bar_mass_kg(),
            self.principal_inertias(),
        );
        report
    }

    /// Torsional spring constant `κ` including Vlasov clamped-end warping restraint and gravity
    /// tension stiffening, N·m/rad.
    #[must_use]
    pub fn torsional_stiffness(&self) -> f64 {
        self.modal_6dof().kappa_total
    }

    /// Torsional resonant frequency `f_0`, Hz.
    #[must_use]
    pub fn resonant_freq_hz(&self) -> f64 {
        self.modal_6dof().f_torsion_hz
    }

    /// Gravitational-dilution Q enhancement (Saulson 1990): lossless gravity tension boosts Q.
    #[must_use]
    pub fn effective_q(&self) -> f64 {
        self.flexure_material.q_factor() * self.modal_6dof().q_dilution
    }

    /// Full Diamond D9 UHV outgassing & sealed passive NEG getter lifetime report.
    #[must_use]
    pub fn vacuum_lifetime_report(&self, required_vacuum_pa: f64) -> VacuumLifetimeReport {
        analyze_vacuum_lifetime(
            &self.vacuum_system,
            self.chamber_inner_radius_mm(),
            required_vacuum_pa,
        )
    }

    /// Full Diamond D1+D9 dissipation analysis (Gretarsson-Harry surface-loss + TED + squeeze-film gas).
    #[must_use]
    pub fn dissipation_at(&self, temp_k: f64, pressure_pa: f64) -> DissipationReport {
        let modal = self.modal_6dof();
        analyze_crossed_bar_dissipation(
            &self.flexure_material,
            self.ribbon_width_mm,
            self.ribbon_thickness_mm,
            modal.warping_factor,
            modal.q_dilution,
            self.bar_length_m,
            self.bob_radius_mm(),
            self.bar_inertia_zz(),
            modal.f_torsion_hz,
            modal.f_soft_lower_hz,
            self.actuator.pad_area_mm2,
            self.actuator.gap_mm,
            pressure_pa,
            temp_k,
        )
    }

    /// Vacuum chamber inner radius (1:1 cylinder), mm.
    #[must_use]
    pub fn chamber_inner_radius_mm(&self) -> f64 {
        self.bar_length_m * 500.0 + self.bob_radius_mm() + 18.0
    }

    /// Magnetic shield spec with shell radii synced to this design's parametric chamber outer radius.
    #[must_use]
    pub fn effective_magnetic_shield(&self) -> MagneticShieldSpec {
        let mut s = self.magnetic_shield;
        if s.layers > 0 {
            let r_out = self.chamber_inner_radius_mm() + self.chamber_wall_mm;
            s.r1_mm = r_out + 6.0;
            s.r2_mm = r_out + 16.0;
        }
        s
    }

    /// Full Diamond D2 electromagnetic analysis against a passing 1,800 kg steel SUV (`500 A·m²` @ `3 m`).
    #[must_use]
    pub fn magnetics_report(&self) -> MagneticsReport {
        let modal = self.modal_6dof();
        let shield = self.effective_magnetic_shield();
        analyze_crossed_bar_magnetics(
            &shield,
            self.bar_length_m,
            self.bob_radius_mm(),
            self.bar_inertia_zz(),
            self.quadrupole_moment(),
            modal.f_torsion_hz,
            500.0,
            3.0,
        )
    }

    /// Full Diamond D6 30g transport shock, caging clamp & vacuum-vessel buckling report.
    #[must_use]
    pub fn shock_report(&self) -> ShockAndCagingReport {
        let preload_n = match self.topology {
            SuspensionTopology::TautBand { preload_n, .. } => preload_n,
            SuspensionTopology::TopHanging { .. } => self.bar_mass_kg() * G0,
        };
        analyze_shock_and_caging(
            &self.caging,
            &self.flexure_material,
            &self.housing_material,
            self.bar_mass_kg(),
            preload_n,
            self.ribbon_height_mm,
            self.ribbon_width_mm,
            self.ribbon_thickness_mm,
            self.actuator.gap_mm,
            self.chamber_inner_radius_mm() + self.chamber_wall_mm,
            self.chamber_wall_mm,
        )
    }

    /// Full Diamond D8 true 3-axis cube-corner mechanics (transverse-1g edge-wise sag & stress,
    /// 6→5 tensor conditioning, and ±0.05° frame misalignment calibration).
    #[must_use]
    pub fn triaxial_report(&self, grad_temp_k: f64) -> TriaxialReport {
        let preload_n = match self.topology {
            SuspensionTopology::TautBand { preload_n, .. } => preload_n,
            SuspensionTopology::TopHanging { .. } => self.bar_mass_kg() * G0,
        };
        analyze_triaxial_crossed_bar(
            &self.flexure_material,
            self.bar_mass_kg(),
            self.quadrupole_moment(),
            preload_n,
            self.ribbon_height_mm,
            self.ribbon_width_mm,
            self.ribbon_thickness_mm,
            self.level_tilt_rad,
            grad_temp_k,
            0.05, // ±0.05° BOM orthogonality spec on 08_triaxial_frame
        )
    }

    /// Full-system auxiliary hardware mass (Diamond D6 SWaP closure) beyond the bare cylinder shells:
    /// flanges/ports, electrode yokes, D2 dual laminated Mu-Metal+Al shields, PEEK caging clamps,
    /// Al-6061 triaxial carrier frame, and compact laser/FPGA/HV servo electronics (`0.75 kg`), kg.
    #[must_use]
    pub fn auxiliary_swap_mass_kg(&self, bare_single_chamber_kg: f64) -> f64 {
        let pairs = if self.full_tensor_3axis { 3.0 } else { 1.0 };
        let shield = self.effective_magnetic_shield();
        // Flanges & viewport bosses (~18% of bare Invar chamber shell)
        let flanges_kg = pairs * 0.18 * bare_single_chamber_kg;
        // 4 electrode yokes per axis (~33 g each)
        let yokes_kg = pairs * 4.0 * 0.033;
        // Dual concentric laminated shields (1 mm Mu-Metal + 1 mm Al support liner per shell)
        let rho_lam = 0.5 * (MU_METAL.density + AL_6061.density);
        let t_lam = (shield.thickness_mm + 1.0) * MM;
        let shields_kg = if shield.layers >= 2 {
            let r1 = shield.r1_mm * MM;
            let r2 = shield.r2_mm * MM;
            let a1 = 6.0 * PI * r1 * r1;
            let a2 = 6.0 * PI * r2 * r2;
            pairs * rho_lam * t_lam * (a1 + a2)
        } else if shield.layers == 1 {
            let r1 = shield.r1_mm * MM;
            pairs * rho_lam * t_lam * (6.0 * PI * r1 * r1)
        } else {
            0.0
        };
        // Kinematic UHV Ti/Macor caging clamp rings (~0.025 kg/axis) + Al-6061 cube-corner frame
        let caging_kg = pairs * 0.025;
        let frame_kg = if self.full_tensor_3axis { 0.88 } else { 0.35 };
        // Compact 1550 nm fiber laser + FPGA/24-bit ADC + HV servo board
        let electronics_kg = 0.75;
        flanges_kg + yokes_kg + shields_kg + caging_kg + frame_kg + electronics_kg
    }

    /// Full Diamond D5 first-principles optical homodyne/FP readout & RP back-action report.
    #[must_use]
    pub fn optics_report(&self, dwell_s: f64) -> OpticsReport {
        let modal = self.modal_6dof();
        analyze_crossed_bar_optics(
            &self.optical_readout,
            self.bar_length_m,
            self.bar_inertia_zz(),
            self.quadrupole_moment(),
            modal.f_torsion_hz,
            dwell_s,
        )
    }

    /// Full Diamond D5 multi-shell radiative + conductive thermal enclosure & laser heating report.
    #[must_use]
    pub fn thermal_report(
        &self,
        env: &Environment,
        dwell_s: f64,
        chamber_mass_kg: f64,
        absorbed_laser_power_w: f64,
    ) -> ThermalReport {
        let r_in_mm = self.chamber_inner_radius_mm();
        analyze_crossed_bar_thermal(
            &self.thermal_enclosure,
            env,
            dwell_s,
            r_in_mm + self.chamber_wall_mm,
            self.chamber_wall_mm,
            chamber_mass_kg,
            &self.housing_material,
            &self.flexure_material,
            &self.mass_material,
            self.bar_length_m,
            self.end_mass_kg,
            self.bob_radius_mm(),
            self.ribbon_height_mm,
            self.ribbon_width_mm,
            self.ribbon_thickness_mm,
            absorbed_laser_power_w,
        )
    }

    /// Axial vertical sag of the suspension ribbon under 1g, mm (stiff axis -> sub-micron!).
    #[must_use]
    pub fn axial_sag_mm(&self) -> f64 {
        self.modal_6dof().axial_sag_mm
    }

    /// Axial tensile safety factor on the suspension ribbon under 1g.
    #[must_use]
    pub fn stress_safety_factor(&self) -> f64 {
        self.modal_6dof().axial_safety_factor
    }

    /// Symmetric Invar-36 cylindrical enclosure around the crossed-bar pair (mm).
    #[must_use]
    pub fn housing_solid(&self) -> Solid {
        let r_in = self.chamber_inner_radius_mm();
        // 1:1 diameter-to-height ratio strongly cancels internal static self-gravity!
        let h_in = r_in;
        let wall = self.chamber_wall_mm;
        Solid::cylinder(r_in + wall, h_in + wall).subtract(Solid::cylinder(r_in, h_in))
    }

    /// CortenForge 3D Solid of ONE dumbbell bar (for torque/inertia verification & CAD export).
    #[must_use]
    pub fn single_bar_solid(&self) -> Solid {
        let r_arm = self.bar_length_m * 500.0;
        let r_bob = self.bob_radius_mm();
        let bob_p = Solid::sphere(r_bob).translate(Vector3::new(r_arm, 0.0, 0.0));
        let bob_m = Solid::sphere(r_bob).translate(Vector3::new(-r_arm, 0.0, 0.0));
        let beam = Solid::cuboid(Vector3::new(r_arm, 4.0, 3.0));
        bob_p.union(bob_m).union(beam)
    }

    /// Raw (untrimmed!) Monte Carlo machining tolerance ensemble — Layer 2B derives the active trim
    /// from first principles instead of multiplying by an assumed constant.
    fn run_raw_tolerance_mc(&self, samples: usize) -> (ToleranceStats, ToleranceStats) {
        let mut rng = Rng::seeded(0xC205_5BA2_0000_0002);
        let r_arm_mm = self.bar_length_m * 500.0;
        let m_bar = self.bar_mass_kg();
        let q_mom = self.quadrupole_moment();
        let t_mm = self.ribbon_thickness_mm;
        let w_mm = self.ribbon_width_mm;
        let h_mm = self.ribbon_height_mm;

        let mut lin_eq_mismatches = Vec::with_capacity(samples);
        let mut ang_mismatches = Vec::with_capacity(samples);

        for _ in 0..samples {
            let dr_cm_m = (rng.normal() * self.fab.dim_sigma_mm * 2f64.sqrt() * MM).abs();
            let eps_lin = (m_bar * dr_cm_m * self.bar_length_m) / q_mom;

            let rel_w2 = |rng: &mut Rng| -> f64 {
                let dt = (rng.normal() * self.fab.dim_sigma_mm) / t_mm;
                let dw = (rng.normal() * self.fab.dim_sigma_mm) / w_mm;
                let dh = (rng.normal() * self.fab.dim_sigma_mm) / h_mm;
                let de = rng.normal() * self.fab.modulus_mismatch_sigma;
                let dl = (rng.normal() * self.fab.dim_sigma_mm) / r_arm_mm;
                let dk = de + dw + 3.0 * dt - dh;
                let di = 2.0 * dl;
                1.0 + dk - di
            };
            let w1 = rel_w2(&mut rng);
            let w2 = rel_w2(&mut rng);
            let eps_ang = 0.5 * ((w1 - w2) / (0.5 * (w1 + w2))).abs();

            lin_eq_mismatches.push(eps_lin);
            ang_mismatches.push(eps_ang);
        }

        (
            ToleranceStats::from_abs_samples(lin_eq_mismatches),
            ToleranceStats::from_abs_samples(ang_mismatches),
        )
    }
}

impl GradiometerVariant for CrossedBarTorsion {
    fn id(&self) -> &'static str {
        self.id
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn channel(&self) -> TensorChannel {
        if self.full_tensor_3axis {
            TensorChannel::FullTensor
        } else {
            TensorChannel::HorizontalDifferential
        }
    }

    fn build_solid(&self) -> Solid {
        let bar_x = self.single_bar_solid();
        let rot90 = nalgebra::UnitQuaternion::from_axis_angle(&Vector3::z_axis(), PI / 2.0);
        let bar_y = self
            .single_bar_solid()
            .rotate(rot90)
            .translate(Vector3::new(0.0, 0.0, 12.0));
        let ribbon = Solid::cuboid(Vector3::new(
            self.ribbon_width_mm * 0.5,
            (self.ribbon_thickness_mm * 0.5).max(0.25), // visible CAD min thickness
            self.ribbon_height_mm * 0.5,
        ));
        bar_x.union(bar_y).union(ribbon).union(self.housing_solid())
    }

    fn evaluate(&self, env: &Environment, dwell_s: f64, mc_samples: usize) -> Scorecard {
        let modal = self.modal_6dof();
        let f0 = modal.f_torsion_hz;
        let omega0 = 2.0 * PI * f0;
        let diss = self.dissipation_at(env.temp_k, self.chamber_pressure_pa);
        let vac_life = self.vacuum_lifetime_report(diss.required_vacuum_pa);
        let mag = self.magnetics_report();
        // Combine real structural + TED + gas + eddy-current losses!
        let q = 1.0 / (1.0 / diss.q_total + 1.0 / mag.q_eddy);
        let izz = self.bar_inertia_zz();
        let q_mom = self.quadrupole_moment();
        let sag_mm = modal.axial_sag_mm;
        let sf = modal.axial_safety_factor;

        // Scissors tip differential displacement for 10 E:
        // Each bar rotates by ± (Q_mom / I_zz) * Γ / ω0²; differential tip motion = L * (Q_mom/I_zz) * Γ / ω0²
        let quad_ratio = q_mom / izz;
        let disp_10e_m = self.bar_length_m * quad_ratio * (10.0 * EOTVOS) / (omega0 * omega0);

        // Thermal floor using Diamond D1 real Q_solid + viscous gas combined damping law!
        let q_solid = 1.0 / (1.0 / diss.q_structural + 1.0 / diss.q_ted_torsion);
        let thermal_e = boxcar_rms(
            |f| {
                let tau_asd = torsional_thermal_torque_asd(
                    izz,
                    f0,
                    q_solid,
                    env.temp_k,
                    f,
                    diss.combined_damping,
                );
                (tau_asd / (2f64.sqrt() * q_mom)) / EOTVOS
            },
            dwell_s,
            None,
        );

        // First-principles Diamond D5 optical readout (shot + laser freq + RIN + electronics)
        let optics = self.optics_report(dwell_s);
        let readout_e = optics.readout_noise_e;

        // Raw untrimmed machining Monte Carlo (Gate 1) -> First-principles Layer 2B electrostatic trim!
        let (raw_lin, raw_ang) = self.run_raw_tolerance_mc(mc_samples);
        let base_1s_e = (thermal_e.hypot(readout_e)) * dwell_s.sqrt();
        let servo = analyze_crossed_bar_servo(
            &self.actuator,
            env,
            dwell_s,
            self.bar_length_m,
            izz,
            q_mom,
            modal.kappa_total,
            f0,
            q,
            modal.min_parasitic_hz,
            raw_ang.p95_mismatch,
            raw_lin.p95_mismatch,
            base_1s_e,
        );

        // Diamond D9: Use effective horizontal acceleration ASD including low-f tilt-to-horiz g0*θ!
        let linear_vib_e = boxcar_rms(
            |f| {
                env.effective_horiz_vib_asd_at(f) * servo.derived_lin_mismatch
                    / (self.bar_length_m * EOTVOS)
            },
            dwell_s,
            None,
        );
        let angular_vib_e = boxcar_rms(
            |f| env.angular_accel_asd_at(f) * servo.derived_ang_mismatch / EOTVOS,
            dwell_s,
            None,
        );

        // Self-gravity + Diamond D5 first-principles multi-shell thermal enclosure + laser drift
        let sg = analyze_housing(
            &self.housing_solid(),
            &self.housing_material,
            self.voxel_mm,
            &Point3::origin(),
            &Vector3::x(),
        );
        let thermal = self.thermal_report(env, dwell_s, sg.housing_mass_kg, optics.absorbed_power_w);
        let eff_grad_temp_k = thermal.chamber_grad_temp_k.hypot(thermal.bar_laser_drift_k);
        let triaxial = if self.full_tensor_3axis {
            Some(self.triaxial_report(eff_grad_temp_k))
        } else {
            None
        };
        let sg_drift_e = sg.drift_e(thermal.chamber_delta_temp_k, thermal.chamber_grad_temp_k);

        // No direct axial 1g wall on torsion axis! Residual thermal drift comes from:
        // 1. Flexure dE/dT acting on static ambient gradient bias (~100 E)
        let beta_k = self.flexure_material.tc_modulus.abs();
        let stiffness_drift_e = self.ambient_bias_e * beta_k * eff_grad_temp_k;
        // 2. Asymmetric bar expansion shifting COM coupled to residual platform tilt * g0
        let dr_th = self.flexure_material.cte * (0.5 * self.bar_length_m) * eff_grad_temp_k;
        let tilt_com_drift_e =
            (self.bar_mass_kg() * G0 * self.level_tilt_rad * dr_th / q_mom) / EOTVOS;
        // 3. Diamond D8: Cube-corner edge-wise transverse 1g dE/dT drift coupled via level tilt
        let trans_1g_drift_e = triaxial.map_or(0.0, |t| t.transverse_1g_drift_e);

        let thermal_drift_e = (sg_drift_e.powi(2)
            + stiffness_drift_e.powi(2)
            + tilt_com_drift_e.powi(2)
            + trans_1g_drift_e.powi(2))
        .sqrt();
        let centrifugal_e = env.centrifugal_residual_e();

        // Layer 2B DAC/patch-potential + Diamond D5 optical radiation-pressure back-action!
        let excess_e = servo.back_action_noise_e.hypot(optics.rp_back_action_e);
        let noise = NoiseBudget::from_terms(
            thermal_e,
            readout_e,
            linear_vib_e,
            angular_vib_e,
            centrifugal_e,
            thermal_drift_e,
            excess_e,
        );

        let pairs = if self.full_tensor_3axis { 3.0 } else { 1.0 };
        let mut warnings = Vec::new();
        if sf < 2.0 {
            warnings.push(format!("ribbon tension margin low (SF={sf:.2})"));
        }
        if f0 < 0.05 {
            warnings.push(format!("ultra-low f0 ({f0:.3} Hz) slow settling"));
        }
        if modal.mode_separation_ratio < 5.0 {
            warnings.push(format!(
                "low parasitic mode separation ({:.1}x, min={:.2} Hz)",
                modal.mode_separation_ratio, modal.min_parasitic_hz
            ));
        }
        if !servo.hardware_feasible {
            warnings.push(format!(
                "servo infeasible (Vb={:.1}V, pullin={:.2}, PM={:.1}deg, GM={:.1}dB)",
                servo.trim_bias_v,
                servo.pull_in_ratio,
                servo.phase_margin_deg,
                servo.parasitic_gain_margin_db
            ));
        }

        let shock = self.shock_report();
        let system_power_w = 8.5 + thermal.active_power_w; // 8.5 W 1550nm laser + FPGA/HV servo + optional TEC
        if !shock.shock_safe {
            warnings.push(format!(
                "shock/caging margin low (caged SF={:.2}, stroke={:.3}mm, buckSF={:.1})",
                shock.caged_safety_factor, shock.caged_stroke_mm, shock.vacuum_buckling_sf
            ));
        }

        if let Some(tr) = triaxial
            && !tr.triaxial_1g_safe
        {
            warnings.push(format!(
                "triaxial 1g margin low (edge sag={:.3}mm, edge SF={:.2})",
                tr.edgewise_sag_mm, tr.edgewise_safety_factor
            ));
        }

        Scorecard {
            variant_id: self.id.to_string(),
            variant_name: self.name.to_string(),
            environment_id: env.id.to_string(),
            dwell_s,
            channel: self.channel(),
            f0_hz: f0,
            q_factor: q,
            baseline_m: self.bar_length_m,
            active_mass_kg: pairs * 2.0 * self.bar_mass_kg(),
            housing_mass_kg: pairs * sg.housing_mass_kg + self.auxiliary_swap_mass_kg(sg.housing_mass_kg),
            static_sag_mm: sag_mm,
            stress_safety_factor: sf,
            disp_10e_m,
            linear_cmrr_p95: servo.derived_lin_cmrr,
            angular_cmrr_p95: servo.derived_ang_cmrr,
            self_gravity_e: sg.static_gradient_e,
            min_parasitic_hz: Some(modal.min_parasitic_hz),
            mode_separation_ratio: Some(modal.mode_separation_ratio),
            servo: Some(servo),
            dissipation: Some(diss),
            vacuum_lifetime: Some(vac_life),
            magnetics: Some(mag),
            thermal: Some(thermal),
            optics: Some(optics),
            shock: Some(shock),
            triaxial,
            system_power_w: Some(system_power_w),
            noise,
            warnings,
        }
    }
}
