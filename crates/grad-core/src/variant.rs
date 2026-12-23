//! Unified instrument contract (`GradiometerVariant`) and apples-to-apples physics scorecard.

use std::path::Path;

use cortenforge::cf_design::Solid;
use nalgebra::Matrix3;
use serde::{Deserialize, Serialize};

use crate::dissipation::{DissipationReport, VacuumLifetimeReport};
use crate::environment::Environment;
use crate::magnetics::MagneticsReport;
use crate::optics::OpticsReport;
use crate::servo::ServoTrimReport;
use crate::shock::ShockAndCagingReport;
use crate::thermal::ThermalReport;
use crate::triaxial::TriaxialReport;

/// Which component(s) of the gravity gradient tensor `Γ` an architecture senses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorChannel {
    /// Vertical diagonal component `Γ_zz`.
    VerticalZZ,
    /// Horizontal differential/off-diagonal pair (`Γ_xy`, `(Γ_xx - Γ_yy)/2`).
    HorizontalDifferential,
    /// Full 5-independent-component gravity gradient tensor (3-axis stacked or 3-disk FTG).
    FullTensor,
}

impl TensorChannel {
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::VerticalZZ => "Γ_zz",
            Self::HorizontalDifferential => "Γ_xy / ΔΓ_h",
            Self::FullTensor => "Full Tensor (5-comp)",
        }
    }

    /// Effective scalar signal magnitude (in Eötvös) seen by this channel for a 3x3 gradient tensor
    /// `gamma_e` (in Eötvös).
    #[must_use]
    pub fn signal_e(&self, gamma_e: &Matrix3<f64>) -> f64 {
        match self {
            Self::VerticalZZ => gamma_e[(2, 2)].abs(),
            Self::HorizontalDifferential => {
                let d_h = 0.5 * (gamma_e[(0, 0)] - gamma_e[(1, 1)]);
                let g_xy = gamma_e[(0, 1)];
                // Magnitude of the 2D quadrupole invariant (measurable by a pair at 0/90 and ±45 deg,
                // or optimal azimuth alignment of a single crossed bar).
                (d_h * d_h + g_xy * g_xy).sqrt() * 2.0
            }
            Self::FullTensor => {
                // Equivalent single-channel SNR-weighted invariant: `sqrt(sum of 5 independent comps)`
                // Normalized so a pure uniaxial vertical gradient gives `|Γ_zz|`.
                let gzz = gamma_e[(2, 2)];
                let dh = 0.5 * (gamma_e[(0, 0)] - gamma_e[(1, 1)]);
                let gxy = gamma_e[(0, 1)];
                let gxz = gamma_e[(0, 2)];
                let gyz = gamma_e[(1, 2)];
                (gzz * gzz + 2.0 * (dh * dh + gxy * gxy + gxz * gxz + gyz * gyz)).sqrt()
            }
        }
    }
}

/// Breakdown of RMS noise and drift contributors over a measurement dwell, in Eötvös.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct NoiseBudget {
    /// Fundamental mechanical thermal noise (viscous + structural damping), E.
    pub thermal_e: f64,
    /// Displacement readout noise (optical/capacitive white + 1/f), E.
    pub readout_e: f64,
    /// Linear vibration leakage through finite linear CMRR, E.
    pub linear_vib_e: f64,
    /// Angular acceleration leakage through finite angular CMRR, E.
    pub angular_vib_e: f64,
    /// Residual uncompensated centrifugal `Ω²` coupling, E.
    pub centrifugal_e: f64,
    /// Thermal drift (housing self-gravity CTE + flexure `dE/dT` stiffness drift), E.
    pub thermal_drift_e: f64,
    /// Architecture-specific excess noise (e.g. bearing/spin jitter at 2ω for RAG), E.
    pub excess_e: f64,
    /// Root-sum-square total noise floor, E.
    pub total_e: f64,
}

impl NoiseBudget {
    #[must_use]
    pub fn from_terms(
        thermal_e: f64,
        readout_e: f64,
        linear_vib_e: f64,
        angular_vib_e: f64,
        centrifugal_e: f64,
        thermal_drift_e: f64,
        excess_e: f64,
    ) -> Self {
        let total_e = (thermal_e.powi(2)
            + readout_e.powi(2)
            + linear_vib_e.powi(2)
            + angular_vib_e.powi(2)
            + centrifugal_e.powi(2)
            + thermal_drift_e.powi(2)
            + excess_e.powi(2))
        .sqrt();
        Self {
            thermal_e,
            readout_e,
            linear_vib_e,
            angular_vib_e,
            centrifugal_e,
            thermal_drift_e,
            excess_e,
            total_e,
        }
    }

    /// Dominant noise contributor name.
    #[must_use]
    pub fn bottleneck(&self) -> &'static str {
        let pairs = [
            ("thermal", self.thermal_e),
            ("readout", self.readout_e),
            ("lin_vib", self.linear_vib_e),
            ("ang_vib", self.angular_vib_e),
            ("centrif", self.centrifugal_e),
            ("drift", self.thermal_drift_e),
            ("excess", self.excess_e),
        ];
        pairs
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or("none", |(name, _)| name)
    }
}

/// Complete apples-to-apples physics scorecard for a (variant, environment, dwell) tuple.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Scorecard {
    pub variant_id: String,
    pub variant_name: String,
    pub environment_id: String,
    pub dwell_s: f64,
    pub channel: TensorChannel,
    pub f0_hz: f64,
    pub q_factor: f64,
    pub baseline_m: f64,
    pub active_mass_kg: f64,
    pub housing_mass_kg: f64,
    pub static_sag_mm: f64,
    pub stress_safety_factor: f64,
    /// Proof-mass / bar-tip physical displacement caused by a 10 E gradient, m.
    pub disp_10e_m: f64,
    /// 95th-percentile linear common-mode rejection ratio (dimensionless, higher is better).
    pub linear_cmrr_p95: f64,
    /// 95th-percentile angular common-mode rejection ratio (dimensionless, higher is better).
    pub angular_cmrr_p95: f64,
    /// Static housing self-gravity at the sensing point, E.
    pub self_gravity_e: f64,
    /// Lowest parasitic (non-sensing) mechanical mode frequency, Hz (if 6-DOF modal analysis applies).
    pub min_parasitic_hz: Option<f64>,
    /// Mode separation ratio `min_parasitic_hz / f0_hz` (higher = cleaner isolation from parasitic modes).
    pub mode_separation_ratio: Option<f64>,
    /// First-principles electrostatic force-rebalance & trim servo report (Layer 2B).
    pub servo: Option<ServoTrimReport>,
    /// First-principles thermoelastic + free-molecular squeeze-film dissipation report (Diamond D1+D9).
    pub dissipation: Option<DissipationReport>,
    /// First-principles UHV outgassing & passive SAES NEG getter lifetime report (Diamond D9).
    pub vacuum_lifetime: Option<VacuumLifetimeReport>,
    /// First-principles EM shielding, eddy-current Q & steel-vehicle magnetic spoofing (Diamond D2).
    pub magnetics: Option<MagneticsReport>,
    /// First-principles multi-shell thermal enclosure & laser heating report (Diamond D5).
    pub thermal: Option<ThermalReport>,
    /// First-principles optical homodyne/FP readout & radiation-pressure report (Diamond D5).
    pub optics: Option<OpticsReport>,
    /// First-principles 30g transport shock, caging clamp & vacuum-vessel buckling report (Diamond D6).
    pub shock: Option<ShockAndCagingReport>,
    /// True 3-axis cube-corner transverse-1g, tensor-conditioning & misalignment report (Diamond D8).
    pub triaxial: Option<TriaxialReport>,
    /// Total system electrical power budget (laser + servo FPGA/HV + optional active TEC), W (Diamond D6).
    pub system_power_w: Option<f64>,
    /// Noise & drift budget over `dwell_s`, E.
    pub noise: NoiseBudget,
    /// Key design feasibility / warning flags (empty = clean).
    pub warnings: Vec<String>,
}

/// Trait implemented by every mechanical gradiometer variation.
pub trait GradiometerVariant: Sync {
    fn id(&self) -> &'static str;
    fn name(&self) -> &'static str;
    fn channel(&self) -> TensorChannel;

    /// Build the CortenForge 3D parametric `Solid` representing the sensing mechanism + enclosure.
    fn build_solid(&self) -> Solid;

    /// Evaluate the full physics scorecard under `env` for `dwell_s` seconds and `mc_samples`
    /// Monte Carlo tolerance realizations.
    fn evaluate(&self, env: &Environment, dwell_s: f64, mc_samples: usize) -> Scorecard;
}

/// Export any CortenForge `Solid` to an STL file via `cortenforge::mesh::io` for CAD/fabrication.
pub fn export_solid_stl(solid: &Solid, resolution_mm: f64, path: &Path) -> Result<usize, String> {
    let mesh = solid.mesh(resolution_mm);
    let triangles = mesh.geometry.faces.len();
    cortenforge::mesh::io::save_stl(&mesh.geometry, path, true).map_err(|e| format!("{e:?}"))?;
    Ok(triangles)
}
