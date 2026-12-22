//! Instrument self-gravity and thermal-expansion (CTE) drift (Gate 3).
//!
//! Uses CortenForge `Solid` -> `Lumps` to compute:
//! 1. Static self-gravity gradient `Γ_self` at sensing points (Eötvös).
//! 2. Uniform temperature drift `∂Γ/∂T = -3 α Γ_self` (exact constant-mass scaling law).
//! 3. Asymmetric temperature-gradient drift when one side of the enclosure is warmer by `ΔT_grad`
//!    (constant-mass thermal strain field on every voxel of the housing).

use cortenforge::cf_design::Solid;
use nalgebra::{Matrix3, Point3, Vector3};
use serde::{Deserialize, Serialize};

use crate::gravity::{EOTVOS, Lumps, Pull};
use crate::materials::Material;

/// Self-gravity and thermal-drift characterization of an instrument enclosure/structure.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SelfGravityReport {
    /// Housing/structure mass, kg.
    pub housing_mass_kg: f64,
    /// Static self-gravity vertical/dominant gradient magnitude at the sensor, Eötvös.
    pub static_gradient_e: f64,
    /// Uniform-temperature drift rate `|∂Γ/∂T|`, Eötvös / K.
    pub uniform_drift_e_per_k: f64,
    /// Asymmetric temperature-gradient drift rate `|∂Γ/∂(ΔT_grad)|`, Eötvös / K.
    pub gradient_drift_e_per_k: f64,
}

impl SelfGravityReport {
    /// Total self-gravity drift (Eötvös) for a given uniform `delta_temp_k` and asymmetric
    /// `grad_temp_k` across the enclosure.
    #[must_use]
    pub fn drift_e(&self, delta_temp_k: f64, grad_temp_k: f64) -> f64 {
        (self.uniform_drift_e_per_k * delta_temp_k).hypot(self.gradient_drift_e_per_k * grad_temp_k)
    }
}

/// Evaluate self-gravity and CTE thermal drift of `housing` at sensor location `sensor_mm`.
///
/// `axis` is the direction along which an asymmetric thermal gradient `ΔT_grad` spans the housing
/// from its min to max extent (e.g., `+X` for solar heating on one side).
#[must_use]
pub fn analyze_housing(
    housing: &Solid,
    material: &Material,
    cell_mm: f64,
    sensor_mm: &Point3<f64>,
    grad_axis: &Vector3<f64>,
) -> SelfGravityReport {
    let lumps = Lumps::new(housing, material.density, cell_mm);
    analyze_lumps(&lumps, material.cte, sensor_mm, grad_axis)
}

/// Same as [`analyze_housing`], operating on pre-voxelized `Lumps`.
#[must_use]
pub fn analyze_lumps(
    lumps: &Lumps,
    cte: f64,
    sensor_mm: &Point3<f64>,
    grad_axis: &Vector3<f64>,
) -> SelfGravityReport {
    let base = lumps.pull(sensor_mm);
    let static_gradient_e = base.eotvos().norm();

    // Exact uniform isotropic constant-mass expansion theorem: r -> (1 + α ΔT) r => Γ -> (1 + α ΔT)^(-3) Γ.
    let uniform_drift_e_per_k = 3.0 * cte * static_gradient_e;

    // Asymmetric thermal gradient: linear temperature profile T(u) = T0 + (ΔT_grad / span) * (u - u_mid)
    // along `axis_unit`. Local thermal displacement of a material element at `r` relative to `sensor_mm`:
    //   δr = α * ∫ T(s) ds ≈ α * (ΔT_grad / span) * (u^2 / 2) along axis, plus transverse expansion
    //   δr_perp = α * T(u) * r_perp.
    // Computed by central difference at ±1 K (exact linear derivative at constant voxel mass).
    let axis = grad_axis.normalize();
    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for (at, _) in &lumps.lumps {
        let u = (at - sensor_mm).dot(&axis);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
    }
    let span = (u_max - u_min).max(1.0);

    let shifted_pull = |dt_grad: f64| -> Pull {
        let perturbed = Lumps {
            cell: lumps.cell,
            lumps: lumps
                .lumps
                .iter()
                .map(|(at, m)| {
                    let rel = at - sensor_mm;
                    let u = rel.dot(&axis);
                    let r_perp = rel - axis * u;
                    let local_dt = dt_grad * (u / span);
                    // Integrating linear strain α * (dt_grad/span) * s from 0 to u gives 0.5 * α * local_dt * u
                    let du = 0.5 * cte * local_dt * u;
                    let dr_perp = r_perp * (cte * local_dt);
                    (sensor_mm + rel + axis * du + dr_perp, *m)
                })
                .collect(),
        };
        perturbed.pull(sensor_mm)
    };

    // Use a 10 K finite-difference step for clean floating-point accuracy (linearity holds to ~1e-8)
    let dt = 10.0;
    let d_gamma: Matrix3<f64> = (shifted_pull(dt).gamma - shifted_pull(-dt).gamma) / (2.0 * dt);
    let gradient_drift_e_per_k = d_gamma.norm() / EOTVOS;

    SelfGravityReport {
        housing_mass_kg: lumps.mass(),
        static_gradient_e,
        uniform_drift_e_per_k,
        gradient_drift_e_per_k,
    }
}

/// Uniformly scale every lump's position around `origin_mm` by `scale` at constant mass,
/// used to verify the exact `-3 α Γ` scaling theorem numerically.
#[must_use]
pub fn scale_lumps_constant_mass(lumps: &Lumps, origin_mm: &Point3<f64>, scale: f64) -> Lumps {
    Lumps {
        cell: lumps.cell * scale,
        lumps: lumps
            .lumps
            .iter()
            .map(|(at, m)| (origin_mm + (at - origin_mm) * scale, *m))
            .collect(),
    }
}
