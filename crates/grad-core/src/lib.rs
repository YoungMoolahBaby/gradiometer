//! Shared physics core for high-tier gravity gradiometer engineering with CortenForge.
//!
//! Units: positions/shapes in mm (`cf_design`), density in kg/m³, outputs in SI (`m/s²`, `1/s²`),
//! gradients reported in Eötvös (`1 E = 1e-9 / s²`).

pub mod checks;
pub mod dissipation;
pub mod environment;
pub mod exact;
pub mod fem;
pub mod flexure;
pub mod gimbal;
pub mod gravity;
pub mod magnetics;
pub mod materials;
pub mod noise;
pub mod optics;
pub mod seismic;
pub mod self_gravity;
pub mod servo;
pub mod shock;
pub mod thermal;
pub mod tolerance;
pub mod triaxial;
pub mod twin;
pub mod variant;
