//! Four gravity gradiometer architectures built on `grad-core` and CortenForge 0.10.0:
//! - [`linear::LinearVertical`]: study baseline vertical spring-mass pair
//! - [`crossed_bar::CrossedBarTorsion`]: monolithic fused-silica crossed-bar torsion scissors
//! - [`gas::GeometricAntiSpring`]: preloaded geometric anti-spring vertical pair
//! - [`rag::RotatingAccelerometer`]: 2ω lock-in rotating accelerometer / 3-disk FTG umbrella

pub mod checks;
pub mod crossed_bar;
pub mod fabrication;
pub mod gas;
pub mod linear;
pub mod quantum_atom;
pub mod rag;
pub mod superconducting;

use grad_core::variant::GradiometerVariant;

/// Standard portfolio of variations across all 6 physical instrument classes.
#[must_use]
pub fn standard_portfolio() -> Vec<Box<dyn GradiometerVariant>> {
    vec![
        Box::new(linear::LinearVertical::study_nominal()),
        Box::new(linear::LinearVertical::soft_10hz()),
        Box::new(gas::GeometricAntiSpring::elinvar_portable()),
        Box::new(crossed_bar::CrossedBarTorsion::portable_fused_silica()),
        Box::new(crossed_bar::CrossedBarTorsion::portal_heavy()),
        Box::new(rag::RotatingAccelerometer::ftg_precision()),
        Box::new(quantum_atom::ColdAtomQuantum::portable_rb87_field()),
        Box::new(quantum_atom::ColdAtomQuantum::nextgen_lmt4()),
        Box::new(superconducting::SuperconductingSgg::paik_4k_full_tensor()),
    ]
}
