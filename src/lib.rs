//! High-tier gravity gradiometer workspace root crate.
//!
//! Re-exports the modular workspace crates:
//! - [`grad_core`]: shared gravity, material, thermal/readout noise, tolerance, and self-gravity core
//! - [`grad_variants`]: 4 pluggable architectures (`linear`, `crossed_bar`, `gas`, `rag`)
//! - [`grad_mission`]: 3D security scenes, detection bounds, full-tensor inversion, Gate 4 optimizer

pub use grad_core::{checks, exact, gravity};
pub use grad_core as core;
pub use grad_mission as mission;
pub use grad_variants as variants;

pub mod plots;
pub mod report;
pub mod study;
