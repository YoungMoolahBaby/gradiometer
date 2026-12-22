//! A gravity gradiometer for finding tunnels and hidden rooms, modelled with CortenForge.
//!
//! Units: shapes and positions in millimetres (as in `cf_design`), density in kg/m³, and
//! everything that comes out in SI: m/s² for gravity, 1/s² for its gradient.

pub mod checks;
pub mod exact;
pub mod gravity;
pub mod study;
