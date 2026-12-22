//! The numbers of the study's chapter 1 (CortenForge, docs/studies/gradiometer), worked out
//! again: how strong the signals are, how much the instrument's own heat hides, and how far its
//! masses actually move.

use std::f64::consts::PI;

use crate::exact::ball_mass;
use crate::gravity::{EOTVOS, G};

/// Boltzmann's constant, J/K.
const K_B: f64 = 1.380_649e-23;
/// Room temperature, K, as in the study.
const ROOM: f64 = 293.0;
/// Rock, kg/m³, as in the study.
pub const ROCK: f64 = 2500.0;

/// The gradient straight above or below a compact `mass` (kg) at `r` metres, in Eötvös.
#[must_use]
pub fn signal(mass: f64, r: f64) -> f64 {
    2.0 * G * mass / r.powi(3) / EOTVOS
}

/// Mass of the rock missing from a round void of `radius` metres, kg.
#[must_use]
pub fn void_mass(radius: f64) -> f64 {
    ball_mass(radius * 1e3, ROCK)
}

/// Two masses on springs, a distance apart.
#[derive(Debug, Clone, Copy)]
pub struct Device {
    /// Each mass, kg.
    pub mass: f64,
    /// Quality factor: how long it rings.
    pub q: f64,
    /// Distance between the two, m.
    pub baseline: f64,
    /// Resonance on its spring, Hz.
    pub f0: f64,
}

/// The study's middle device.
pub const NOMINAL: Device = Device {
    mass: 100e-6,
    q: 1e4,
    baseline: 0.5,
    f0: 1000.0,
};

impl Device {
    fn omega(&self) -> f64 {
        2.0 * PI * self.f0
    }

    /// Noise of one mass from its own heat, m/s² per √Hz.
    #[must_use]
    pub fn heat_noise(&self) -> f64 {
        (4.0 * K_B * ROOM * self.omega() / (self.mass * self.q)).sqrt()
    }

    /// The gradient that heat hides after `dwell` seconds, in Eötvös. The two masses jiggle
    /// independently, so their difference is √2 noisier than one; the study leaves that out.
    #[must_use]
    pub fn floor(&self, dwell: f64) -> f64 {
        2f64.sqrt() * self.heat_noise() / (self.baseline * dwell.sqrt()) / EOTVOS
    }

    /// How far apart the two masses move for a gradient of `eotvos`, m. It is what the readout
    /// has to see.
    #[must_use]
    pub fn movement(&self, eotvos: f64) -> f64 {
        eotvos * EOTVOS * self.baseline / self.omega().powi(2)
    }

    /// How far each spring sags under its mass's own weight, m.
    #[must_use]
    pub fn sag(&self) -> f64 {
        9.81 / self.omega().powi(2)
    }
}
