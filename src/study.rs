//! Original July 2026 study reference equations (Chapter 1), retained as baseline control.

use std::f64::consts::PI;

use grad_core::exact::ball_mass;
use grad_core::gravity::{EOTVOS, G, K_B};

const ROOM: f64 = 293.0;
pub const ROCK: f64 = 2500.0;

#[must_use]
pub fn signal(mass: f64, r: f64) -> f64 {
    2.0 * G * mass / r.powi(3) / EOTVOS
}

#[must_use]
pub fn void_mass(radius: f64) -> f64 {
    ball_mass(radius * 1e3, ROCK)
}

#[derive(Debug, Clone, Copy)]
pub struct Device {
    pub mass: f64,
    pub q: f64,
    pub baseline: f64,
    pub f0: f64,
}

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

    #[must_use]
    pub fn heat_noise(&self) -> f64 {
        (4.0 * K_B * ROOM * self.omega() / (self.mass * self.q)).sqrt()
    }

    #[must_use]
    pub fn floor(&self, dwell: f64) -> f64 {
        2f64.sqrt() * self.heat_noise() / (self.baseline * dwell.sqrt()) / EOTVOS
    }

    #[must_use]
    pub fn movement(&self, eotvos: f64) -> f64 {
        eotvos * EOTVOS * self.baseline / self.omega().powi(2)
    }

    #[must_use]
    pub fn sag(&self) -> f64 {
        9.81 / self.omega().powi(2)
    }
}
