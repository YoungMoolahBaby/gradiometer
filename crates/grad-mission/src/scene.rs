//! 3D security scenes: smuggling tunnels, hidden rooms/bunkers, shielded contraband, and clutter.

use nalgebra::{Point3, Unit, Vector3};
use serde::{Deserialize, Serialize};

use grad_core::exact;
use grad_core::gravity::{Pull, point_mass};
use grad_core::materials::{CONCRETE_DENSITY, HOST_ROCK_DENSITY, LEAD_DENSITY};

/// One physical mass anomaly (negative density contrast = void; positive = clutter / shielded cargo).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Anomaly {
    /// Long horizontal or inclined tunnel (infinite cylinder model, exact outside radius).
    InfiniteTunnel {
        label: String,
        axis_point_m: [f64; 3],
        axis_dir: [f64; 3],
        radius_m: f64,
        density_contrast: f64,
    },
    /// Finite straight tunnel segment.
    TunnelSegment {
        label: String,
        centre_m: [f64; 3],
        axis_dir: [f64; 3],
        radius_m: f64,
        half_length_m: f64,
        density_contrast: f64,
    },
    /// Rectangular hidden room / bunker / vault / retaining wall / vehicle hull.
    BoxAnomaly {
        label: String,
        centre_m: [f64; 3],
        half_extents_m: [f64; 3],
        density_contrast: f64,
    },
    /// Compact spherical void or dense shielded contraband.
    SphereAnomaly {
        label: String,
        centre_m: [f64; 3],
        radius_m: f64,
        density_contrast: f64,
    },
    /// Point-like mass (e.g., nearby person or compact high-Z core).
    PointMass {
        label: String,
        position_m: [f64; 3],
        mass_kg: f64,
    },
}

impl Anomaly {
    /// Evaluate gravity & full 3x3 gradient tensor at `p_m` (metres).
    #[must_use]
    pub fn pull_at_m(&self, p_m: &Point3<f64>) -> Pull {
        let p_mm = Point3::from(p_m.coords * 1e3);
        match self {
            Self::InfiniteTunnel {
                axis_point_m,
                axis_dir,
                radius_m,
                density_contrast,
                ..
            } => {
                let s = Point3::new(
                    axis_point_m[0] * 1e3,
                    axis_point_m[1] * 1e3,
                    axis_point_m[2] * 1e3,
                );
                let u = Unit::new_normalize(Vector3::from(*axis_dir));
                exact::infinite_cylinder(&s, &u, radius_m * 1e3, *density_contrast, &p_mm)
            }
            Self::TunnelSegment {
                centre_m,
                axis_dir,
                radius_m,
                half_length_m,
                density_contrast,
                ..
            } => {
                let s = Point3::new(centre_m[0] * 1e3, centre_m[1] * 1e3, centre_m[2] * 1e3);
                let u = Unit::new_normalize(Vector3::from(*axis_dir));
                exact::tunnel_segment(
                    &s,
                    &u,
                    radius_m * 1e3,
                    half_length_m * 1e3,
                    *density_contrast,
                    &p_mm,
                )
            }
            Self::BoxAnomaly {
                centre_m,
                half_extents_m,
                density_contrast,
                ..
            } => {
                let c = Point3::new(centre_m[0] * 1e3, centre_m[1] * 1e3, centre_m[2] * 1e3);
                let h = Vector3::new(
                    half_extents_m[0] * 1e3,
                    half_extents_m[1] * 1e3,
                    half_extents_m[2] * 1e3,
                );
                exact::cuboid(&c, &h, *density_contrast, &p_mm)
            }
            Self::SphereAnomaly {
                centre_m,
                radius_m,
                density_contrast,
                ..
            } => {
                let c = Point3::new(centre_m[0] * 1e3, centre_m[1] * 1e3, centre_m[2] * 1e3);
                exact::ball(&c, radius_m * 1e3, *density_contrast, &p_mm)
            }
            Self::PointMass {
                position_m,
                mass_kg,
                ..
            } => {
                let c = Point3::new(
                    position_m[0] * 1e3,
                    position_m[1] * 1e3,
                    position_m[2] * 1e3,
                );
                point_mass(&c, *mass_kg, &p_mm)
            }
        }
    }
}

/// Complete 3D security scene (target anomalies + optional background clutter).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SecurityScene {
    pub name: String,
    pub targets: Vec<Anomaly>,
    pub clutter: Vec<Anomaly>,
}

impl SecurityScene {
    /// Target-only gravity pull at `p_m` (metres).
    #[must_use]
    pub fn target_pull_at_m(&self, p_m: &Point3<f64>) -> Pull {
        self.targets
            .iter()
            .fold(Pull::ZERO, |acc, a| acc + a.pull_at_m(p_m))
    }

    /// Total (target + clutter) gravity pull at `p_m` (metres).
    #[must_use]
    pub fn total_pull_at_m(&self, p_m: &Point3<f64>) -> Pull {
        self.targets
            .iter()
            .chain(&self.clutter)
            .fold(Pull::ZERO, |acc, a| acc + a.pull_at_m(p_m))
    }

    /// Standard 2 m diameter horizontal smuggling tunnel running along Y at burial depth `depth_m`
    /// in 2500 kg/m³ rock.
    #[must_use]
    pub fn smuggling_tunnel(depth_m: f64, radius_m: f64) -> Self {
        Self {
            name: format!("Smuggling tunnel ({:.1} m dia @ {:.1} m deep)", 2.0 * radius_m, depth_m),
            targets: vec![Anomaly::InfiniteTunnel {
                label: "tunnel".into(),
                axis_point_m: [0.0, 0.0, -depth_m],
                axis_dir: [0.0, 1.0, 0.0],
                radius_m,
                density_contrast: -HOST_ROCK_DENSITY,
            }],
            clutter: Vec::new(),
        }
    }

    /// Hidden concrete/rock bunker chamber (`width x width x height` m) centred at `depth_m`.
    #[must_use]
    pub fn hidden_room(depth_m: f64, width_m: f64, height_m: f64) -> Self {
        Self {
            name: format!(
                "Hidden room ({width_m:.0}x{width_m:.0}x{height_m:.0} m @ {depth_m:.1} m deep)"
            ),
            targets: vec![Anomaly::BoxAnomaly {
                label: "hidden_room".into(),
                centre_m: [0.0, 0.0, -depth_m],
                half_extents_m: [width_m * 0.5, width_m * 0.5, height_m * 0.5],
                density_contrast: -CONCRETE_DENSITY,
            }],
            clutter: Vec::new(),
        }
    }

    /// Cargo portal scenario: 500 kg lead-shielded dense contraband at lateral offset `distance_m`.
    #[must_use]
    pub fn shielded_contraband(distance_m: f64, mass_kg: f64) -> Self {
        let r_m = (mass_kg / LEAD_DENSITY * 3.0 / (4.0 * std::f64::consts::PI)).cbrt();
        Self {
            name: format!("Shielded {mass_kg:.0} kg high-Z mass @ {distance_m:.1} m"),
            targets: vec![Anomaly::SphereAnomaly {
                label: "shielded_cargo".into(),
                centre_m: [distance_m, 0.0, 0.0],
                radius_m: r_m,
                density_contrast: LEAD_DENSITY,
            }],
            clutter: Vec::new(),
        }
    }

    /// Add an operator (70 kg person) as near-field clutter.
    #[must_use]
    pub fn with_operator(mut self, pos_m: [f64; 3]) -> Self {
        self.clutter.push(Anomaly::PointMass {
            label: "operator_70kg".into(),
            position_m: pos_m,
            mass_kg: 70.0,
        });
        self
    }
}
