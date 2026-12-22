//! The gravity of a CortenForge shape: its pull at a point, how that pull changes from place to
//! place (the gradient, which is what a gradiometer reads), and how both change with the shape's
//! own parameters.
//!
//! The shape is cut into small cubes the way `cf_design`'s `mass_properties` does it, and each
//! cube pulls like a point. A cube on the surface counts by the fraction of it that is inside.

use cortenforge::cf_design::Solid;
use nalgebra::{Matrix3, Point3, Vector3};

/// The gravitational constant, m³/(kg s²) (CODATA 2018 and 2022).
pub const G: f64 = 6.674_30e-11;
/// One Eötvös, the unit of gravity gradient, in 1/s².
pub const EOTVOS: f64 = 1e-9;
/// Metres in a millimetre.
pub const MM: f64 = 1e-3;

/// The gravity at one point.
#[derive(Debug, Clone, Copy)]
pub struct Pull {
    /// The acceleration of a free mass there, m/s². It points towards the source.
    pub g: Vector3<f64>,
    /// `gamma[(i, j)]` is how `g[i]` changes along axis `j`, 1/s². Above or below a heavy lump
    /// the vertical term is +2Gm/r³. (The study writes it as the second derivative of the
    /// potential, which has the opposite sign, though its tables use this one.)
    pub gamma: Matrix3<f64>,
}

impl Pull {
    pub const ZERO: Self = Self {
        g: Vector3::new(0.0, 0.0, 0.0),
        gamma: Matrix3::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    };

    /// The gradient in Eötvös.
    #[must_use]
    pub fn eotvos(&self) -> Matrix3<f64> {
        self.gamma / EOTVOS
    }
}

/// The gravity at `p` (mm) of a point of `mass` (kg) at `source` (mm).
#[must_use]
pub fn point_mass(source: &Point3<f64>, mass: f64, p: &Point3<f64>) -> Pull {
    let d = (source - p) * MM;
    let r2 = d.norm_squared();
    let gm_r3 = G * mass / (r2 * r2.sqrt());
    Pull {
        g: d * gm_r3,
        gamma: (d * d.transpose() * (3.0 / r2) - Matrix3::identity()) * gm_r3,
    }
}

/// A shape cut into small cubes, each with its own mass.
#[derive(Debug, Clone)]
pub struct Lumps {
    /// Side of a cube, mm.
    pub cell: f64,
    /// Centre (mm) and mass (kg) of every cube that has any.
    pub lumps: Vec<(Point3<f64>, f64)>,
}

impl Lumps {
    /// Cut up `solid`. A negative `density` makes a void: what is missing from the rock.
    ///
    /// The surface cubes assume the field is a true distance near the surface. Plain shapes,
    /// shells, offsets and cuts are; smooth blends are only close to it.
    ///
    /// # Panics
    ///
    /// If the shape has no finite bounds or `cell` is not positive.
    #[must_use]
    pub fn new(solid: &Solid, density: f64, cell: f64) -> Self {
        Self::walk(solid, cell, |at| {
            let inside = 0.5 - solid.evaluate(at) / cell;
            inside.clamp(0.0, 1.0) * density
        })
    }

    /// How the mass of every cube changes per millimetre of the shape's parameter `param`.
    /// Its [`pull`](Self::pull) is then the change of the gravity per millimetre.
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new), and if the shape has no parameter of that name.
    #[must_use]
    pub fn per_mm_of(solid: &Solid, density: f64, cell: f64, param: &str) -> Self {
        Self::walk(solid, cell, |at| {
            let inside = 0.5 - solid.evaluate(at) / cell;
            // Only the cubes the surface passes through gain or lose anything. A flat wall in line
            // with the lattice sits exactly between two layers, one just full and one just empty:
            // each then does half the work.
            const IN_LINE: f64 = 1e-9;
            let share = if inside.abs() < IN_LINE || (inside - 1.0).abs() < IN_LINE {
                0.5
            } else if inside > 0.0 && inside < 1.0 {
                1.0
            } else {
                return 0.0;
            };
            -share * solid.param_gradient(at, param) / cell * density
        })
    }

    /// Visit every cube that can touch the shape. The cubes sit on one fixed lattice, so a shape
    /// that grows doesn't drag them along and its gravity changes smoothly.
    fn walk(solid: &Solid, cell: f64, density_at: impl Fn(&Point3<f64>) -> f64) -> Self {
        assert!(
            cell > 0.0 && cell.is_finite(),
            "cell must be positive, got {cell}"
        );
        let bounds = solid.bounds().expect("the shape needs finite bounds");
        let first = bounds.min.coords.map(|x| (x / cell).floor() as i64 - 1);
        let last = bounds.max.coords.map(|x| (x / cell).ceil() as i64 + 1);
        let centre = |i: i64| (i as f64 + 0.5) * cell;
        let volume = (cell * MM).powi(3);

        let mut lumps = Vec::new();
        for k in first.z..last.z {
            for j in first.y..last.y {
                for i in first.x..last.x {
                    let at = Point3::new(centre(i), centre(j), centre(k));
                    let mass = density_at(&at) * volume;
                    if mass != 0.0 {
                        lumps.push((at, mass));
                    }
                }
            }
        }
        Self { cell, lumps }
    }

    /// Total mass, kg.
    #[must_use]
    pub fn mass(&self) -> f64 {
        self.lumps.iter().map(|(_, mass)| mass).sum()
    }

    /// The gravity of all the cubes at `p` (mm).
    ///
    /// # Panics
    ///
    /// If `p` is within two cells of a cube: there a cube no longer pulls like a point.
    #[must_use]
    pub fn pull(&self, p: &Point3<f64>) -> Pull {
        let mut sum = Pull::ZERO;
        let mut nearest = f64::INFINITY;
        for (at, mass) in &self.lumps {
            nearest = nearest.min((at - p).norm_squared());
            let one = point_mass(at, *mass, p);
            sum.g += one.g;
            sum.gamma += one.gamma;
        }
        assert!(
            nearest.sqrt() >= 2.0 * self.cell,
            "the point is {:.3} mm from the material: too close for {} mm cubes",
            nearest.sqrt(),
            self.cell
        );
        sum
    }
}
