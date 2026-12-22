//! Gravity of a CortenForge shape: pull, full 3x3 gradient tensor, and exact shape derivatives.
//!
//! Units: positions and shapes in mm (matching `cf_design`), density in kg/m³, outputs in SI
//! (`m/s²` for pull, `1/s²` for gradient).

use cortenforge::cf_design::Solid;
use nalgebra::{Matrix3, Point3, Vector3};
use rayon::prelude::*;

/// The gravitational constant, m³/(kg·s²) (CODATA 2018 & 2022).
pub const G: f64 = 6.674_30e-11;
/// One Eötvös, the unit of gravity gradient, in 1/s².
pub const EOTVOS: f64 = 1e-9;
/// Metres in a millimetre.
pub const MM: f64 = 1e-3;
/// Standard gravity, m/s².
pub const G0: f64 = 9.806_65;
/// Boltzmann's constant, J/K (SI exact).
pub const K_B: f64 = 1.380_649e-23;

/// The gravity field at one point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pull {
    /// Acceleration of a free mass there, m/s² (points towards positive mass).
    pub g: Vector3<f64>,
    /// `gamma[(i, j)] = ∂g_i / ∂p_j`, in 1/s². Above/below a positive lump, `gamma[(2,2)] = +2Gm/r³`.
    pub gamma: Matrix3<f64>,
}

impl Pull {
    pub const ZERO: Self = Self {
        g: Vector3::new(0.0, 0.0, 0.0),
        gamma: Matrix3::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    };

    /// Gradient tensor in Eötvös (1 E = 1e-9 / s²).
    #[must_use]
    pub fn eotvos(&self) -> Matrix3<f64> {
        self.gamma / EOTVOS
    }

    /// Frobenius norm of the gradient tensor in Eötvös (rotationally invariant signal strength).
    #[must_use]
    pub fn tensor_norm_e(&self) -> f64 {
        self.eotvos().norm()
    }

    /// The five independent components of a symmetric traceless gravity gradient tensor, in Eötvös:
    /// `[Γ_xx, Γ_yy, Γ_xy, Γ_xz, Γ_yz]` (with `Γ_zz = -(Γ_xx + Γ_yy)`).
    #[must_use]
    pub fn independent_e(&self) -> [f64; 5] {
        let e = self.eotvos();
        [e[(0, 0)], e[(1, 1)], e[(0, 1)], e[(0, 2)], e[(1, 2)]]
    }
}

impl std::ops::Add for Pull {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            g: self.g + rhs.g,
            gamma: self.gamma + rhs.gamma,
        }
    }
}

impl std::ops::AddAssign for Pull {
    fn add_assign(&mut self, rhs: Self) {
        self.g += rhs.g;
        self.gamma += rhs.gamma;
    }
}

impl std::ops::Sub for Pull {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            g: self.g - rhs.g,
            gamma: self.gamma - rhs.gamma,
        }
    }
}

impl std::ops::Mul<f64> for Pull {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self {
            g: self.g * rhs,
            gamma: self.gamma * rhs,
        }
    }
}

/// Gravity at `p` (mm) of a point mass `mass` (kg) at `source` (mm).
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

/// A shape cut into small cubes on a fixed lattice, each with its own mass.
#[derive(Debug, Clone)]
pub struct Lumps {
    /// Side of a cube, mm.
    pub cell: f64,
    /// Centre (mm) and mass (kg) of every non-empty cube.
    pub lumps: Vec<(Point3<f64>, f64)>,
}

impl Lumps {
    /// Cut up `solid`. Negative `density` represents a void (missing rock/material).
    #[must_use]
    pub fn new(solid: &Solid, density: f64, cell: f64) -> Self {
        Self::walk(solid, cell, |at| {
            let inside = 0.5 - solid.evaluate(at) / cell;
            inside.clamp(0.0, 1.0) * density
        })
    }

    /// Mass sensitivity of every cube per millimetre of parameter `param`.
    /// Its [`pull`](Self::pull) gives `∂Pull / ∂param` per mm.
    #[must_use]
    pub fn per_mm_of(solid: &Solid, density: f64, cell: f64, param: &str) -> Self {
        Self::walk(solid, cell, |at| {
            let inside = 0.5 - solid.evaluate(at) / cell;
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

    fn walk(solid: &Solid, cell: f64, density_at: impl Fn(&Point3<f64>) -> f64 + Sync) -> Self {
        assert!(
            cell > 0.0 && cell.is_finite(),
            "cell must be positive, got {cell}"
        );
        let bounds = solid.bounds().expect("the shape needs finite bounds");
        let first = bounds.min.coords.map(|x| (x / cell).floor() as i64 - 1);
        let last = bounds.max.coords.map(|x| (x / cell).ceil() as i64 + 1);
        let centre = |i: i64| (i as f64 + 0.5) * cell;
        let volume = (cell * MM).powi(3);

        let lumps: Vec<(Point3<f64>, f64)> = (first.z..last.z)
            .into_par_iter()
            .flat_map_iter(|k| {
                let z = centre(k);
                let mut slice = Vec::new();
                for j in first.y..last.y {
                    let y = centre(j);
                    for i in first.x..last.x {
                        let at = Point3::new(centre(i), y, z);
                        let mass = density_at(&at) * volume;
                        if mass != 0.0 {
                            slice.push((at, mass));
                        }
                    }
                }
                slice
            })
            .collect();
        Self { cell, lumps }
    }

    /// Total mass, kg.
    #[must_use]
    pub fn mass(&self) -> f64 {
        self.lumps.iter().map(|(_, mass)| mass).sum()
    }

    /// Centre of mass, mm.
    #[must_use]
    pub fn centre_of_mass(&self) -> Point3<f64> {
        let mut total = 0.0;
        let mut moment = Vector3::zeros();
        for (at, m) in &self.lumps {
            total += *m;
            moment += at.coords * *m;
        }
        assert!(total.abs() > 0.0, "cannot compute COM of zero-mass lumps");
        Point3::from(moment / total)
    }

    /// Inertia tensor about `origin` (mm), in SI units (`kg·m²`).
    #[must_use]
    pub fn inertia_about(&self, origin: &Point3<f64>) -> Matrix3<f64> {
        let mut inertia = Matrix3::zeros();
        // Parallel-axis + per-cube self-inertia (1/6 m a^2)
        let a2_over_6 = (self.cell * MM).powi(2) / 6.0;
        for (at, m) in &self.lumps {
            let r = (at - origin) * MM;
            let r2 = r.norm_squared();
            inertia += (Matrix3::identity() * (r2 + a2_over_6) - r * r.transpose()) * *m;
        }
        inertia
    }

    /// Gravitational torque about `pivot` (mm) when placed in an external gravity field `field`,
    /// in N·m. Used to verify analytical torsion/crossed-bar equations directly against 3D solids.
    #[must_use]
    pub fn torque_about(&self, pivot: &Point3<f64>, field: impl Fn(&Point3<f64>) -> Vector3<f64>) -> Vector3<f64> {
        let mut tau = Vector3::zeros();
        for (at, m) in &self.lumps {
            let r = (at - pivot) * MM;
            let f = field(at) * *m;
            tau += r.cross(&f);
        }
        tau
    }

    /// Exact 3D solid-to-solid Newtonian gravitational torque (N·m) exerted BY `source` lumps
    /// ON `self` lumps, about `pivot` (mm). Parallelized with `rayon` over target lumps.
    ///
    /// # Panics
    /// If any source-target voxel pair is closer than `min_sep_mm` (prevents self-overlap singularity).
    #[must_use]
    pub fn torque_from_lumps(&self, source: &Self, pivot: &Point3<f64>, min_sep_mm: f64) -> Vector3<f64> {
        let min_sep2 = min_sep_mm * min_sep_mm;
        let (tau, nearest2) = self
            .lumps
            .par_iter()
            .fold(
                || (Vector3::zeros(), f64::INFINITY),
                |(mut acc_tau, mut near2), (p_tgt, m_tgt)| {
                    let r_tgt = (p_tgt - pivot) * MM;
                    let mut g_at_tgt = Vector3::zeros();
                    for (p_src, m_src) in &source.lumps {
                        let d_mm = p_src - p_tgt;
                        let r2_mm = d_mm.norm_squared();
                        near2 = near2.min(r2_mm);
                        let d_m = d_mm * MM;
                        let r2_m = d_m.norm_squared();
                        let gm_r3 = G * *m_src / (r2_m * r2_m.sqrt());
                        g_at_tgt += d_m * gm_r3;
                    }
                    acc_tau += r_tgt.cross(&(g_at_tgt * *m_tgt));
                    (acc_tau, near2)
                },
            )
            .reduce(
                || (Vector3::zeros(), f64::INFINITY),
                |(t1, n1), (t2, n2)| (t1 + t2, n1.min(n2)),
            );
        assert!(
            nearest2 >= min_sep2,
            "solid-to-solid voxel separation {:.3} mm < min_sep {:.3} mm",
            nearest2.sqrt(),
            min_sep_mm
        );
        tau
    }

    /// Rotate all lumps rigidly about `pivot` (mm) by quaternion `rot`, preserving mass.
    #[must_use]
    pub fn rotated_about(&self, pivot: &Point3<f64>, rot: &nalgebra::UnitQuaternion<f64>) -> Self {
        Self {
            cell: self.cell,
            lumps: self
                .lumps
                .iter()
                .map(|(at, m)| (pivot + rot.transform_vector(&(at - pivot)), *m))
                .collect(),
        }
    }

    /// Translate all lumps rigidly by `delta_mm`, preserving mass.
    #[must_use]
    pub fn translated(&self, delta_mm: &Vector3<f64>) -> Self {
        Self {
            cell: self.cell,
            lumps: self.lumps.iter().map(|(at, m)| (at + delta_mm, *m)).collect(),
        }
    }

    /// Gravity of all cubes at `p` (mm).
    ///
    /// # Panics
    /// If `p` is within two cells of any cube.
    #[must_use]
    pub fn pull(&self, p: &Point3<f64>) -> Pull {
        let (sum, nearest) = if self.lumps.len() > 20_000 {
            self.lumps
                .par_iter()
                .fold(
                    || (Pull::ZERO, f64::INFINITY),
                    |(mut acc, mut near), (at, mass)| {
                        near = near.min((at - p).norm_squared());
                        acc += point_mass(at, *mass, p);
                        (acc, near)
                    },
                )
                .reduce(
                    || (Pull::ZERO, f64::INFINITY),
                    |(a, na), (b, nb)| (a + b, na.min(nb)),
                )
        } else {
            let mut sum = Pull::ZERO;
            let mut nearest = f64::INFINITY;
            for (at, mass) in &self.lumps {
                nearest = nearest.min((at - p).norm_squared());
                sum += point_mass(at, *mass, p);
            }
            (sum, nearest)
        };
        assert!(
            nearest.sqrt() >= 2.0 * self.cell,
            "the point is {:.3} mm from the material: too close for {} mm cubes",
            nearest.sqrt(),
            self.cell
        );
        sum
    }
}
