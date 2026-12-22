//! Shapes whose gravity and gradient tensor are known analytically, for checks and fast scenes.

use nalgebra::{Matrix3, Point3, Unit, Vector3};

use crate::gravity::{G, MM, Pull, point_mass};

/// Mass of a sphere, kg (radius in mm).
#[must_use]
pub fn ball_mass(radius: f64, density: f64) -> f64 {
    4.0 / 3.0 * std::f64::consts::PI * (radius * MM).powi(3) * density
}

/// Uniform sphere from outside: identical to a point mass at its centre.
#[must_use]
pub fn ball(centre: &Point3<f64>, radius: f64, density: f64, p: &Point3<f64>) -> Pull {
    assert!(
        (centre - p).norm() >= radius,
        "the point must be outside the ball"
    );
    point_mass(centre, ball_mass(radius, density), p)
}

/// Uniform axis-aligned cuboid, closed form (Nagy 1966; Nagy, Papp & Benedek, J. Geodesy 2000).
/// `p` must be outside and not colinear with an edge.
#[must_use]
pub fn cuboid(centre: &Point3<f64>, half: &Vector3<f64>, density: f64, p: &Point3<f64>) -> Pull {
    let mut g = Vector3::zeros();
    let mut gamma = Matrix3::zeros();
    for corner in 0..8 {
        let side = |axis: usize| if corner >> axis & 1 == 1 { 1.0 } else { -1.0 };
        let sign = side(0) * side(1) * side(2);
        let d = Vector3::from_fn(|i, _| (centre[i] + side(i) * half[i] - p[i]) * MM);
        let r = d.norm();
        let log = |u: usize, v: usize, w: usize| (d[u] / d[v].hypot(d[w])).asinh();
        for a in 0..3 {
            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
            let angle = (d[b] * d[c] / (d[a] * r)).atan();
            g[a] -= sign * (d[b] * log(c, b, a) + d[c] * log(b, c, a) - d[a] * angle);
            gamma[(a, a)] -= sign * angle;
            gamma[(b, c)] += sign * log(a, b, c);
            gamma[(c, b)] += sign * log(a, b, c);
        }
    }
    Pull {
        g: g * (G * density),
        gamma: gamma * (G * density),
    }
}

/// Exact gravity and gradient tensor outside an infinite cylinder (idealized long tunnel).
///
/// - `axis_point`: any point on the cylinder axis, mm
/// - `axis_dir`: unit vector along the cylinder axis
/// - `radius`: cylinder radius, mm
/// - `density`: density contrast, kg/m³ (negative for a void in rock)
/// - `p`: evaluation point, mm (must be outside the cylinder)
#[must_use]
pub fn infinite_cylinder(
    axis_point: &Point3<f64>,
    axis_dir: &Unit<Vector3<f64>>,
    radius: f64,
    density: f64,
    p: &Point3<f64>,
) -> Pull {
    let u = axis_dir.into_inner();
    let raw = (axis_point - p) * MM;
    let d = raw - u * raw.dot(&u);
    let r2 = d.norm_squared();
    let r_m = radius * MM;
    assert!(r2 >= r_m * r_m, "the point must be outside the cylinder");

    let lambda = std::f64::consts::PI * r_m * r_m * density;
    let factor = 2.0 * G * lambda / r2;
    let p_perp = Matrix3::identity() - u * u.transpose();
    Pull {
        g: d * factor,
        gamma: (d * d.transpose() * (2.0 / r2) - p_perp) * factor,
    }
}

/// Gravity and gradient of a finite straight tunnel segment of radius `radius` (mm) and
/// `half_length` (mm) along `axis_dir`, centred at `centre` (mm), approximated by exact
/// cross-section line integration (valid when perpendicular distance >= 2 * radius).
///
/// Exact closed-form line-mass segment:
/// `g = ∫_{-L}^{L} G λ (d + s u) / |d + s u|³ ds`
#[must_use]
pub fn tunnel_segment(
    centre: &Point3<f64>,
    axis_dir: &Unit<Vector3<f64>>,
    radius: f64,
    half_length: f64,
    density: f64,
    p: &Point3<f64>,
) -> Pull {
    let u = axis_dir.into_inner();
    let delta = (centre - p) * MM;
    let s0 = delta.dot(&u); // axial offset of centre from p
    let d = delta - u * s0; // perpendicular vector from p to axis
    let rho2 = d.norm_squared();
    let r_m = radius * MM;
    assert!(
        rho2 >= r_m * r_m,
        "evaluation point must be outside the tunnel cross-section"
    );

    let l = half_length * MM;
    let lambda = std::f64::consts::PI * r_m * r_m * density;
    let s_plus = s0 + l;
    let s_minus = s0 - l;
    let r_plus = (rho2 + s_plus * s_plus).sqrt();
    let r_minus = (rho2 + s_minus * s_minus).sqrt();

    // Closed-form integrals:
    // I0 = ∫_{s_-}^{s_+} ds / (ρ² + s²)^(3/2) = (1/ρ²) [ s_+/r_+ - s_-/r_- ]
    // I1 = ∫_{s_-}^{s_+} s ds / (ρ² + s²)^(3/2) = [ 1/r_- - 1/r_+ ]
    let a_term = s_plus / r_plus - s_minus / r_minus;
    let i0 = a_term / rho2;
    let i1 = 1.0 / r_minus - 1.0 / r_plus;

    let g = (d * i0 + u * i1) * (G * lambda);

    // Exact analytic derivatives ∂g/∂p:
    // ∂s0/∂p = -u, ∂d/∂p = -P_perp, ∂(ρ²)/∂p = -2 d
    // Let's differentiate I0 and I1 cleanly:
    // ∂(s/r)/∂s = ρ²/r³, ∂(s/r)/∂(ρ²) = -s/(2 r³)
    // ∂(1/r)/∂s = -s/r³, ∂(1/r)/∂(ρ²) = -1/(2 r³)
    let r3_plus = r_plus.powi(3);
    let r3_minus = r_minus.powi(3);

    // ∂I0/∂s0 = (1/ρ²) * ρ² (1/r_+³ - 1/r_-³) = 1/r_+³ - 1/r_-³
    let di0_ds0 = 1.0 / r3_plus - 1.0 / r3_minus;
    // ∂I0/∂(ρ²) = -a_term / ρ⁴ - (1/(2 ρ²)) * (s_+/r_+³ - s_-/r_-³)
    let di0_drho2 = -a_term / (rho2 * rho2) - 0.5 * (s_plus / r3_plus - s_minus / r3_minus) / rho2;

    // ∂I1/∂s0 = -(s_-/r_-³) + (s_+/r_+³)
    let di1_ds0 = s_plus / r3_plus - s_minus / r3_minus;
    // ∂I1/∂(ρ²) = -0.5 * (1/r_-³ - 1/r_+³) = 0.5 * (1/r_+³ - 1/r_-³)
    let di1_drho2 = 0.5 * (1.0 / r3_plus - 1.0 / r3_minus);

    // Chain rule: ∂f/∂p = (∂f/∂s0)(-u^T) + (∂f/∂ρ²)(-2 d^T)
    let grad_i0 = -(u * di0_ds0 + d * (2.0 * di0_drho2));
    let grad_i1 = -(u * di1_ds0 + d * (2.0 * di1_drho2));

    let p_perp = Matrix3::identity() - u * u.transpose();
    let gamma = (-p_perp * i0 + d * grad_i0.transpose() + u * grad_i1.transpose()) * (G * lambda);

    Pull { g, gamma }
}
