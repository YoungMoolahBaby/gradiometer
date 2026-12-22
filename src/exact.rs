//! Shapes whose gravity is known exactly, to check the cut-up ones against.

use nalgebra::{Matrix3, Point3, Vector3};

use crate::gravity::{G, MM, Pull, point_mass};

/// Mass of a ball, kg (radius in mm).
#[must_use]
pub fn ball_mass(radius: f64, density: f64) -> f64 {
    4.0 / 3.0 * std::f64::consts::PI * (radius * MM).powi(3) * density
}

/// A uniform ball from outside: the same as a point at its centre.
#[must_use]
pub fn ball(centre: &Point3<f64>, radius: f64, density: f64, p: &Point3<f64>) -> Pull {
    assert!(
        (centre - p).norm() >= radius,
        "the point must be outside the ball"
    );
    point_mass(centre, ball_mass(radius, density), p)
}

/// A uniform box with its sides along the axes, by the closed form for a rectangular prism
/// (Nagy, Geophysics 31, 362 (1966); Nagy, Papp and Benedek, J. Geodesy 74, 552 (2000)).
/// `p` must be outside it and not in line with one of its edges.
#[must_use]
pub fn cuboid(centre: &Point3<f64>, half: &Vector3<f64>, density: f64, p: &Point3<f64>) -> Pull {
    let mut g = Vector3::zeros();
    let mut gamma = Matrix3::zeros();
    for corner in 0..8 {
        let side = |axis: usize| if corner >> axis & 1 == 1 { 1.0 } else { -1.0 };
        let sign = side(0) * side(1) * side(2);
        let d = Vector3::from_fn(|i, _| (centre[i] + side(i) * half[i] - p[i]) * MM);
        let r = d.norm();
        // ln(u + r), less a part that cancels between the two ends of an edge: safe for u < 0.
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
