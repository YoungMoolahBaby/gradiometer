//! The gravity model against known answers. `cargo run` prints them, `cargo test` asserts them.

use cortenforge::cf_design::mechanism::mass::mass_properties;
use cortenforge::cf_design::{ParamStore, Solid};
use nalgebra::{Matrix3, Point3, UnitQuaternion, Vector3};

use crate::exact;
use crate::gravity::{Lumps, Pull, point_mass};

/// One comparison: how far off we are, and how far off we may be.
#[derive(Debug, Clone)]
pub struct Check {
    pub what: &'static str,
    pub off: f64,
    pub limit: f64,
}

impl Check {
    #[must_use]
    pub fn passes(&self) -> bool {
        self.off <= self.limit // false for NaN
    }
}

const STEEL: f64 = 7850.0;

/// Relative difference of two gradients.
fn apart(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
    (a - b).norm() / b.norm()
}

fn worst(errors: impl IntoIterator<Item = f64>) -> f64 {
    errors
        .into_iter()
        .fold(0.0, |a, b| if a.is_nan() || a > b { a } else { b })
}

/// Points around a part about 30 mm in size, none of them special.
fn around() -> [Point3<f64>; 4] {
    [
        Point3::new(3.0, -4.0, 41.0),
        Point3::new(37.0, 11.0, -23.0),
        Point3::new(-29.0, 31.0, 7.0),
        Point3::new(5.0, -62.0, -17.0),
    ]
}

/// `gamma` by stepping the point and differencing `g`.
fn stepped(pull: impl Fn(&Point3<f64>) -> Pull, p: &Point3<f64>) -> Matrix3<f64> {
    let h = 1e-2; // mm
    Matrix3::from_columns(
        &[Vector3::x(), Vector3::y(), Vector3::z()]
            .map(|axis| (pull(&(p + axis * h)).g - pull(&(p - axis * h)).g) / (2.0 * h * 1e-3)),
    )
}

/// The exact box formula itself: it must agree with a point mass far away, with its own pull
/// differenced, and have no trace in empty space.
fn box_formula() -> Vec<Check> {
    let (centre, half) = (Point3::new(2.0, -1.0, 3.0), Vector3::new(9.0, 14.0, 11.0));
    let at = |p: &Point3<f64>| exact::cuboid(&centre, &half, STEEL, p);
    let mass = 8.0 * half.product() * 1e-9 * STEEL;
    let far = Point3::new(700.0, -900.0, 1100.0);
    let point = point_mass(&centre, mass, &far);
    vec![
        Check {
            what: "box formula vs a point, 1.6 m away: pull",
            off: (at(&far).g - point.g).norm() / point.g.norm(),
            limit: 1e-3,
        },
        Check {
            what: "box formula vs a point, 1.6 m away: gradient",
            off: apart(&at(&far).gamma, &point.gamma),
            limit: 1e-3,
        },
        Check {
            what: "box formula: gradient vs its own pull, stepped",
            off: worst(
                around()
                    .iter()
                    .map(|p| apart(&stepped(at, p), &at(p).gamma)),
            ),
            limit: 1e-6,
        },
        Check {
            what: "box formula: no trace in empty space",
            off: worst(around().iter().map(|p| {
                let gamma = at(p).gamma;
                gamma.trace().abs() / gamma.norm()
            })),
            limit: 1e-12,
        },
    ]
}

/// A steel ball cut into cubes, coarse and fine.
fn ball() -> Vec<Check> {
    let centre = Point3::new(1.3, -0.7, 2.1);
    let solid = Solid::sphere(15.0).translate(centre.coords);
    let off = |cell: f64| {
        let lumps = Lumps::new(&solid, STEEL, cell);
        worst(around().iter().map(|p| {
            apart(
                &lumps.pull(p).gamma,
                &exact::ball(&centre, 15.0, STEEL, p).gamma,
            )
        }))
    };
    let (coarse, fine) = (off(2.0), off(0.5));
    vec![
        Check {
            what: "steel ball, 0.5 mm cubes vs exact",
            off: fine,
            limit: 1e-3,
        },
        Check {
            what: "steel ball, share of the error left at 4x finer cubes",
            off: fine / coarse,
            limit: 0.125,
        },
    ]
}

/// A tilted steel box: its faces cut through the cubes at an angle.
fn tilted_box() -> Vec<Check> {
    let half = Vector3::new(9.0, 14.0, 11.0);
    let turn = UnitQuaternion::from_euler_angles(0.3, -0.5, 0.9);
    let lumps = Lumps::new(&Solid::cuboid(half).rotate(turn), STEEL, 0.5);
    let off = worst(around().iter().map(|p| {
        // Look at it from the box's own frame, then turn the answer back.
        let own = exact::cuboid(
            &Point3::origin(),
            &half,
            STEEL,
            &turn.inverse_transform_point(p),
        );
        let r = turn.to_rotation_matrix().into_inner();
        apart(&lumps.pull(p).gamma, &(r * own.gamma * r.transpose()))
    }));
    vec![Check {
        what: "tilted steel box, 0.5 mm cubes vs exact",
        off,
        limit: 2e-3,
    }]
}

/// Newton: a hollow ball pulls on nothing inside it. Compared with one half of its wall alone.
fn hollow_ball() -> Vec<Check> {
    let shell = Solid::sphere(30.0).subtract(Solid::sphere(26.0));
    let lumps = Lumps::new(&shell, STEEL, 0.5);
    let inside = Point3::new(6.0, -4.0, 9.0);
    let half = Lumps {
        cell: lumps.cell,
        lumps: lumps
            .lumps
            .iter()
            .filter(|(at, _)| at.z > 0.0)
            .copied()
            .collect(),
    };
    vec![Check {
        what: "inside a hollow ball, gradient left of half a wall's",
        off: lumps.pull(&inside).gamma.norm() / half.pull(&inside).gamma.norm(),
        limit: 2e-3,
    }]
}

/// The mass of a rod with a round hollow in it, against the formula and CortenForge's own
/// integration. Also what `shell` does with its thickness: it goes on both sides of the surface.
fn mass() -> Vec<Check> {
    let solid = Solid::cylinder(12.0, 20.0).subtract(Solid::sphere(9.0));
    let rod = std::f64::consts::PI * 12e-3f64.powi(2) * 40e-3 * STEEL;
    let expected = rod - exact::ball_mass(9.0, STEEL);
    let ours = Lumps::new(&solid, STEEL, 0.5).mass();
    let theirs = mass_properties(&solid, STEEL, 0.5)
        .expect("a finite solid")
        .mass;

    let shell = Lumps::new(&Solid::sphere(20.0).shell(2.0), STEEL, 0.5).mass();
    let both_sides = exact::ball_mass(22.0, STEEL) - exact::ball_mass(18.0, STEEL);
    vec![
        Check {
            what: "mass of a hollowed rod vs exact",
            off: (ours / expected - 1.0).abs(),
            limit: 1e-3,
        },
        Check {
            what: "mass of a hollowed rod vs CortenForge's",
            off: (ours / theirs - 1.0).abs(),
            limit: 1e-3,
        },
        Check {
            what: "shell(2) is a wall 4 mm thick: its mass",
            off: (shell / both_sides - 1.0).abs(),
            limit: 1e-3,
        },
    ]
}

/// How the gradient changes when the shape does: against the exact answer for a growing ball,
/// and against rebuilding the shape a little bigger and smaller.
fn growing() -> Vec<Check> {
    let store = ParamStore::new();
    let growing_ball = Solid::sphere_p(store.add("radius", 15.0));
    let rate = Lumps::per_mm_of(&growing_ball, STEEL, 0.5, "radius");
    let exactly = worst(around().iter().map(|p| {
        // The gradient outside goes with the radius cubed.
        let expected = exact::ball(&Point3::origin(), 15.0, STEEL, p).gamma * (3.0 / 15.0);
        apart(&rate.pull(p).gamma, &expected)
    }));

    let walls = ParamStore::new();
    let can = Solid::cylinder(30.0, 25.0).shell_p(walls.add("half_wall", 2.0));
    let inside = Point3::new(2.0, -3.0, 5.0);
    let rate = Lumps::per_mm_of(&can, STEEL, 0.5, "half_wall")
        .pull(&inside)
        .gamma;
    let at_wall = |wall: f64| {
        can.set_param("half_wall", wall);
        Lumps::new(&can, STEEL, 0.5).pull(&inside).gamma
    };
    let step = 1e-4;
    let rebuilt = (at_wall(2.0 + step) - at_wall(2.0 - step)) / (2.0 * step);
    vec![
        Check {
            what: "growing ball: change per mm vs exact",
            off: exactly,
            limit: 5e-3,
        },
        Check {
            what: "thicker can: change per mm vs rebuilding it",
            off: apart(&rate, &rebuilt),
            limit: 1e-3,
        },
    ]
}

/// Every check, each group on its own thread.
#[must_use]
pub fn all() -> Vec<Check> {
    let groups = [box_formula, ball, tilted_box, hollow_ball, mass, growing];
    std::thread::scope(|scope| {
        let running = groups.map(|group| scope.spawn(group));
        running
            .into_iter()
            .flat_map(|group| group.join().expect("a check panicked"))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn gravity_matches_known_answers() {
        let failed: Vec<_> = super::all()
            .into_iter()
            .filter(|check| !check.passes())
            .collect();
        assert!(failed.is_empty(), "{failed:#?}");
    }

    #[test]
    #[should_panic(expected = "too close")]
    fn a_point_in_the_material_is_refused() {
        let ball = cortenforge::cf_design::Solid::sphere(15.0);
        let _ = super::Lumps::new(&ball, 7850.0, 1.0).pull(&nalgebra::Point3::new(0.0, 0.0, 15.0));
    }
}
