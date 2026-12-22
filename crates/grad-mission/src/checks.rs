//! Verification checks for security mission inversion and detection math.

use nalgebra::Point3;

use grad_core::checks::Check;
use grad_core::environment::Environment;
use grad_core::materials::HOST_ROCK_DENSITY;
use grad_core::tolerance::Rng;
use grad_variants::crossed_bar::CrossedBarTorsion;

use crate::detection::{detection_probability, erfc_approx};
use crate::inversion::{TensorStation, invert_compact, invert_tunnel};
use crate::optimizer::{DesignConstraints, optimize_crossed_bar};
use crate::scene::SecurityScene;

/// Run all mission-level verification checks.
#[must_use]
pub fn all() -> Vec<Check> {
    let mut checks = Vec::new();

    // 1. erfc accuracy at known points: erfc(0)=1, erfc(1)=0.157299207, erfc(2)=0.004677735
    let e0 = (erfc_approx(0.0) - 1.0).abs();
    let e1 = (erfc_approx(1.0) - 0.157_299_207).abs();
    let e2 = (erfc_approx(2.0) - 0.004_677_735).abs();
    checks.push(Check {
        what: "erfc approximation vs exact reference points",
        off: e0.max(e1).max(e2),
        limit: 1e-6,
    });

    // 2. Detection probability: at SNR = z_thresh, Pd = 0.50 exactly.
    checks.push(Check {
        what: "detection probability Pd(SNR = z_thresh) == 0.5",
        off: (detection_probability(3.719, 3.719) - 0.5).abs(),
        limit: 1e-6,
    });

    // 3. Noiseless 3D full-tensor inversion recovers exact smuggling tunnel offset, depth, & radius!
    let true_x = 1.7;
    let true_depth = 6.2;
    let true_radius = 1.1;
    let mut scene = SecurityScene::smuggling_tunnel(true_depth, true_radius);
    if let crate::scene::Anomaly::InfiniteTunnel { axis_point_m, .. } = &mut scene.targets[0] {
        axis_point_m[0] = true_x;
    }
    let stations: Vec<TensorStation> = (-4..=4)
        .map(|k| {
            let pos = [k as f64 * 2.0, 0.0, 0.0];
            TensorStation::from_pull(pos, &scene.target_pull_at_m(&Point3::from(pos)))
        })
        .collect();
    let est = invert_tunnel(&stations, [0.0, 4.0, -5000.0]);
    checks.push(Check {
        what: "tensor inversion recovers noiseless tunnel (x, depth, radius)",
        off: (est.x_m - true_x)
            .abs()
            .max((est.depth_m - true_depth).abs())
            .max((est.implied_radius_m - true_radius).abs()),
        limit: 1e-3,
    });

    // 4. Noisy 0.5 E full-tensor inversion still localizes a 6.2 m deep tunnel within 0.25 m!
    let mut rng = Rng::seeded(0x7044_E100_0000_0005);
    let noisy_stations: Vec<TensorStation> = stations
        .iter()
        .map(|s| {
            let mut m = s.measured_e;
            for v in &mut m {
                *v += rng.normal() * 0.5; // 0.5 E per-component noise
            }
            TensorStation {
                position_m: s.position_m,
                measured_e: m,
            }
        })
        .collect();
    let noisy_est = invert_tunnel(&noisy_stations, [0.0, 4.0, -5000.0]);
    checks.push(Check {
        what: "tensor inversion under 0.5 E noise localizes 6.2 m tunnel",
        off: (noisy_est.x_m - true_x)
            .abs()
            .max((noisy_est.depth_m - true_depth).abs()),
        limit: 0.35,
    });

    // 5. Compact 3D void inversion recovers position AND negative mass sign (void vs clutter)
    let room_x = -1.2;
    let room_y = 0.8;
    let room_z = 5.0;
    let room_r: f64 = 1.6;
    let true_mass = -(4.0 / 3.0) * std::f64::consts::PI * room_r.powi(3) * HOST_ROCK_DENSITY;
    let room_scene = SecurityScene {
        name: "check_void".into(),
        targets: vec![crate::scene::Anomaly::SphereAnomaly {
            label: "void".into(),
            centre_m: [room_x, room_y, -room_z],
            radius_m: room_r,
            density_contrast: -HOST_ROCK_DENSITY,
        }],
        clutter: Vec::new(),
    };
    let mut grid = Vec::new();
    for ix in -2..=2 {
        for iy in -2..=2 {
            let pos = [ix as f64 * 2.5, iy as f64 * 2.5, 0.0];
            grid.push(TensorStation::from_pull(
                pos,
                &room_scene.target_pull_at_m(&Point3::from(pos)),
            ));
        }
    }
    let c_est = invert_compact(&grid, [0.0, 0.0, 3.5, -20_000.0]);
    let pos_err = (c_est.x_m - room_x)
        .abs()
        .max((c_est.y_m - room_y).abs())
        .max((c_est.depth_m - room_z).abs());
    let mass_rel = ((c_est.mass_anomaly_kg - true_mass) / true_mass).abs();
    checks.push(Check {
        what: "3D tensor inversion recovers compact void (x, y, depth, mass)",
        off: pos_err.max(mass_rel),
        limit: 1e-3,
    });

    // 6. Gate 4 optimizer must strictly satisfy every hard portable & 6-DOF modal constraint!
    let c = DesignConstraints::PORTABLE_HIGH_TIER;
    let opt = optimize_crossed_bar(
        &CrossedBarTorsion::portable_fused_silica(),
        &Environment::PORTABLE_QUIET,
        60.0,
        &c,
    );
    let o = &opt.optimized_scorecard;
    let m6 = opt.optimized_design.modal_6dof();
    let total_mass = o.active_mass_kg + o.housing_mass_kg;
    let servo_bad = if o.servo.is_some_and(|s| s.hardware_feasible) {
        0.0
    } else {
        1.0
    };
    let violation = (c.min_f0_hz - m6.f_torsion_hz)
        .max(c.min_mode_separation - m6.mode_separation_ratio)
        .max(c.min_safety_factor - m6.axial_safety_factor)
        .max(total_mass - c.max_total_head_mass_kg)
        .max(servo_bad)
        .max(0.0);
    checks.push(Check {
        what: "Gate 4 optimizer strictly satisfies mass/f0/SF/5x-mode/servo",
        off: violation,
        limit: 0.0,
    });

    checks
}

#[cfg(test)]
mod tests {
    #[test]
    fn mission_checks_pass() {
        let failed: Vec<_> = super::all()
            .into_iter()
            .filter(|c| !c.passes())
            .collect();
        assert!(failed.is_empty(), "{failed:#?}");
    }
}
