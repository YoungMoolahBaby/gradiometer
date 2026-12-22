//! Multi-station 3D full-tensor inversion (Levenberg-Marquardt) for tunnel and void localization.
//!
//! Turns noisy 5-component gradient tensor measurements `[Γ_xx, Γ_yy, Γ_xy, Γ_xz, Γ_yz]` along a
//! survey line into 3D position, burial depth, and signed mass anomaly (distinguishing negative
//! voids/tunnels from positive mass clutter like vehicles or dense contraband!).

use nalgebra::{DMatrix, DVector, Matrix3, Point3, Unit, Vector3};
use serde::{Deserialize, Serialize};

use grad_core::exact;
use grad_core::gravity::{EOTVOS, Pull, point_mass};
use grad_core::materials::HOST_ROCK_DENSITY;

/// One survey station measurement of the 5 independent tensor components, in Eötvös.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TensorStation {
    pub position_m: [f64; 3],
    /// `[Γ_xx, Γ_yy, Γ_xy, Γ_xz, Γ_yz]` in Eötvös.
    pub measured_e: [f64; 5],
}

impl TensorStation {
    #[must_use]
    pub fn from_pull(position_m: [f64; 3], pull: &Pull) -> Self {
        Self {
            position_m,
            measured_e: pull.independent_e(),
        }
    }
}

/// Recovered horizontal tunnel parameters (running along Y).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TunnelEstimate {
    /// Lateral centre offset `x`, m.
    pub x_m: f64,
    /// Burial depth below surface `z > 0` (axis at `-z`), m.
    pub depth_m: f64,
    /// Signed linear mass anomaly `λ = π R² Δρ`, kg/m (negative = void).
    pub linear_mass_kg_per_m: f64,
    /// Implied tunnel radius assuming `HOST_ROCK_DENSITY` void contrast, m.
    pub implied_radius_m: f64,
    /// Final RMS tensor fit residual, Eötvös.
    pub rms_residual_e: f64,
    pub iterations: usize,
}

/// Recovered 3D compact void / hidden room / contraband parameters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CompactEstimate {
    pub x_m: f64,
    pub y_m: f64,
    /// Depth below surface (`z > 0` => centre at `-z`), m.
    pub depth_m: f64,
    /// Signed mass anomaly `Δm`, kg (negative = void/room, positive = dense object/clutter).
    pub mass_anomaly_kg: f64,
    /// RMS tensor fit residual, Eötvös.
    pub rms_residual_e: f64,
    pub iterations: usize,
}

fn tunnel_forward_e(x_m: f64, depth_m: f64, lambda_kg_m: f64, station_m: [f64; 3]) -> [f64; 5] {
    // Use unit radius 1 m and scale density so π R² ρ = lambda_kg_m (exact outside cylinder)
    let rho = lambda_kg_m / std::f64::consts::PI;
    let axis_pt = Point3::new(x_m * 1e3, 0.0, -depth_m * 1e3);
    let p = Point3::new(
        station_m[0] * 1e3,
        station_m[1] * 1e3,
        station_m[2] * 1e3,
    );
    let axis = Unit::new_normalize(Vector3::y());
    // Clamp radius tiny enough that station is always outside
    let r_mm: f64 = 10.0;
    let rho_scaled = rho * (1000.0 / r_mm).powi(2);
    exact::infinite_cylinder(&axis_pt, &axis, r_mm, rho_scaled, &p).independent_e()
}

fn compact_forward_e(x_m: f64, y_m: f64, depth_m: f64, mass_kg: f64, station_m: [f64; 3]) -> [f64; 5] {
    let src = Point3::new(x_m * 1e3, y_m * 1e3, -depth_m * 1e3);
    let p = Point3::new(
        station_m[0] * 1e3,
        station_m[1] * 1e3,
        station_m[2] * 1e3,
    );
    point_mass(&src, mass_kg, &p).independent_e()
}

/// Invert a multi-station tensor survey for a horizontal tunnel along Y using Levenberg-Marquardt.
#[must_use]
pub fn invert_tunnel(stations: &[TensorStation], init: [f64; 3]) -> TunnelEstimate {
    let m = stations.len() * 5;
    let mut params = init; // [x_m, depth_m, lambda_kg_m]
    // Scale lambda in units of 1000 kg/m for clean conditioning
    params[2] /= 1000.0;
    let mut mu = 1e-2;
    let mut iters = 0;

    let eval_residuals = |p: &[f64; 3]| -> DVector<f64> {
        let mut r = DVector::zeros(m);
        for (i, st) in stations.iter().enumerate() {
            let pred = tunnel_forward_e(p[0], p[1].max(0.25), p[2] * 1000.0, st.position_m);
            for k in 0..5 {
                r[i * 5 + k] = pred[k] - st.measured_e[k];
            }
        }
        r
    };

    let mut r = eval_residuals(&params);
    let mut cost = r.norm_squared();

    for iter in 0..80 {
        iters = iter + 1;
        let mut jac = DMatrix::zeros(m, 3);
        let steps = [1e-4, 1e-4, 1e-4];
        for col in 0..3 {
            let mut p_plus = params;
            let mut p_minus = params;
            p_plus[col] += steps[col];
            p_minus[col] -= steps[col];
            let diff = (eval_residuals(&p_plus) - eval_residuals(&p_minus)) / (2.0 * steps[col]);
            jac.set_column(col, &diff);
        }

        let jtj = jac.transpose() * &jac;
        let g = jac.transpose() * &r;
        let mut lhs = jtj.clone();
        for d in 0..3 {
            lhs[(d, d)] += mu * jtj[(d, d)].max(1e-6);
        }
        let Some(delta) = lhs.lu().solve(&(-&g)) else {
            mu *= 10.0;
            continue;
        };

        let mut cand = params;
        for d in 0..3 {
            cand[d] += delta[d];
        }
        cand[1] = cand[1].clamp(0.3, 100.0);

        let r_cand = eval_residuals(&cand);
        let cost_cand = r_cand.norm_squared();
        if cost_cand < cost {
            let rel = (cost - cost_cand) / cost.max(1e-18);
            params = cand;
            r = r_cand;
            cost = cost_cand;
            mu = (mu * 0.3).max(1e-9);
            if rel < 1e-12 && delta.norm() < 1e-7 {
                break;
            }
        } else {
            mu *= 5.0;
        }
    }

    let lambda = params[2] * 1000.0;
    let implied_radius_m = (lambda.abs() / (std::f64::consts::PI * HOST_ROCK_DENSITY)).sqrt();
    TunnelEstimate {
        x_m: params[0],
        depth_m: params[1],
        linear_mass_kg_per_m: lambda,
        implied_radius_m,
        rms_residual_e: (cost / m as f64).sqrt(),
        iterations: iters,
    }
}

/// Invert a multi-station 3D tensor survey for a compact void/room/contraband mass anomaly.
#[must_use]
pub fn invert_compact(stations: &[TensorStation], init: [f64; 4]) -> CompactEstimate {
    let m = stations.len() * 5;
    let mut params = init; // [x, y, depth, mass_tonnes]
    params[3] /= 1000.0;
    let mut mu = 1e-2;
    let mut iters = 0;

    let eval_residuals = |p: &[f64; 4]| -> DVector<f64> {
        let mut r = DVector::zeros(m);
        for (i, st) in stations.iter().enumerate() {
            let pred = compact_forward_e(p[0], p[1], p[2].max(0.25), p[3] * 1000.0, st.position_m);
            for k in 0..5 {
                r[i * 5 + k] = pred[k] - st.measured_e[k];
            }
        }
        r
    };

    let mut r = eval_residuals(&params);
    let mut cost = r.norm_squared();

    for iter in 0..100 {
        iters = iter + 1;
        let mut jac = DMatrix::zeros(m, 4);
        let steps = [1e-4, 1e-4, 1e-4, 1e-4];
        for col in 0..4 {
            let mut p_plus = params;
            let mut p_minus = params;
            p_plus[col] += steps[col];
            p_minus[col] -= steps[col];
            let diff = (eval_residuals(&p_plus) - eval_residuals(&p_minus)) / (2.0 * steps[col]);
            jac.set_column(col, &diff);
        }

        let jtj = jac.transpose() * &jac;
        let g = jac.transpose() * &r;
        let mut lhs = jtj.clone();
        for d in 0..4 {
            lhs[(d, d)] += mu * jtj[(d, d)].max(1e-6);
        }
        let Some(delta) = lhs.lu().solve(&(-&g)) else {
            mu *= 10.0;
            continue;
        };

        let mut cand = params;
        for d in 0..4 {
            cand[d] += delta[d];
        }
        cand[2] = cand[2].clamp(0.3, 100.0);

        let r_cand = eval_residuals(&cand);
        let cost_cand = r_cand.norm_squared();
        if cost_cand < cost {
            let rel = (cost - cost_cand) / cost.max(1e-18);
            params = cand;
            r = r_cand;
            cost = cost_cand;
            mu = (mu * 0.3).max(1e-9);
            if rel < 1e-12 && delta.norm() < 1e-7 {
                break;
            }
        } else {
            mu *= 5.0;
        }
    }

    CompactEstimate {
        x_m: params[0],
        y_m: params[1],
        depth_m: params[2],
        mass_anomaly_kg: params[3] * 1000.0,
        rms_residual_e: (cost / m as f64).sqrt(),
        iterations: iters,
    }
}

/// Helper: verify tensor symmetry/tracelessness of an arbitrary 3x3 Eötvös matrix.
#[must_use]
pub fn tensor_from_independent(comp: [f64; 5]) -> Matrix3<f64> {
    let gzz = -(comp[0] + comp[1]);
    Matrix3::new(
        comp[0], comp[2], comp[3],
        comp[2], comp[1], comp[4],
        comp[3], comp[4], gzz,
    ) * EOTVOS
}
