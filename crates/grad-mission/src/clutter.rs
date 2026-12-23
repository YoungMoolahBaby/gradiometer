//! Layer 2C: Clutter-robust multi-target full-tensor 3D inversion, Variable-Projection background
//! rejection, exact Fisher / Cramér-Rao 1σ uncertainty bounds, and GLRT threat classification.
//!
//! Solves the real-world security problem: separating a buried smuggling tunnel or hidden room
//! (`Δρ < 0`, `z > 0`) from:
//! - Arbitrarily large constant regional/hillside/building background tensors (`B_0 ∈ ℝ^5`)
//! - Unmodeled compact positive-mass surface clutter (parked vehicles, equipment, operators).

use nalgebra::{DMatrix, DVector, Matrix5, Point3, Unit, Vector3, Vector5};
use serde::{Deserialize, Serialize};

use grad_core::exact;
use grad_core::gravity::point_mass;
use grad_core::materials::HOST_ROCK_DENSITY;
use grad_core::triaxial::{ChamberTriad, build_observation_matrix};

use crate::inversion::TensorStation;

/// Exact 1σ Cramér-Rao Lower Bound (CRLB) uncertainty on recovered tunnel parameters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TunnelCrlb {
    /// 1σ lateral position uncertainty, m.
    pub sigma_x_m: f64,
    /// 1σ burial depth uncertainty, m.
    pub sigma_depth_m: f64,
    /// 1σ linear mass deficit uncertainty, kg/m.
    pub sigma_lambda_kg_m: f64,
    /// 1σ implied tunnel radius uncertainty (via delta method), m.
    pub sigma_radius_m: f64,
}

/// Recovered surface/near-field clutter object from joint multi-target inversion.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ClutterEstimate {
    pub x_m: f64,
    pub y_m: f64,
    /// Elevation `z_m` (+ above surface, - below surface), m.
    pub z_m: f64,
    /// Signed mass anomaly, kg (positive = vehicle/wall/person).
    pub mass_kg: f64,
}

/// Security threat verdict from GLRT model comparison (clutter-only vs tunnel+clutter).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThreatClass {
    /// No significant anomaly above background/noise.
    Clear,
    /// Anomaly explained purely by positive-mass surface clutter (vehicle/person/equipment).
    SurfaceClutterOnly,
    /// Statistically significant negative-mass subterranean tunnel/void detected.
    SubterraneanTunnel,
}

/// Result of clutter-robust joint inversion (tunnel + compact clutter + 5-comp background).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClutterRobustResult {
    pub threat: ThreatClass,
    /// Recovered tunnel parameters (valid when `threat == SubterraneanTunnel`).
    pub tunnel_x_m: f64,
    pub tunnel_depth_m: f64,
    pub tunnel_lambda_kg_m: f64,
    pub tunnel_radius_m: f64,
    /// Exact 1σ Fisher / Cramér-Rao uncertainties at `noise_sigma_e`.
    pub crlb: TunnelCrlb,
    /// Recovered compact clutter object (if modeled).
    pub clutter: ClutterEstimate,
    /// Estimated 5-component regional/terrain background tensor `[Γ_xx, Γ_yy, Γ_xy, Γ_xz, Γ_yz]`, E.
    pub background_e: [f64; 5],
    /// Fit RMS under clutter-only null hypothesis `H0`, E.
    pub null_clutter_rms_e: f64,
    /// Fit RMS under joint tunnel + clutter hypothesis `H1`, E.
    pub joint_rms_e: f64,
    /// Generalized Likelihood Ratio Test statistic `Δχ² = (SSR_0 - SSR_1) / σ²`.
    pub glrt_delta_chi2: f64,
    pub iterations: usize,
}

fn tunnel_5_e(x_m: f64, depth_m: f64, lambda_kg_m: f64, st_m: [f64; 3]) -> [f64; 5] {
    let rho = lambda_kg_m / std::f64::consts::PI;
    let axis_pt = Point3::new(x_m * 1e3, 0.0, -depth_m * 1e3);
    let p = Point3::new(st_m[0] * 1e3, st_m[1] * 1e3, st_m[2] * 1e3);
    let axis = Unit::new_normalize(Vector3::y());
    let r_mm: f64 = 10.0;
    let rho_scaled = rho * (1000.0 / r_mm).powi(2);
    exact::infinite_cylinder(&axis_pt, &axis, r_mm, rho_scaled, &p).independent_e()
}

fn point_5_e(x_m: f64, y_m: f64, z_m: f64, mass_kg: f64, st_m: [f64; 3]) -> [f64; 5] {
    let src = Point3::new(x_m * 1e3, y_m * 1e3, z_m * 1e3);
    let p = Point3::new(st_m[0] * 1e3, st_m[1] * 1e3, st_m[2] * 1e3);
    point_mass(&src, mass_kg, &p).independent_e()
}

/// Variable-projection background subtraction: given predicted station tensors `pred[i][0..5]`,
/// computes the exact least-squares constant 5-component regional background `B_0` and returns
/// `(residuals_vec, B_0)`.
fn varpro_residuals(stations: &[TensorStation], pred: &[[f64; 5]]) -> (DVector<f64>, [f64; 5]) {
    let n = stations.len();
    let mut bg = [0.0; 5];
    for (st, pr) in stations.iter().zip(pred.iter()) {
        for k in 0..5 {
            bg[k] += st.measured_e[k] - pr[k];
        }
    }
    for b in &mut bg {
        *b /= n as f64;
    }
    let mut r = DVector::zeros(n * 5);
    for (i, (st, pr)) in stations.iter().zip(pred.iter()).enumerate() {
        for k in 0..5 {
            r[i * 5 + k] = (pr[k] + bg[k]) - st.measured_e[k];
        }
    }
    (r, bg)
}

/// Exact `5×5` Generalized Least Squares precision weight matrix `W = H^T H` for a `54.74°`
/// cube-corner 3-axis full-tensor gradiometer whose 6 local quadrupole channels have i.i.d. noise
/// `σ_ch² I_6`. Accounts for exact inter-component noise correlations in world `[Γ_xx, Γ_yy, Γ_xy, Γ_xz, Γ_yz]`.
#[must_use]
pub fn cube_corner_weight_matrix() -> Matrix5<f64> {
    let h = build_observation_matrix(&ChamberTriad::cube_corner_triads());
    h.transpose() * h
}

/// Compute exact Fisher / Cramér-Rao 1σ uncertainties for a horizontal tunnel `(x, depth, λ)`
/// observed at `stations` under an arbitrary symmetric positive-definite `5×5` per-station
/// precision weight matrix `weight_5x5` (e.g. `W = H^T H` for cube-corner 6-channel GLS, or
/// `I_5` for isotropic world-component noise) and channel noise `noise_sigma_e` (Eötvös),
/// accounting for an unknown constant 5-component regional background tensor (marginalized via
/// station mean-centering, which remains exact for any constant SPD `W`).
#[must_use]
pub fn tunnel_crlb_weighted(
    stations: &[TensorStation],
    x_m: f64,
    depth_m: f64,
    lambda_kg_m: f64,
    weight_5x5: &Matrix5<f64>,
    noise_sigma_e: f64,
    marginalize_background: bool,
) -> TunnelCrlb {
    let n = stations.len();
    let m = n * 5;
    let mut jac = DMatrix::zeros(m, 3);
    let steps = [1e-4, 1e-4, 1e-1]; // m, m, kg/m

    let eval_model = |x: f64, z: f64, lam: f64| -> DVector<f64> {
        let mut pred: Vec<[f64; 5]> = stations
            .iter()
            .map(|st| tunnel_5_e(x, z, lam, st.position_m))
            .collect();
        if marginalize_background {
            let mut mean = [0.0; 5];
            for p in &pred {
                for k in 0..5 {
                    mean[k] += p[k] / n as f64;
                }
            }
            for p in &mut pred {
                for k in 0..5 {
                    p[k] -= mean[k];
                }
            }
        }
        let mut v = DVector::zeros(m);
        for (i, p) in pred.iter().enumerate() {
            for k in 0..5 {
                v[i * 5 + k] = p[k];
            }
        }
        v
    };

    for col in 0..3 {
        let mut dp = [0.0; 3];
        dp[col] = steps[col];
        let f_plus = eval_model(x_m + dp[0], depth_m + dp[1], lambda_kg_m + dp[2]);
        let f_minus = eval_model(x_m - dp[0], depth_m - dp[1], lambda_kg_m - dp[2]);
        let diff = (f_plus - f_minus) / (2.0 * steps[col]);
        jac.set_column(col, &diff);
    }

    // Exact GLS Fisher matrix: F = (1/σ²) Σ_i J_i^T W J_i
    let mut jtwj = nalgebra::Matrix3::<f64>::zeros();
    for i in 0..n {
        let mut cols = [Vector5::<f64>::zeros(); 3];
        for c in 0..3 {
            for k in 0..5 {
                cols[c][k] = jac[(i * 5 + k, c)];
            }
        }
        for a in 0..3 {
            let w_ja = weight_5x5 * cols[a];
            for b in a..3 {
                let v = cols[b].dot(&w_ja);
                jtwj[(a, b)] += v;
                if a != b {
                    jtwj[(b, a)] += v;
                }
            }
        }
    }

    let cov = jtwj
        .try_inverse()
        .expect("Fisher information matrix should be nonsingular for multi-station survey")
        * (noise_sigma_e * noise_sigma_e);

    let sigma_x_m = cov[(0, 0)].max(0.0).sqrt();
    let sigma_depth_m = cov[(1, 1)].max(0.0).sqrt();
    let sigma_lambda_kg_m = cov[(2, 2)].max(0.0).sqrt();
    // Delta method: R = sqrt(|λ| / (π ρ)) => |dR/dλ| = 1 / (2 π ρ R)
    let r = (lambda_kg_m.abs() / (std::f64::consts::PI * HOST_ROCK_DENSITY))
        .sqrt()
        .max(1e-3);
    let sigma_radius_m = sigma_lambda_kg_m / (2.0 * std::f64::consts::PI * HOST_ROCK_DENSITY * r);

    TunnelCrlb {
        sigma_x_m,
        sigma_depth_m,
        sigma_lambda_kg_m,
        sigma_radius_m,
    }
}

/// Compute exact Fisher / Cramér-Rao 1σ uncertainties for a horizontal tunnel `(x, depth, λ)`
/// observed at `stations` with isotropic per-component Gaussian noise `noise_sigma_e` (in Eötvös),
/// accounting for an unknown constant 5-component regional background tensor (marginalized via
/// variable projection).
#[must_use]
pub fn tunnel_crlb(
    stations: &[TensorStation],
    x_m: f64,
    depth_m: f64,
    lambda_kg_m: f64,
    noise_sigma_e: f64,
    marginalize_background: bool,
) -> TunnelCrlb {
    tunnel_crlb_weighted(
        stations,
        x_m,
        depth_m,
        lambda_kg_m,
        &Matrix5::identity(),
        noise_sigma_e,
        marginalize_background,
    )
}

/// Invert a survey for a horizontal tunnel `(x, depth, λ)` PLUS an arbitrary unknown 5-component
/// regional/hillside/building background tensor `B_0` (exact Variable Projection), returning
/// `(x_m, depth_m, lambda_kg_m, background_e, rms_e, iterations)`.
#[must_use]
pub fn invert_tunnel_with_background(
    stations: &[TensorStation],
    init: [f64; 3],
) -> (f64, f64, f64, [f64; 5], f64, usize) {
    let m = stations.len() * 5;
    let mut p = [init[0], init[1], init[2] / 1000.0];
    let mut mu = 1e-2;
    let mut iters = 0;

    let eval = |q: &[f64; 3]| -> (DVector<f64>, [f64; 5]) {
        let pred: Vec<[f64; 5]> = stations
            .iter()
            .map(|st| tunnel_5_e(q[0], q[1].max(0.3), q[2] * 1000.0, st.position_m))
            .collect();
        varpro_residuals(stations, &pred)
    };

    let (mut r, mut bg) = eval(&p);
    let mut cost = r.norm_squared();

    for iter in 0..80 {
        iters = iter + 1;
        let mut jac = DMatrix::zeros(m, 3);
        let step = 1e-4;
        for col in 0..3 {
            let mut pp = p;
            let mut pm = p;
            pp[col] += step;
            pm[col] -= step;
            let diff = (eval(&pp).0 - eval(&pm).0) / (2.0 * step);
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
        let mut cand = p;
        for d in 0..3 {
            cand[d] += delta[d];
        }
        cand[1] = cand[1].clamp(0.4, 80.0);
        let (rc, bgc) = eval(&cand);
        let cc = rc.norm_squared();
        if cc < cost {
            let rel = (cost - cc) / cost.max(1e-18);
            p = cand;
            r = rc;
            bg = bgc;
            cost = cc;
            mu = (mu * 0.3).max(1e-9);
            if rel < 1e-12 && delta.norm() < 1e-7 {
                break;
            }
        } else {
            mu *= 5.0;
        }
    }

    (p[0], p[1], p[2] * 1000.0, bg, (cost / m as f64).sqrt(), iters)
}

/// Fit the clutter-only null hypothesis `H0`: one compact positive-mass surface clutter object
/// `(x_c, y_c, z_c, mass_c > 0)` + arbitrary 5-component regional background `B_0`.
fn fit_clutter_only(
    stations: &[TensorStation],
    init_clutter: [f64; 4],
) -> (ClutterEstimate, [f64; 5], f64) {
    let m = stations.len() * 5;
    let mut p = [
        init_clutter[0],
        init_clutter[1],
        init_clutter[2],
        init_clutter[3] / 1000.0, // tonnes
    ];
    let mut mu = 1e-2;

    let eval = |q: &[f64; 4]| -> (DVector<f64>, [f64; 5]) {
        let pred: Vec<[f64; 5]> = stations
            .iter()
            .map(|st| {
                // Keep clutter safely outside every station by enforcing |y_c| or elevation distance
                point_5_e(q[0], q[1], q[2], q[3] * 1000.0, st.position_m)
            })
            .collect();
        varpro_residuals(stations, &pred)
    };

    let (mut r, mut bg) = eval(&p);
    let mut cost = r.norm_squared();

    for _ in 0..80 {
        let mut jac = DMatrix::zeros(m, 4);
        let step = 1e-4;
        for col in 0..4 {
            let mut pp = p;
            let mut pm = p;
            pp[col] += step;
            pm[col] -= step;
            let diff = (eval(&pp).0 - eval(&pm).0) / (2.0 * step);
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
        let mut cand = p;
        for d in 0..4 {
            cand[d] += delta[d];
        }
        // Surface clutter constraint: non-negative mass, near/above surface (`z in [-0.5, 4.0] m`)
        cand[2] = cand[2].clamp(-0.5, 4.0);
        cand[3] = cand[3].clamp(0.0, 50.0);
        // Avoid colliding with survey stations on the line
        if stations.iter().any(|st| {
            let dx = cand[0] - st.position_m[0];
            let dy = cand[1] - st.position_m[1];
            let dz = cand[2] - st.position_m[2];
            dx * dx + dy * dy + dz * dz < 0.64
        }) {
            mu *= 5.0;
            continue;
        }
        let (rc, bgc) = eval(&cand);
        let cc = rc.norm_squared();
        if cc < cost {
            let rel = (cost - cc) / cost.max(1e-18);
            p = cand;
            r = rc;
            bg = bgc;
            cost = cc;
            mu = (mu * 0.3).max(1e-9);
            if rel < 1e-12 && delta.norm() < 1e-7 {
                break;
            }
        } else {
            mu *= 5.0;
        }
    }

    (
        ClutterEstimate {
            x_m: p[0],
            y_m: p[1],
            z_m: p[2],
            mass_kg: p[3] * 1000.0,
        },
        bg,
        cost,
    )
}

/// Jointly invert a 2D/3D full-tensor survey for:
/// - A buried horizontal tunnel `(x_t, depth_t, λ_t)`
/// - An unknown near-field positive-mass clutter object `(x_c, y_c, z_c, m_c)` (e.g. parked SUV)
/// - An arbitrary unknown 5-component regional/terrain background tensor `B_0`
///
/// Compares `H1` (tunnel + clutter + background) against `H0` (clutter + background only) via
/// exact Generalized Likelihood Ratio Test (`Δχ²`) and computes exact Fisher/CRLB 1σ bounds!
#[must_use]
pub fn invert_tunnel_and_clutter(
    stations: &[TensorStation],
    init_tunnel: [f64; 3],
    init_clutter: [f64; 4],
    noise_sigma_e: f64,
) -> ClutterRobustResult {
    let m = stations.len() * 5;

    // 1. Fit null hypothesis H0 (surface clutter + background, NO tunnel)
    let (h0_clutter, h0_bg, ssr_0) = fit_clutter_only(stations, init_clutter);

    // 2. Fit joint hypothesis H1 (tunnel + surface clutter + variable-projected background)
    let mut p = [
        init_tunnel[0],
        init_tunnel[1],
        init_tunnel[2] / 1000.0, // tonnes/m
        init_clutter[0],
        init_clutter[1],
        init_clutter[2],
        init_clutter[3] / 1000.0, // tonnes
    ];
    let mut mu = 1e-2;
    let mut iters = 0;

    let eval = |q: &[f64; 7]| -> (DVector<f64>, [f64; 5]) {
        let pred: Vec<[f64; 5]> = stations
            .iter()
            .map(|st| {
                let t5 = tunnel_5_e(q[0], q[1].max(0.5), q[2] * 1000.0, st.position_m);
                let c5 = point_5_e(q[3], q[4], q[5], q[6] * 1000.0, st.position_m);
                [
                    t5[0] + c5[0],
                    t5[1] + c5[1],
                    t5[2] + c5[2],
                    t5[3] + c5[3],
                    t5[4] + c5[4],
                ]
            })
            .collect();
        varpro_residuals(stations, &pred)
    };

    let (mut r, mut bg) = eval(&p);
    let mut cost = r.norm_squared();

    for iter in 0..100 {
        iters = iter + 1;
        let mut jac = DMatrix::zeros(m, 7);
        let step = 1e-4;
        for col in 0..7 {
            let mut pp = p;
            let mut pm = p;
            pp[col] += step;
            pm[col] -= step;
            let diff = (eval(&pp).0 - eval(&pm).0) / (2.0 * step);
            jac.set_column(col, &diff);
        }
        let jtj = jac.transpose() * &jac;
        let g = jac.transpose() * &r;
        let mut lhs = jtj.clone();
        for d in 0..7 {
            lhs[(d, d)] += mu * jtj[(d, d)].max(1e-6);
        }
        let Some(delta) = lhs.lu().solve(&(-&g)) else {
            mu *= 10.0;
            continue;
        };
        let mut cand = p;
        for d in 0..7 {
            cand[d] += delta[d];
        }
        cand[1] = cand[1].clamp(1.0, 60.0); // buried tunnel depth
        cand[2] = cand[2].clamp(-200.0, 0.0); // void must have non-positive mass deficit
        cand[5] = cand[5].clamp(-0.5, 4.0); // surface clutter elevation
        cand[6] = cand[6].clamp(0.0, 50.0); // surface clutter positive mass

        if stations.iter().any(|st| {
            let dx = cand[3] - st.position_m[0];
            let dy = cand[4] - st.position_m[1];
            let dz = cand[5] - st.position_m[2];
            dx * dx + dy * dy + dz * dz < 0.64
        }) {
            mu *= 5.0;
            continue;
        }

        let (rc, bgc) = eval(&cand);
        let cc = rc.norm_squared();
        if cc < cost {
            let rel = (cost - cc) / cost.max(1e-18);
            p = cand;
            r = rc;
            bg = bgc;
            cost = cc;
            mu = (mu * 0.3).max(1e-9);
            if rel < 1e-12 && delta.norm() < 1e-7 {
                break;
            }
        } else {
            mu *= 5.0;
        }
    }

    let sigma2 = (noise_sigma_e * noise_sigma_e).max(1e-12);
    let glrt_delta_chi2 = ((ssr_0 - cost).max(0.0)) / sigma2;
    let lambda = p[2] * 1000.0;
    let radius = (lambda.abs() / (std::f64::consts::PI * HOST_ROCK_DENSITY)).sqrt();

    // 3-DOF chi-squared threshold for P_fa < 1e-6 is Δχ² >= 30.0 (exact: χ²_3(1-1e-6) = 30.66)
    // Plus physical void constraint: implied radius >= 0.25 m (λ <= -490 kg/m)
    let threat = if glrt_delta_chi2 >= 32.0 && lambda < -490.0 {
        ThreatClass::SubterraneanTunnel
    } else if h0_clutter.mass_kg > 20.0 {
        ThreatClass::SurfaceClutterOnly
    } else {
        ThreatClass::Clear
    };

    let crlb = tunnel_crlb(
        stations,
        p[0],
        p[1],
        lambda.min(-500.0),
        noise_sigma_e,
        true,
    );

    let (out_clutter, out_bg) = if threat == ThreatClass::SubterraneanTunnel {
        (
            ClutterEstimate {
                x_m: p[3],
                y_m: p[4],
                z_m: p[5],
                mass_kg: p[6] * 1000.0,
            },
            bg,
        )
    } else {
        (h0_clutter, h0_bg)
    };

    ClutterRobustResult {
        threat,
        tunnel_x_m: p[0],
        tunnel_depth_m: p[1],
        tunnel_lambda_kg_m: lambda,
        tunnel_radius_m: radius,
        crlb,
        clutter: out_clutter,
        background_e: out_bg,
        null_clutter_rms_e: (ssr_0 / m as f64).sqrt(),
        joint_rms_e: (cost / m as f64).sqrt(),
        glrt_delta_chi2,
        iterations: iters,
    }
}
