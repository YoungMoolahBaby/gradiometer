//! Layer 5A: Arbitrary-azimuth / dipping / finite-length 3D tunnel inversion and multi-hypothesis
//! BIC/GLRT threat classification on 2D areal full-tensor security grids.
//!
//! Moves beyond 1D known-azimuth infinite-cylinder traverses to real field security operations:
//! - Unknown azimuth `φ ∈ [0, π)` and dip `δ` via global coarse azimuth search + VarPro LM.
//! - Finite-length stopped/terminated tunnel endpoints via `exact::tunnel_segment`.
//! - 5-way Bayesian/BIC multi-hypothesis classifier (Clear vs Shallow Utility Pipe vs Deep
//!   Smuggling Tunnel vs Hidden Room/Bunker vs High-Z Contraband / Surface Clutter) with exact
//!   Variable Projection background rejection (`B_0 ∈ ℝ^5`).

use std::f64::consts::PI;

use nalgebra::{DMatrix, DVector, Point3, Unit, Vector3};
use serde::{Deserialize, Serialize};

use grad_core::exact;
use grad_core::gravity::point_mass;
use grad_core::materials::HOST_ROCK_DENSITY;

use crate::inversion::TensorStation;

/// Recovered arbitrary-azimuth & dipping 3D tunnel parameters (VarPro background marginalized).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ArbitraryTunnelEstimate {
    /// Perpendicular horizontal offset `s_perp` along `(cos φ, -sin φ, 0)`, m.
    pub perp_offset_m: f64,
    /// Burial depth `z > 0` at the reference axis point, m.
    pub depth_m: f64,
    /// Recovered tunnel strike azimuth `φ ∈ [0, π)` (`0` = along +Y, `π/2` = along +X), rad.
    pub azimuth_rad: f64,
    /// Recovered tunnel dip angle `δ` (`> 0` dips downward along strike), rad.
    pub dip_rad: f64,
    /// Signed linear mass anomaly `λ = π R² Δρ`, kg/m (`< 0` = void).
    pub linear_mass_kg_m: f64,
    /// Implied tunnel radius assuming `HOST_ROCK_DENSITY` void contrast, m.
    pub implied_radius_m: f64,
    /// Estimated constant 5-component regional background tensor, E.
    pub background_e: [f64; 5],
    /// Final RMS fit residual across all `5 * N` measurements, E.
    pub rms_residual_e: f64,
    pub iterations: usize,
}

/// Recovered finite-length horizontal tunnel segment (localizes termination endpoints!).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FiniteTunnelEstimate {
    pub centre_x_m: f64,
    pub centre_y_m: f64,
    pub depth_m: f64,
    pub azimuth_rad: f64,
    pub half_length_m: f64,
    pub linear_mass_kg_m: f64,
    pub implied_radius_m: f64,
    pub background_e: [f64; 5],
    pub rms_residual_e: f64,
    pub iterations: usize,
}

/// Compact 3D anomaly estimate with Variable-Projection regional background rejection.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CompactVarProEstimate {
    pub x_m: f64,
    pub y_m: f64,
    /// Signed vertical coordinate `z_m` (`< 0` buried below ground, `> 0` above ground), m.
    pub z_m: f64,
    pub mass_kg: f64,
    pub background_e: [f64; 5],
    pub rms_residual_e: f64,
    pub iterations: usize,
}

/// Six-way operational security threat classification hypothesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MultiHypClass {
    /// Background / sensor noise only (no significant anomaly).
    BackgroundOnly,
    /// Shallow small-diameter utility conduit / water pipe (`depth <= 2.4 m`, `r <= 0.55 m`).
    ShallowUtilityPipe,
    /// Deep or large-bore smuggling tunnel (arbitrary azimuth & dip, extends across grid).
    DeepSmugglingTunnel,
    /// Terminated / stopped finite-length smuggling tunnel (`2.5 <= half_length <= 12 m`).
    StoppedFiniteTunnel,
    /// Compact subterranean hidden room / bunker / vault (`mass < 0`).
    HiddenRoomVoid,
    /// Buried shielded high-Z contraband (`mass > 0`, `z < -0.5 m`).
    BuriedHighZContraband,
    /// Above-ground / surface positive-mass clutter (vehicle / equipment, `mass > 0`, `z >= -0.5 m`).
    SurfaceClutter,
}

/// Score of one candidate physical hypothesis in the multi-hypothesis BIC/GLRT comparison.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HypothesisScore {
    pub class: MultiHypClass,
    pub rms_e: f64,
    pub chi2: f64,
    pub bic: f64,
    pub posterior_prob: f64,
}

/// Complete multi-hypothesis classification & 3D localization output for a 2D areal grid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiHypResult {
    pub winner: MultiHypClass,
    pub winner_posterior: f64,
    /// GLRT statistic `Δχ² = χ²(H0) - χ²(winner)` against pure background.
    pub glrt_vs_null: f64,
    pub scores: Vec<HypothesisScore>,
    pub best_tunnel: ArbitraryTunnelEstimate,
    pub best_finite_tunnel: FiniteTunnelEstimate,
    pub best_void: CompactVarProEstimate,
    pub best_positive: CompactVarProEstimate,
}

/// Generate a flat 2D areal grid of station coordinates centered at the origin (`nx × ny`).
#[must_use]
pub fn make_2d_grid_positions(nx: usize, ny: usize, spacing_m: f64) -> Vec<[f64; 3]> {
    let mut pts = Vec::with_capacity(nx * ny);
    let ox = 0.5 * (nx.saturating_sub(1)) as f64 * spacing_m;
    let oy = 0.5 * (ny.saturating_sub(1)) as f64 * spacing_m;
    for ix in 0..nx {
        for iy in 0..ny {
            pts.push([ix as f64 * spacing_m - ox, iy as f64 * spacing_m - oy, 0.0]);
        }
    }
    pts
}

fn wrap_azimuth(phi: f64) -> f64 {
    let mut a = phi % PI;
    if a < 0.0 {
        a += PI;
    }
    a
}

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

fn arbitrary_tunnel_5_e(
    s_perp: f64,
    depth_m: f64,
    az: f64,
    dip: f64,
    lambda_kg_m: f64,
    st_m: [f64; 3],
) -> [f64; 5] {
    let (sa, ca) = az.sin_cos();
    let (sd, cd) = dip.sin_cos();
    let axis_pt = Point3::new(s_perp * ca * 1e3, -s_perp * sa * 1e3, -depth_m * 1e3);
    let axis = Unit::new_normalize(Vector3::new(sa * cd, ca * cd, -sd));
    let p = Point3::new(st_m[0] * 1e3, st_m[1] * 1e3, st_m[2] * 1e3);
    let r_mm: f64 = 10.0;
    let rho = (lambda_kg_m / PI) * (1000.0 / r_mm).powi(2);
    exact::infinite_cylinder(&axis_pt, &axis, r_mm, rho, &p).independent_e()
}

fn finite_tunnel_5_e(
    cx: f64,
    cy: f64,
    depth_m: f64,
    az: f64,
    half_len_m: f64,
    lambda_kg_m: f64,
    st_m: [f64; 3],
) -> [f64; 5] {
    let (sa, ca) = az.sin_cos();
    let centre = Point3::new(cx * 1e3, cy * 1e3, -depth_m * 1e3);
    let axis = Unit::new_normalize(Vector3::new(sa, ca, 0.0));
    let p = Point3::new(st_m[0] * 1e3, st_m[1] * 1e3, st_m[2] * 1e3);
    let r_mm: f64 = 10.0;
    let rho = (lambda_kg_m / PI) * (1000.0 / r_mm).powi(2);
    exact::tunnel_segment(&centre, &axis, r_mm, half_len_m * 1e3, rho, &p).independent_e()
}

fn compact_5_e(x: f64, y: f64, z: f64, mass_kg: f64, st_m: [f64; 3]) -> [f64; 5] {
    let src = Point3::new(x * 1e3, y * 1e3, z * 1e3);
    let p = Point3::new(st_m[0] * 1e3, st_m[1] * 1e3, st_m[2] * 1e3);
    point_mass(&src, mass_kg, &p).independent_e()
}

/// Optimal linear least-squares amplitude `λ` (given fixed geometry) with VarPro background removed.
fn optimal_linear_scale(stations: &[TensorStation], unit_pred: &[[f64; 5]]) -> (f64, f64) {
    let n = stations.len() as f64;
    let mut mean_d = [0.0; 5];
    let mut mean_u = [0.0; 5];
    for (st, u) in stations.iter().zip(unit_pred.iter()) {
        for k in 0..5 {
            mean_d[k] += st.measured_e[k] / n;
            mean_u[k] += u[k] / n;
        }
    }
    let mut num = 0.0;
    let mut den = 0.0;
    for (st, u) in stations.iter().zip(unit_pred.iter()) {
        for k in 0..5 {
            let dc = st.measured_e[k] - mean_d[k];
            let uc = u[k] - mean_u[k];
            num += uc * dc;
            den += uc * uc;
        }
    }
    if den < 1e-18 {
        return (0.0, f64::INFINITY);
    }
    let alpha = num / den;
    let mut ssr = 0.0;
    for (st, u) in stations.iter().zip(unit_pred.iter()) {
        for k in 0..5 {
            let err = alpha * (u[k] - mean_u[k]) - (st.measured_e[k] - mean_d[k]);
            ssr += err * err;
        }
    }
    (alpha, ssr)
}

/// Invert a 2D full-tensor survey for an arbitrary-azimuth & dipping 3D tunnel (with exact VarPro
/// constant regional background rejection). Uses global multi-start azimuth+depth coarse search
/// followed by 5-DOF Levenberg-Marquardt polish.
#[must_use]
pub fn invert_arbitrary_tunnel(
    stations: &[TensorStation],
    depth_bounds_m: (f64, f64),
    allow_dip: bool,
) -> ArbitraryTunnelEstimate {
    let m = stations.len() * 5;
    let (z_min, z_max) = depth_bounds_m;

    // 1. Fast global coarse scan over azimuth (6 angles) x offset (-6..6 m) x depth
    let mut best_seed = [0.0, 0.5 * (z_min + z_max), 0.0, 0.0, -5.0]; // lambda in tonnes/m
    let mut best_ssr = f64::INFINITY;
    let depths = [
        z_min.max(0.8),
        (z_min + 0.35 * (z_max - z_min)).min(8.0),
        (z_min + 0.70 * (z_max - z_min)).min(15.0),
    ];
    for ia in 0..6 {
        let az = ia as f64 * (PI / 6.0);
        for &s_perp in &[-5.0, -2.5, 0.0, 2.5, 5.0] {
            for &depth in &depths {
                if depth < z_min || depth > z_max {
                    continue;
                }
                let unit_pred: Vec<[f64; 5]> = stations
                    .iter()
                    .map(|st| arbitrary_tunnel_5_e(s_perp, depth, az, 0.0, 1000.0, st.position_m))
                    .collect();
                let (alpha, ssr) = optimal_linear_scale(stations, &unit_pred);
                if alpha < 0.0 && ssr < best_ssr {
                    best_ssr = ssr;
                    best_seed = [s_perp, depth, az, 0.0, alpha];
                }
            }
        }
    }

    // 2. Full VarPro Levenberg-Marquardt polish (4 or 5 DOF)
    let dof = if allow_dip { 5 } else { 4 };
    let mut p = best_seed;
    let mut mu = 1e-2;
    let mut iters = 0usize;

    let eval = |q: &[f64; 5]| -> (DVector<f64>, [f64; 5]) {
        let dip = if allow_dip { q[3] } else { 0.0 };
        let pred: Vec<[f64; 5]> = stations
            .iter()
            .map(|st| arbitrary_tunnel_5_e(q[0], q[1], q[2], dip, q[4] * 1000.0, st.position_m))
            .collect();
        varpro_residuals(stations, &pred)
    };

    let (mut r, mut bg) = eval(&p);
    let mut cost = r.norm_squared();

    for iter in 0..80 {
        iters = iter + 1;
        let mut jac = DMatrix::zeros(m, dof);
        let step = 1e-4;
        for col in 0..dof {
            let idx = if !allow_dip && col == 3 { 4 } else { col };
            let mut pp = p;
            let mut pm = p;
            pp[idx] += step;
            pm[idx] -= step;
            let diff = (eval(&pp).0 - eval(&pm).0) / (2.0 * step);
            jac.set_column(col, &diff);
        }
        let jtj = jac.transpose() * &jac;
        let g = jac.transpose() * &r;
        let mut lhs = jtj.clone();
        for d in 0..dof {
            lhs[(d, d)] += mu * jtj[(d, d)].max(1e-6);
        }
        let Some(delta) = lhs.lu().solve(&(-&g)) else {
            mu *= 10.0;
            continue;
        };
        let mut cand = p;
        for col in 0..dof {
            let idx = if !allow_dip && col == 3 { 4 } else { col };
            cand[idx] += delta[col];
        }
        cand[1] = cand[1].clamp(z_min, z_max);
        cand[3] = if allow_dip {
            cand[3].clamp(-0.65, 0.65)
        } else {
            0.0
        };
        cand[4] = cand[4].min(-0.05); // void constraint (negative linear mass)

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

    // Normalize azimuth into [0, π) (flipping s_perp and dip sign if wrapped by π)
    let mut az = p[2] % (2.0 * PI);
    if az < 0.0 {
        az += 2.0 * PI;
    }
    let mut s_perp = p[0];
    let mut dip = if allow_dip { p[3] } else { 0.0 };
    if az >= PI {
        az -= PI;
        s_perp = -s_perp;
        dip = -dip;
    }
    let lam = p[4] * 1000.0;
    let rad = (lam.abs() / (PI * HOST_ROCK_DENSITY)).sqrt();
    ArbitraryTunnelEstimate {
        perp_offset_m: s_perp,
        depth_m: p[1],
        azimuth_rad: wrap_azimuth(az),
        dip_rad: dip,
        linear_mass_kg_m: lam,
        implied_radius_m: rad,
        background_e: bg,
        rms_residual_e: (cost / m as f64).sqrt(),
        iterations: iters,
    }
}

/// Invert a 2D full-tensor survey for a **finite-length horizontal tunnel segment**
/// `(cx, cy, depth, azimuth, half_length, λ)` + VarPro regional background `B_0`.
#[must_use]
pub fn invert_finite_tunnel(stations: &[TensorStation], init: [f64; 6]) -> FiniteTunnelEstimate {
    let m = stations.len() * 5;
    let mut p = [
        init[0],
        init[1],
        init[2],
        init[3],
        init[4],
        init[5] / 1000.0,
    ];
    let mut mu = 1e-2;
    let mut iters = 0usize;

    let eval = |q: &[f64; 6]| -> (DVector<f64>, [f64; 5]) {
        let pred: Vec<[f64; 5]> = stations
            .iter()
            .map(|st| finite_tunnel_5_e(q[0], q[1], q[2], q[3], q[4], q[5] * 1000.0, st.position_m))
            .collect();
        varpro_residuals(stations, &pred)
    };

    let (mut r, mut bg) = eval(&p);
    let mut cost = r.norm_squared();

    for iter in 0..90 {
        iters = iter + 1;
        let mut jac = DMatrix::zeros(m, 6);
        let step = 1e-4;
        for col in 0..6 {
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
        for d in 0..6 {
            lhs[(d, d)] += mu * jtj[(d, d)].max(1e-6);
        }
        let Some(delta) = lhs.lu().solve(&(-&g)) else {
            mu *= 10.0;
            continue;
        };
        let mut cand = p;
        for d in 0..6 {
            cand[d] += delta[d];
        }
        cand[2] = cand[2].clamp(0.5, 50.0);
        cand[4] = cand[4].clamp(0.5, 80.0);
        cand[5] = cand[5].min(-0.05);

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

    let lam = p[5] * 1000.0;
    FiniteTunnelEstimate {
        centre_x_m: p[0],
        centre_y_m: p[1],
        depth_m: p[2],
        azimuth_rad: wrap_azimuth(p[3]),
        half_length_m: p[4],
        linear_mass_kg_m: lam,
        implied_radius_m: (lam.abs() / (PI * HOST_ROCK_DENSITY)).sqrt(),
        background_e: bg,
        rms_residual_e: (cost / m as f64).sqrt(),
        iterations: iters,
    }
}

/// Blind, auto-seeded 6-DOF inversion of a finite-length stopped tunnel segment (zero manual
/// initial guess required!): seeds the tunnel line from `invert_arbitrary_tunnel`, scans along
/// strike for center & half-length via fast linear projection, then polishes with 6-DOF LM.
#[must_use]
pub fn invert_finite_tunnel_blind(stations: &[TensorStation]) -> FiniteTunnelEstimate {
    let line = invert_arbitrary_tunnel(stations, (1.5, 20.0), false);
    let az = line.azimuth_rad;
    let (sa, ca) = az.sin_cos();
    let x0 = line.perp_offset_m * ca;
    let y0 = -line.perp_offset_m * sa;
    let depth0 = line.depth_m.clamp(1.5, 18.0);

    let mut best_ssr = f64::INFINITY;
    let mut best_seed = [x0, y0, depth0, az, 4.5, line.linear_mass_kg_m.min(-500.0)];

    for &s_along in &[-4.0, -2.0, 0.0, 2.0, 4.0] {
        let cx = x0 + s_along * sa;
        let cy = y0 + s_along * ca;
        for &hl in &[2.5, 4.5, 7.5, 11.0] {
            let unit_pred: Vec<[f64; 5]> = stations
                .iter()
                .map(|st| finite_tunnel_5_e(cx, cy, depth0, az, hl, 1000.0, st.position_m))
                .collect();
            let (alpha, ssr) = optimal_linear_scale(stations, &unit_pred);
            if alpha < 0.0 && ssr < best_ssr {
                best_ssr = ssr;
                best_seed = [cx, cy, depth0, az, hl, alpha * 1000.0];
            }
        }
    }

    invert_finite_tunnel(stations, best_seed)
}

/// Invert a 2D full-tensor survey for a compact 3D anomaly `(x, y, z, mass)` + VarPro regional
/// background `B_0`, constrained to either negative mass (`void_only = true`) or positive mass
/// (`void_only = false`).
#[must_use]
pub fn invert_compact_varpro(
    stations: &[TensorStation],
    z_bounds_m: (f64, f64),
    void_only: bool,
) -> CompactVarProEstimate {
    let m = stations.len() * 5;
    let (z_lo, z_hi) = z_bounds_m;

    // Coarse 3D seed scan (x, y from grid range, z inside bounds)
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for st in stations {
        x_min = x_min.min(st.position_m[0]);
        x_max = x_max.max(st.position_m[0]);
        y_min = y_min.min(st.position_m[1]);
        y_max = y_max.max(st.position_m[1]);
    }
    let xs = [
        0.5 * (x_min + x_max) - 0.3 * (x_max - x_min),
        0.5 * (x_min + x_max),
        0.5 * (x_min + x_max) + 0.3 * (x_max - x_min),
    ];
    let ys = [
        0.5 * (y_min + y_max) - 0.3 * (y_max - y_min),
        0.5 * (y_min + y_max),
        0.5 * (y_min + y_max) + 0.3 * (y_max - y_min),
    ];
    let zs = [z_lo + 0.25 * (z_hi - z_lo), z_lo + 0.65 * (z_hi - z_lo)];

    let mut best_seed = [0.0, 0.0, zs[0], if void_only { -10.0 } else { 1.0 }];
    let mut best_ssr = f64::INFINITY;
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                if stations.iter().any(|st| {
                    let dx = x - st.position_m[0];
                    let dy = y - st.position_m[1];
                    let dz = z - st.position_m[2];
                    dx * dx + dy * dy + dz * dz < 0.81
                }) {
                    continue;
                }
                let unit_pred: Vec<[f64; 5]> = stations
                    .iter()
                    .map(|st| compact_5_e(x, y, z, 1000.0, st.position_m))
                    .collect();
                let (alpha, ssr) = optimal_linear_scale(stations, &unit_pred);
                let sign_ok = if void_only { alpha < 0.0 } else { alpha > 0.0 };
                if sign_ok && ssr < best_ssr {
                    best_ssr = ssr;
                    best_seed = [x, y, z, alpha];
                }
            }
        }
    }

    let mut p = best_seed;
    let mut mu = 1e-2;
    let mut iters = 0usize;

    let eval = |q: &[f64; 4]| -> (DVector<f64>, [f64; 5]) {
        let pred: Vec<[f64; 5]> = stations
            .iter()
            .map(|st| compact_5_e(q[0], q[1], q[2], q[3] * 1000.0, st.position_m))
            .collect();
        varpro_residuals(stations, &pred)
    };

    let (mut r, mut bg) = eval(&p);
    let mut cost = r.norm_squared();

    for iter in 0..80 {
        iters = iter + 1;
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
        cand[2] = cand[2].clamp(z_lo, z_hi);
        cand[3] = if void_only {
            cand[3].min(-0.1)
        } else {
            cand[3].max(0.05)
        };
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

    CompactVarProEstimate {
        x_m: p[0],
        y_m: p[1],
        z_m: p[2],
        mass_kg: p[3] * 1000.0,
        background_e: bg,
        rms_residual_e: (cost / m as f64).sqrt(),
        iterations: iters,
    }
}

/// Multi-hypothesis BIC/GLRT security threat classifier on a 2D areal full-tensor grid!
///
/// Compares Background-Only, Shallow Utility Pipe, Deep Smuggling Tunnel (arbitrary azimuth/dip),
/// Hidden Room/Bunker Void, and High-Z Contraband / Surface Clutter under arbitrary unknown
/// constant 5-component regional background `B_0`.
#[must_use]
pub fn classify_2d_survey(stations: &[TensorStation], noise_sigma_e: f64) -> MultiHypResult {
    let m_obs = (stations.len() * 5) as f64;
    let sig2 = (noise_sigma_e.max(1e-4)).powi(2);
    let ln_n = m_obs.ln();

    // H0: Background-only null model (k = 5)
    let zero_pred = vec![[0.0; 5]; stations.len()];
    let (r0, _) = varpro_residuals(stations, &zero_pred);
    let ssr0 = r0.norm_squared();
    let chi2_0 = ssr0 / sig2;
    let bic_0 = chi2_0 + 5.0 * ln_n;

    // H1: Shallow utility pipe (depth <= 2.4 m, small radius <= 0.50 m, horizontal, k = 5 + 4 = 9)
    let pipe = invert_arbitrary_tunnel(stations, (0.6, 2.4), false);
    let pipe_valid = pipe.implied_radius_m <= 0.55;
    let ssr_pipe = pipe.rms_residual_e.powi(2) * m_obs;
    let chi2_pipe = if pipe_valid { ssr_pipe / sig2 } else { chi2_0 + 1e6 };
    let bic_pipe = chi2_pipe + 9.0 * ln_n;

    // H2: Deep / large smuggling tunnel (arbitrary azimuth & dip, depth >= 2.5 m, k = 5 + 5 = 10)
    let tunnel = invert_arbitrary_tunnel(stations, (2.5, 25.0), true);
    let ssr_tun = tunnel.rms_residual_e.powi(2) * m_obs;
    let chi2_tun = ssr_tun / sig2;
    let bic_tun = chi2_tun + 10.0 * ln_n;

    // H3: Stopped finite-length horizontal tunnel segment (blind auto-seeded, k = 5 + 6 = 11,
    //     restricted to genuinely elongated stopped tunnels 2.5 <= L/2 <= 12.0 m so it stays
    //     distinct from compact hidden rooms & infinite tunnels!)
    let fin_tun = invert_finite_tunnel_blind(stations);
    let fin_valid = (2.5..=12.0).contains(&fin_tun.half_length_m) && fin_tun.depth_m >= 2.0;
    let ssr_fin = fin_tun.rms_residual_e.powi(2) * m_obs;
    let chi2_fin = if fin_valid { ssr_fin / sig2 } else { chi2_0 + 1e6 };
    let bic_fin = chi2_fin + 11.0 * ln_n;

    // H4: Compact subterranean hidden room / bunker void (z in [-25, -1.5] m, mass < 0, k = 5 + 4 = 9)
    let void_est = invert_compact_varpro(stations, (-25.0, -1.5), true);
    let ssr_void = void_est.rms_residual_e.powi(2) * m_obs;
    let chi2_void = ssr_void / sig2;
    let bic_void = chi2_void + 9.0 * ln_n;

    // H5: Positive-mass anomaly (buried high-Z contraband z < -0.5 m vs surface clutter z >= -0.5 m, k = 9)
    let pos_est = invert_compact_varpro(stations, (-15.0, 3.5), false);
    let pos_class = if pos_est.z_m < -0.5 {
        MultiHypClass::BuriedHighZContraband
    } else {
        MultiHypClass::SurfaceClutter
    };
    let ssr_pos = pos_est.rms_residual_e.powi(2) * m_obs;
    let chi2_pos = ssr_pos / sig2;
    let bic_pos = chi2_pos + 9.0 * ln_n;

    let raw = [
        (MultiHypClass::BackgroundOnly, (ssr0 / m_obs).sqrt(), chi2_0, bic_0),
        (MultiHypClass::ShallowUtilityPipe, pipe.rms_residual_e, chi2_pipe, bic_pipe),
        (MultiHypClass::DeepSmugglingTunnel, tunnel.rms_residual_e, chi2_tun, bic_tun),
        (MultiHypClass::StoppedFiniteTunnel, fin_tun.rms_residual_e, chi2_fin, bic_fin),
        (MultiHypClass::HiddenRoomVoid, void_est.rms_residual_e, chi2_void, bic_void),
        (pos_class, pos_est.rms_residual_e, chi2_pos, bic_pos),
    ];

    let min_bic = raw.iter().map(|x| x.3).fold(f64::INFINITY, f64::min);
    let weights: Vec<f64> = raw
        .iter()
        .map(|x| (-0.5 * (x.3 - min_bic).clamp(0.0, 700.0)).exp())
        .collect();
    let w_sum: f64 = weights.iter().sum::<f64>().max(1e-30);

    let scores: Vec<HypothesisScore> = raw
        .iter()
        .zip(weights.iter())
        .map(|(&(class, rms_e, chi2, bic), &w)| HypothesisScore {
            class,
            rms_e,
            chi2,
            bic,
            posterior_prob: w / w_sum,
        })
        .collect();

    let best = scores
        .iter()
        .max_by(|a, b| a.posterior_prob.total_cmp(&b.posterior_prob))
        .copied()
        .unwrap();

    MultiHypResult {
        winner: best.class,
        winner_posterior: best.posterior_prob,
        glrt_vs_null: (chi2_0 - best.chi2).max(0.0),
        scores,
        best_tunnel: tunnel,
        best_finite_tunnel: fin_tun,
        best_void: void_est,
        best_positive: pos_est,
    }
}
