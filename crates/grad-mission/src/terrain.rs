//! Layer 5B: 3D Topographic Terrain Gravity Modeling, CortenForge CSG `Solid -> Lumps`
//! Correction, and Full-Tensor Nettleton / Joint-VarPro Soil Density Calibration.
//!
//! Near-field topographic relief (sloping border embankments/berms, excavated drainage ditches,
//! concrete retaining walls) produces strongly spatially varying 50–250 E gradient tensors across
//! a security survey grid. Unlike distant regional gradients (`B_0 ∈ ℝ^5`), near-field topography
//! CANNOT be removed by constant Variable Projection—it causes severe false alarms on clear ground
//! and biases depth/azimuth estimates on real smuggling tunnels.
//!
//! This module models known LiDAR/DEM surface features as exact 3D CortenForge `Solid` CSG shapes,
//! voxelizes them via `grad_core::gravity::Lumps`, subtracts their 5-component gradient tensors,
//! and supports blind/joint soil bulk-density calibration when terrain density is uncertain (±20%).

use std::f64::consts::PI;

use cortenforge::cf_design::Solid;
use nalgebra::{DMatrix, DVector, Point3, Unit, UnitQuaternion, Vector3};
use serde::{Deserialize, Serialize};

use grad_core::exact;
use grad_core::gravity::{Lumps, Pull, point_mass};
use grad_core::materials::HOST_ROCK_DENSITY;
use grad_core::tolerance::Rng;

use crate::inversion::TensorStation;
use crate::multihyp::{
    ArbitraryTunnelEstimate, CompactVarProEstimate, HypothesisScore, MultiHypClass,
    classify_2d_survey, invert_arbitrary_tunnel,
};
use crate::scene::{Anomaly, SecurityScene};

/// A 3D near-field topographic feature modeled with CortenForge CSG `Solid`s.
#[derive(Debug, Clone)]
pub enum TerrainFeature {
    /// Sloping trapezoidal earthen berm / embankment rising above `z = 0` (`density > 0`).
    SlopingBerm {
        label: String,
        x_center_m: f64,
        y_center_m: f64,
        length_x_m: f64,
        bottom_width_y_m: f64,
        top_width_y_m: f64,
        height_m: f64,
        density_kg_m3: f64,
        voxel_mm: f64,
    },
    /// Excavated trapezoidal drainage ditch / trench cut below `z = 0` (`-host_density`).
    DrainageDitch {
        label: String,
        x_center_m: f64,
        y_center_m: f64,
        length_x_m: f64,
        top_width_y_m: f64,
        bottom_width_y_m: f64,
        depth_m: f64,
        host_density_kg_m3: f64,
        voxel_mm: f64,
    },
    /// Vertical rectangular concrete retaining / border security wall above `z = 0`.
    RetainingWall {
        label: String,
        x_center_m: f64,
        y_center_m: f64,
        length_x_m: f64,
        thickness_y_m: f64,
        height_m: f64,
        density_kg_m3: f64,
        voxel_mm: f64,
    },
    /// Arbitrary custom CortenForge 3D topographic `Solid`.
    CustomSolid {
        label: String,
        solid: Solid,
        density_kg_m3: f64,
        voxel_mm: f64,
    },
}

impl TerrainFeature {
    /// Build the exact CortenForge 3D `Solid` (units in mm) and return `(solid, signed_density, voxel_mm)`.
    #[must_use]
    pub fn build_solid_and_density(&self) -> (Solid, f64, f64) {
        match self {
            Self::SlopingBerm {
                x_center_m,
                y_center_m,
                length_x_m,
                bottom_width_y_m,
                top_width_y_m,
                height_m,
                density_kg_m3,
                voxel_mm,
                ..
            } => {
                let hx = 500.0 * length_x_m;
                let hy_bot = 500.0 * bottom_width_y_m;
                let hy_top = 500.0 * top_width_y_m;
                let hh = 500.0 * height_m;
                let mut solid = Solid::cuboid(Vector3::new(hx, hy_bot, hh))
                    .translate(Vector3::new(0.0, 0.0, hh));
                if hy_bot > hy_top + 1.0 {
                    let run = hy_bot - hy_top;
                    let h_mm = 2.0 * hh;
                    let slope_len = run.hypot(h_mm);
                    let alpha = run.atan2(h_mm);
                    let slab_t = run + h_mm;
                    let mid_y = 0.5 * (hy_bot + hy_top);
                    let cut_pos = Solid::cuboid(Vector3::new(hx + 500.0, slab_t, slope_len))
                        .translate(Vector3::new(0.0, slab_t, 0.0))
                        .rotate(UnitQuaternion::from_axis_angle(&Vector3::x_axis(), alpha))
                        .translate(Vector3::new(0.0, mid_y, hh));
                    let cut_neg = Solid::cuboid(Vector3::new(hx + 500.0, slab_t, slope_len))
                        .translate(Vector3::new(0.0, -slab_t, 0.0))
                        .rotate(UnitQuaternion::from_axis_angle(&Vector3::x_axis(), -alpha))
                        .translate(Vector3::new(0.0, -mid_y, hh));
                    solid = solid.subtract(cut_pos).subtract(cut_neg);
                }
                solid = solid.translate(Vector3::new(x_center_m * 1e3, y_center_m * 1e3, 0.0));
                (solid, *density_kg_m3, *voxel_mm)
            }
            Self::DrainageDitch {
                x_center_m,
                y_center_m,
                length_x_m,
                top_width_y_m,
                bottom_width_y_m,
                depth_m,
                host_density_kg_m3,
                voxel_mm,
                ..
            } => {
                let hx = 500.0 * length_x_m;
                let hy_top = 500.0 * top_width_y_m;
                let hy_bot = 500.0 * bottom_width_y_m;
                let hh = 500.0 * depth_m;
                let mut solid = Solid::cuboid(Vector3::new(hx, hy_top, hh))
                    .translate(Vector3::new(0.0, 0.0, -hh));
                if hy_top > hy_bot + 1.0 {
                    let run = hy_top - hy_bot;
                    let h_mm = 2.0 * hh;
                    let slope_len = run.hypot(h_mm);
                    let alpha = run.atan2(h_mm);
                    let slab_t = run + h_mm;
                    let mid_y = 0.5 * (hy_top + hy_bot);
                    let cut_pos = Solid::cuboid(Vector3::new(hx + 500.0, slab_t, slope_len))
                        .translate(Vector3::new(0.0, slab_t, 0.0))
                        .rotate(UnitQuaternion::from_axis_angle(&Vector3::x_axis(), -alpha))
                        .translate(Vector3::new(0.0, mid_y, -hh));
                    let cut_neg = Solid::cuboid(Vector3::new(hx + 500.0, slab_t, slope_len))
                        .translate(Vector3::new(0.0, -slab_t, 0.0))
                        .rotate(UnitQuaternion::from_axis_angle(&Vector3::x_axis(), alpha))
                        .translate(Vector3::new(0.0, -mid_y, -hh));
                    solid = solid.subtract(cut_pos).subtract(cut_neg);
                }
                solid = solid.translate(Vector3::new(x_center_m * 1e3, y_center_m * 1e3, 0.0));
                (solid, -*host_density_kg_m3, *voxel_mm)
            }
            Self::RetainingWall {
                x_center_m,
                y_center_m,
                length_x_m,
                thickness_y_m,
                height_m,
                density_kg_m3,
                voxel_mm,
                ..
            } => {
                let solid = Solid::cuboid(Vector3::new(
                    500.0 * length_x_m,
                    500.0 * thickness_y_m,
                    500.0 * height_m,
                ))
                .translate(Vector3::new(
                    x_center_m * 1e3,
                    y_center_m * 1e3,
                    500.0 * height_m,
                ));
                (solid, *density_kg_m3, *voxel_mm)
            }
            Self::CustomSolid {
                solid,
                density_kg_m3,
                voxel_mm,
                ..
            } => (solid.clone(), *density_kg_m3, *voxel_mm),
        }
    }

    /// Exact analytical volume (m³) for geometric primitives (used to verify CSG voxelization).
    #[must_use]
    pub fn exact_volume_m3(&self) -> Option<f64> {
        match self {
            Self::SlopingBerm {
                length_x_m,
                bottom_width_y_m,
                top_width_y_m,
                height_m,
                ..
            } => Some(length_x_m * height_m * 0.5 * (bottom_width_y_m + top_width_y_m)),
            Self::DrainageDitch {
                length_x_m,
                top_width_y_m,
                bottom_width_y_m,
                depth_m,
                ..
            } => Some(length_x_m * depth_m * 0.5 * (top_width_y_m + bottom_width_y_m)),
            Self::RetainingWall {
                length_x_m,
                thickness_y_m,
                height_m,
                ..
            } => Some(length_x_m * thickness_y_m * height_m),
            Self::CustomSolid { .. } => None,
        }
    }
}

/// Complete voxelized 3D CortenForge topographic terrain gravity model.
#[derive(Debug, Clone)]
pub struct TerrainModel {
    pub name: String,
    pub features: Vec<TerrainFeature>,
    lumps: Vec<Lumps>,
    pub total_voxels: usize,
}

impl TerrainModel {
    /// Build and voxelize a 3D terrain model from CortenForge `TerrainFeature`s.
    #[must_use]
    pub fn build(name: impl Into<String>, features: Vec<TerrainFeature>) -> Self {
        let lumps: Vec<Lumps> = features
            .iter()
            .map(|f| {
                let (solid, rho, cell) = f.build_solid_and_density();
                Lumps::new(&solid, rho, cell)
            })
            .collect();
        let total_voxels = lumps.iter().map(|l| l.lumps.len()).sum();
        Self {
            name: name.into(),
            features,
            lumps,
            total_voxels,
        }
    }

    /// Realistic rugged border-corridor security topography flanking a `12×12 m` patrol road:
    /// - North sloping earthen berm (`2.8 m` tall, `4.6 m -> 1.6 m` trapezoidal width @ `y = +9.5 m`)
    /// - South excavated trapezoidal drainage ditch (`1.8 m` deep, `2.6 m -> 1.2 m` @ `y = -8.5 m`)
    /// - North concrete border retaining wall (`3.0 m` tall, `0.6 m` thick @ `y = +12.6 m`)
    #[must_use]
    pub fn border_corridor_rugged() -> Self {
        Self::build(
            "border_corridor_rugged",
            vec![
                TerrainFeature::SlopingBerm {
                    label: "north_border_berm".into(),
                    x_center_m: 0.0,
                    y_center_m: 9.5,
                    length_x_m: 36.0,
                    bottom_width_y_m: 4.6,
                    top_width_y_m: 1.6,
                    height_m: 2.8,
                    density_kg_m3: 2000.0,
                    voxel_mm: 500.0,
                },
                TerrainFeature::DrainageDitch {
                    label: "south_drainage_ditch".into(),
                    x_center_m: 0.0,
                    y_center_m: -8.5,
                    length_x_m: 36.0,
                    top_width_y_m: 2.6,
                    bottom_width_y_m: 1.2,
                    depth_m: 1.8,
                    host_density_kg_m3: 2000.0,
                    voxel_mm: 450.0,
                },
                TerrainFeature::RetainingWall {
                    label: "north_retaining_wall".into(),
                    x_center_m: 0.0,
                    y_center_m: 12.6,
                    length_x_m: 36.0,
                    thickness_y_m: 0.6,
                    height_m: 3.0,
                    density_kg_m3: 2400.0,
                    voxel_mm: 300.0,
                },
            ],
        )
    }

    /// Per-feature voxelized mass (kg) from CortenForge `Lumps` (signed: negative for ditches).
    #[must_use]
    pub fn feature_masses_kg(&self) -> Vec<f64> {
        self.lumps.iter().map(Lumps::mass).collect()
    }

    /// Total 3D topographic gravity pull and full gradient tensor at station `pos_m` (metres).
    #[must_use]
    pub fn pull_at_m(&self, pos_m: &Point3<f64>) -> Pull {
        let p_mm = Point3::new(pos_m.x * 1e3, pos_m.y * 1e3, pos_m.z * 1e3);
        let mut total = Pull::ZERO;
        for l in &self.lumps {
            total += l.pull(&p_mm);
        }
        total
    }

    /// Evaluate the 5 independent terrain gradient components (Eötvös) at every survey station.
    #[must_use]
    pub fn station_tensors_e(&self, positions_m: &[[f64; 3]]) -> Vec<[f64; 5]> {
        positions_m
            .iter()
            .map(|&p| self.pull_at_m(&Point3::from(p)).independent_e())
            .collect()
    }

    /// Separate 3D terrain templates by material uncertainty group (Diamond D11):
    /// returns `(soil_templates_e, fixed_structure_e)` where earthen features (`SlopingBerm`,
    /// `DrainageDitch`) have uncertain moisture/compaction bulk density (`±20%`, marginalized via
    /// VarPro) while engineered concrete structures (`RetainingWall`, `CustomSolid`) have tightly
    /// known density (`2400 kg/m³`) and are deterministically subtracted!
    #[must_use]
    pub fn station_tensors_by_material(
        &self,
        positions_m: &[[f64; 3]],
    ) -> (Vec<[f64; 5]>, Vec<[f64; 5]>) {
        let mut soil = vec![[0.0; 5]; positions_m.len()];
        let mut fixed = vec![[0.0; 5]; positions_m.len()];
        for (feat, lump) in self.features.iter().zip(self.lumps.iter()) {
            let is_soil = matches!(
                feat,
                TerrainFeature::SlopingBerm { .. } | TerrainFeature::DrainageDitch { .. }
            );
            for (i, &pos) in positions_m.iter().enumerate() {
                let p_mm = Point3::new(pos[0] * 1e3, pos[1] * 1e3, pos[2] * 1e3);
                let ind = lump.pull(&p_mm).independent_e();
                let dst = if is_soil { &mut soil[i] } else { &mut fixed[i] };
                for k in 0..5 {
                    dst[k] += ind[k];
                }
            }
        }
        (soil, fixed)
    }

    /// Compute peak tensor Frobenius norm and max spatial peak-to-peak variation across the grid
    /// (proves why constant-`B_0` VarPro cannot remove near-field topography).
    #[must_use]
    pub fn spatial_variation_e(&self, positions_m: &[[f64; 3]]) -> (f64, f64) {
        let mut peak_norm = 0.0_f64;
        let mut comp_min = [f64::INFINITY; 5];
        let mut comp_max = [f64::NEG_INFINITY; 5];
        for &p in positions_m {
            let pull = self.pull_at_m(&Point3::from(p));
            peak_norm = peak_norm.max(pull.tensor_norm_e());
            let ind = pull.independent_e();
            for k in 0..5 {
                comp_min[k] = comp_min[k].min(ind[k]);
                comp_max[k] = comp_max[k].max(ind[k]);
            }
        }
        let max_span = (0..5)
            .map(|k| comp_max[k] - comp_min[k])
            .fold(0.0_f64, f64::max);
        (peak_norm, max_span)
    }
}

/// Subtract modeled terrain gradient tensors `rho_scale * terrain_e[i]` from raw station data.
#[must_use]
pub fn subtract_terrain(
    stations: &[TensorStation],
    terrain_e: &[[f64; 5]],
    rho_scale: f64,
) -> Vec<TensorStation> {
    stations
        .iter()
        .zip(terrain_e.iter())
        .map(|(st, ter)| {
            let mut m = st.measured_e;
            for k in 0..5 {
                m[k] -= rho_scale * ter[k];
            }
            TensorStation {
                position_m: st.position_m,
                measured_e: m,
            }
        })
        .collect()
}

/// Full-tensor Nettleton / Parasnis terrain bulk-density scale estimator (marginalizes arbitrary
/// unknown constant 5-component regional background `B_0 ∈ ℝ^5` via station mean-centering).
/// Returns `(estimated_rho_scale, residual_rms_e, background_e)`.
#[must_use]
pub fn estimate_terrain_scale_nettleton(
    stations: &[TensorStation],
    terrain_templates_e: &[[f64; 5]],
) -> (f64, f64, [f64; 5]) {
    let n = stations.len() as f64;
    let mut y_bar = [0.0; 5];
    let mut t_bar = [0.0; 5];
    for (st, ter) in stations.iter().zip(terrain_templates_e.iter()) {
        for k in 0..5 {
            y_bar[k] += st.measured_e[k];
            t_bar[k] += ter[k];
        }
    }
    for k in 0..5 {
        y_bar[k] /= n;
        t_bar[k] /= n;
    }
    let mut num = 0.0;
    let mut den = 0.0;
    for (st, ter) in stations.iter().zip(terrain_templates_e.iter()) {
        for k in 0..5 {
            let dt = ter[k] - t_bar[k];
            let dy = st.measured_e[k] - y_bar[k];
            num += dt * dy;
            den += dt * dt;
        }
    }
    let rho_scale = if den > 1e-18 { num / den } else { 1.0 };
    let mut bg = [0.0; 5];
    for k in 0..5 {
        bg[k] = y_bar[k] - rho_scale * t_bar[k];
    }
    let mut ssr = 0.0;
    for (st, ter) in stations.iter().zip(terrain_templates_e.iter()) {
        for k in 0..5 {
            let r = (rho_scale * ter[k] + bg[k]) - st.measured_e[k];
            ssr += r * r;
        }
    }
    let rms = (ssr / (5.0 * n)).sqrt();
    (rho_scale, rms, bg)
}

/// Result of joint Terrain-Density + Blind-Azimuth/Dip 3D Tunnel VarPro inversion.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct JointTerrainTunnelEstimate {
    pub tunnel: ArbitraryTunnelEstimate,
    /// Simultaneously recovered terrain bulk-density scale multiplier (`1.0` = nominal DEM density).
    pub estimated_terrain_scale: f64,
}

fn unit_tunnel_5_e(
    s_perp_m: f64,
    depth_m: f64,
    az_rad: f64,
    dip_rad: f64,
    st_m: [f64; 3],
) -> [f64; 5] {
    let (sa, ca) = az_rad.sin_cos();
    let (sd, cd) = dip_rad.sin_cos();
    let axis_pt = Point3::new(s_perp_m * ca * 1e3, -s_perp_m * sa * 1e3, -depth_m * 1e3);
    let axis = Unit::new_normalize(Vector3::new(sa * cd, ca * cd, -sd));
    let p = Point3::new(st_m[0] * 1e3, st_m[1] * 1e3, st_m[2] * 1e3);
    let r_mm: f64 = 10.0;
    let rho_unit = (1.0 / PI) * (1000.0 / r_mm).powi(2);
    exact::infinite_cylinder(&axis_pt, &axis, r_mm, rho_unit, &p).independent_e()
}

/// Solve exact 2-parameter linear Variable Projection `(lambda, rho_scale)` with constant 5-comp
/// background `B_0` marginalized analytically by station mean-centering!
fn solve_varpro_lambda_terrain(
    stations: &[TensorStation],
    u_pred: &[[f64; 5]],
    t_tmpl: &[[f64; 5]],
    void_only: bool,
) -> (f64, f64, [f64; 5], DVector<f64>) {
    let n = stations.len();
    let nf = n as f64;
    let mut y_bar = [0.0; 5];
    let mut u_bar = [0.0; 5];
    let mut t_bar = [0.0; 5];
    for i in 0..n {
        for k in 0..5 {
            y_bar[k] += stations[i].measured_e[k];
            u_bar[k] += u_pred[i][k];
            t_bar[k] += t_tmpl[i][k];
        }
    }
    for k in 0..5 {
        y_bar[k] /= nf;
        u_bar[k] /= nf;
        t_bar[k] /= nf;
    }

    let mut a11 = 0.0;
    let mut a12 = 0.0;
    let mut a22 = 0.0;
    let mut b1 = 0.0;
    let mut b2 = 0.0;
    for i in 0..n {
        for k in 0..5 {
            let dy = stations[i].measured_e[k] - y_bar[k];
            let du = u_pred[i][k] - u_bar[k];
            let dt = t_tmpl[i][k] - t_bar[k];
            a11 += du * du;
            a12 += du * dt;
            a22 += dt * dt;
            b1 += du * dy;
            b2 += dt * dy;
        }
    }

    let det = a11 * a22 - a12 * a12;
    let (mut lam, mut rho_s) = if det > 1e-18 {
        ((a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det)
    } else if a22 > 1e-18 {
        (0.0, b2 / a22)
    } else {
        (0.0, 1.0)
    };
    if void_only && lam > 0.0 {
        lam = 0.0;
        rho_s = if a22 > 1e-18 { b2 / a22 } else { 1.0 };
    }
    rho_s = rho_s.clamp(0.2, 3.0);

    let mut bg = [0.0; 5];
    for k in 0..5 {
        bg[k] = y_bar[k] - lam * u_bar[k] - rho_s * t_bar[k];
    }
    let mut r = DVector::zeros(n * 5);
    for i in 0..n {
        for k in 0..5 {
            r[i * 5 + k] = (lam * u_pred[i][k] + rho_s * t_tmpl[i][k] + bg[k])
                - stations[i].measured_e[k];
        }
    }
    (lam, rho_s, bg, r)
}

/// Blind-azimuth / dipping 3D tunnel inversion with **simultaneous terrain bulk-density
/// calibration** (`λ`, `ρ_scale`, and 5-component `B_0` solved analytically via Variable Projection
/// at every LM iteration). Recovers both a `±20%` unknown soil density AND a dipping tunnel!
#[must_use]
pub fn invert_tunnel_with_terrain_cal(
    stations: &[TensorStation],
    terrain_templates_e: &[[f64; 5]],
    depth_bounds_m: (f64, f64),
    allow_dip: bool,
) -> JointTerrainTunnelEstimate {
    let n = stations.len();
    let eval_geom = |s_perp: f64, depth: f64, az: f64, dip: f64| {
        let u: Vec<[f64; 5]> = stations
            .iter()
            .map(|st| unit_tunnel_5_e(s_perp, depth, az, dip, st.position_m))
            .collect();
        solve_varpro_lambda_terrain(stations, &u, terrain_templates_e, true)
    };

    // Stage 1: Coarse global scan over azimuth, offset, and depth
    let mut best_ssr = f64::INFINITY;
    let mut best_init = (0.0_f64, 0.5 * (depth_bounds_m.0 + depth_bounds_m.1), 0.0_f64);
    let n_az = 12usize;
    let offsets = [-4.0, -2.0, 0.0, 2.0, 4.0];
    let depths = [
        depth_bounds_m.0 + 0.15 * (depth_bounds_m.1 - depth_bounds_m.0),
        depth_bounds_m.0 + 0.35 * (depth_bounds_m.1 - depth_bounds_m.0),
        depth_bounds_m.0 + 0.65 * (depth_bounds_m.1 - depth_bounds_m.0),
    ];
    for ia in 0..n_az {
        let az = ia as f64 * (PI / n_az as f64);
        for &sp in &offsets {
            for &dp in &depths {
                let (_, _, _, r) = eval_geom(sp, dp, az, 0.0);
                let ssr = r.norm_squared();
                if ssr < best_ssr {
                    best_ssr = ssr;
                    best_init = (sp, dp, az);
                }
            }
        }
    }

    // Stage 2: Damped Gauss-Newton / LM over nonlinear geometry [s_perp, depth, az, (dip)]
    let n_par = if allow_dip { 4usize } else { 3usize };
    let mut p = vec![best_init.0, best_init.1, best_init.2];
    if allow_dip {
        p.push(0.0);
    }
    let mut mu = 1e-2_f64;
    let eps = [1e-3, 1e-3, 1e-3, 1e-3];
    let mut iters = 0usize;

    let (_, _, _, mut r_cur) = eval_geom(p[0], p[1], p[2], if allow_dip { p[3] } else { 0.0 });
    let mut ssr_cur = r_cur.norm_squared();

    for it in 0..80 {
        iters = it + 1;
        let mut jac = DMatrix::zeros(n * 5, n_par);
        for j in 0..n_par {
            let mut pp = p.clone();
            pp[j] += eps[j];
            let (_, _, _, r_plus) =
                eval_geom(pp[0], pp[1], pp[2], if allow_dip { pp[3] } else { 0.0 });
            let col = (&r_plus - &r_cur) / eps[j];
            jac.set_column(j, &col);
        }
        let jtj = jac.transpose() * &jac;
        let jtr = jac.transpose() * &r_cur;
        let mut lhs = jtj.clone();
        for j in 0..n_par {
            lhs[(j, j)] += mu * (jtj[(j, j)].max(1e-6));
        }
        let Some(step) = lhs.lu().solve(&(-jtr)) else {
            mu *= 10.0;
            continue;
        };
        let mut cand = p.clone();
        for j in 0..n_par {
            cand[j] += step[j];
        }
        cand[0] = cand[0].clamp(-12.0, 12.0);
        cand[1] = cand[1].clamp(depth_bounds_m.0, depth_bounds_m.1);
        if allow_dip {
            cand[3] = cand[3].clamp(-0.65, 0.65);
        }
        let (_, _, _, r_cand) =
            eval_geom(cand[0], cand[1], cand[2], if allow_dip { cand[3] } else { 0.0 });
        let ssr_cand = r_cand.norm_squared();
        if ssr_cand < ssr_cur {
            let rel = (ssr_cur - ssr_cand) / ssr_cur.max(1e-18);
            p = cand;
            r_cur = r_cand;
            ssr_cur = ssr_cand;
            mu = (mu * 0.3).max(1e-8);
            if rel < 1e-11 && step.norm() < 1e-6 {
                break;
            }
        } else {
            mu = (mu * 5.0).min(1e6);
        }
    }

    // Canonicalize azimuth into [0, π)
    let mut az = p[2].rem_euclid(2.0 * PI);
    let mut sp = p[0];
    let mut dip = if allow_dip { p[3] } else { 0.0 };
    if az >= PI {
        az -= PI;
        sp = -sp;
        dip = -dip;
    }
    let (lam, rho_s, bg, r_final) = eval_geom(sp, p[1], az, dip);
    let rms = (r_final.norm_squared() / (5 * n) as f64).sqrt();
    let r_imp = (-lam / (PI * HOST_ROCK_DENSITY)).max(0.0).sqrt();

    JointTerrainTunnelEstimate {
        tunnel: ArbitraryTunnelEstimate {
            perp_offset_m: sp,
            depth_m: p[1],
            azimuth_rad: az,
            dip_rad: dip,
            linear_mass_kg_m: lam,
            implied_radius_m: r_imp,
            background_e: bg,
            rms_residual_e: rms,
            iterations: iters,
        },
        estimated_terrain_scale: rho_s,
    }
}

/// Compact 3D anomaly inversion with **simultaneous soil bulk-density calibration** (`mass`,
/// `ρ_soil`, and `B_0` solved analytically via centered 2×2 Variable Projection).
fn invert_compact_with_terrain_cal(
    stations: &[TensorStation],
    soil_templates_e: &[[f64; 5]],
    z_bounds_m: (f64, f64),
    void_only: bool,
) -> (CompactVarProEstimate, f64) {
    let n = stations.len();
    let (z_lo, z_hi) = z_bounds_m;
    let unit_pt = |x: f64, y: f64, z: f64, st_m: [f64; 3]| -> [f64; 5] {
        point_mass(
            &Point3::new(x * 1e3, y * 1e3, z * 1e3),
            1.0,
            &Point3::new(st_m[0] * 1e3, st_m[1] * 1e3, st_m[2] * 1e3),
        )
        .independent_e()
    };
    let eval_pt = |x: f64, y: f64, z: f64| {
        let u: Vec<[f64; 5]> = stations
            .iter()
            .map(|st| unit_pt(x, y, z, st.position_m))
            .collect();
        let (mut amp, mut rho_s, bg_raw, _) =
            solve_varpro_lambda_terrain(stations, &u, soil_templates_e, void_only);
        if !void_only && amp < 0.0 {
            amp = 0.0;
            let (s_net, _, _) = estimate_terrain_scale_nettleton(stations, soil_templates_e);
            rho_s = s_net.clamp(0.2, 3.0);
        }
        let mut bg = bg_raw;
        if !void_only && amp == 0.0 {
            let nf = n as f64;
            bg = [0.0; 5];
            for i in 0..n {
                for k in 0..5 {
                    bg[k] += (stations[i].measured_e[k] - rho_s * soil_templates_e[i][k]) / nf;
                }
            }
        }
        let mut r = DVector::zeros(n * 5);
        for i in 0..n {
            for k in 0..5 {
                r[i * 5 + k] = (amp * u[i][k] + rho_s * soil_templates_e[i][k] + bg[k])
                    - stations[i].measured_e[k];
            }
        }
        (amp, rho_s, bg, r)
    };

    let xs = [-3.5, 0.0, 3.5];
    let ys = [-3.5, 0.0, 3.5];
    let zs = [z_lo + 0.25 * (z_hi - z_lo), z_lo + 0.65 * (z_hi - z_lo)];
    let mut best_p = [0.0, 0.0, zs[0]];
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
                let (_, _, _, r) = eval_pt(x, y, z);
                let ssr = r.norm_squared();
                if ssr < best_ssr {
                    best_ssr = ssr;
                    best_p = [x, y, z];
                }
            }
        }
    }

    let mut p = best_p;
    let mut mu = 1e-2_f64;
    let mut iters = 0usize;
    let (_, _, _, mut r_cur) = eval_pt(p[0], p[1], p[2]);
    let mut ssr_cur = r_cur.norm_squared();
    for it in 0..60 {
        iters = it + 1;
        let mut jac = DMatrix::zeros(n * 5, 3);
        for j in 0..3 {
            let mut pp = p;
            pp[j] += 1e-3;
            let (_, _, _, rp) = eval_pt(pp[0], pp[1], pp[2]);
            jac.set_column(j, &((&rp - &r_cur) / 1e-3));
        }
        let jtj = jac.transpose() * &jac;
        let jtr = jac.transpose() * &r_cur;
        let mut lhs = jtj.clone();
        for j in 0..3 {
            lhs[(j, j)] += mu * jtj[(j, j)].max(1e-6);
        }
        let Some(step) = lhs.lu().solve(&(-jtr)) else {
            mu *= 10.0;
            continue;
        };
        let mut cand = [p[0] + step[0], p[1] + step[1], (p[2] + step[2]).clamp(z_lo, z_hi)];
        cand[0] = cand[0].clamp(-12.0, 12.0);
        cand[1] = cand[1].clamp(-12.0, 12.0);
        if stations.iter().any(|st| {
            let dx = cand[0] - st.position_m[0];
            let dy = cand[1] - st.position_m[1];
            let dz = cand[2] - st.position_m[2];
            dx * dx + dy * dy + dz * dz < 0.64
        }) {
            mu *= 5.0;
            continue;
        }
        let (_, _, _, rc) = eval_pt(cand[0], cand[1], cand[2]);
        let ssr_c = rc.norm_squared();
        if ssr_c < ssr_cur {
            let rel = (ssr_cur - ssr_c) / ssr_cur.max(1e-18);
            p = cand;
            r_cur = rc;
            ssr_cur = ssr_c;
            mu = (mu * 0.3).max(1e-8);
            if rel < 1e-11 && step.norm() < 1e-6 {
                break;
            }
        } else {
            mu = (mu * 5.0).min(1e6);
        }
    }
    let (mass, rho_s, bg, rf) = eval_pt(p[0], p[1], p[2]);
    let rms = (rf.norm_squared() / (5 * n) as f64).sqrt();
    (
        CompactVarProEstimate {
            x_m: p[0],
            y_m: p[1],
            z_m: p[2],
            mass_kg: mass,
            background_e: bg,
            rms_residual_e: rms,
            iterations: iters,
        },
        rho_s,
    )
}

/// Complete terrain-marginalized multi-hypothesis classification output (Diamond D11).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerrainAwareMultiHypResult {
    pub winner: MultiHypClass,
    pub winner_posterior: f64,
    /// Soil bulk-density scale multiplier estimated under the winning hypothesis (`1.0` = nominal).
    pub winning_soil_scale: f64,
    pub glrt_vs_null: f64,
    pub scores: Vec<HypothesisScore>,
    pub best_tunnel: JointTerrainTunnelEstimate,
}

/// Terrain-marginalized 5-way BIC/GLRT classifier (Diamond D11): deterministically subtracts
/// known-density fixed structures (`fixed_structure_e`, e.g. concrete wall) and analytically
/// VarPro-marginalizes uncertain earthen soil bulk density (`ρ_soil` on `soil_templates_e`, e.g.
/// berm + ditch) alongside `B_0` across EVERY hypothesis! Prevents false alarms on clear ground
/// even when soil moisture shifts bulk density by `±20%`.
#[must_use]
pub fn classify_2d_survey_with_terrain(
    raw_stations: &[TensorStation],
    soil_templates_e: &[[f64; 5]],
    fixed_structure_e: &[[f64; 5]],
    noise_sigma_e: f64,
) -> TerrainAwareMultiHypResult {
    let stations = subtract_terrain(raw_stations, fixed_structure_e, 1.0);
    let m_obs = (stations.len() * 5) as f64;
    let sig2 = (noise_sigma_e.max(1e-4)).powi(2);
    let ln_n = m_obs.ln();

    // H0: Background + unknown soil density ρ_soil only (k = 5 + 1 = 6)
    let (rho_0, rms_0, _) = estimate_terrain_scale_nettleton(&stations, soil_templates_e);
    let chi2_0 = (rms_0 * rms_0 * m_obs) / sig2;
    let bic_0 = chi2_0 + 6.0 * ln_n;

    // H1: Shallow utility pipe + unknown ρ_soil (k = 9 + 1 = 10)
    let pipe = invert_tunnel_with_terrain_cal(&stations, soil_templates_e, (0.6, 2.4), false);
    let pipe_valid = pipe.tunnel.implied_radius_m <= 0.55;
    let chi2_pipe = if pipe_valid {
        (pipe.tunnel.rms_residual_e.powi(2) * m_obs) / sig2
    } else {
        chi2_0 + 1e6
    };
    let bic_pipe = chi2_pipe + 10.0 * ln_n;

    // H2: Deep dipping smuggling tunnel + unknown ρ_soil (k = 10 + 1 = 11)
    let tun = invert_tunnel_with_terrain_cal(&stations, soil_templates_e, (2.5, 25.0), true);
    let chi2_tun = (tun.tunnel.rms_residual_e.powi(2) * m_obs) / sig2;
    let bic_tun = chi2_tun + 11.0 * ln_n;

    // H3: Compact hidden room void + unknown ρ_soil (k = 9 + 1 = 10)
    let (void_est, rho_void) =
        invert_compact_with_terrain_cal(&stations, soil_templates_e, (-25.0, -1.5), true);
    let chi2_void = (void_est.rms_residual_e.powi(2) * m_obs) / sig2;
    let bic_void = chi2_void + 10.0 * ln_n;

    // H4: Buried high-Z contraband / surface clutter + unknown ρ_soil (k = 9 + 1 = 10)
    let (pos_est, rho_pos) =
        invert_compact_with_terrain_cal(&stations, soil_templates_e, (-15.0, 3.5), false);
    let pos_class = if pos_est.z_m < -0.5 {
        MultiHypClass::BuriedHighZContraband
    } else {
        MultiHypClass::SurfaceClutter
    };
    let chi2_pos = (pos_est.rms_residual_e.powi(2) * m_obs) / sig2;
    let bic_pos = chi2_pos + 10.0 * ln_n;

    let raw = [
        (MultiHypClass::BackgroundOnly, rms_0, chi2_0, bic_0, rho_0),
        (
            MultiHypClass::ShallowUtilityPipe,
            pipe.tunnel.rms_residual_e,
            chi2_pipe,
            bic_pipe,
            pipe.estimated_terrain_scale,
        ),
        (
            MultiHypClass::DeepSmugglingTunnel,
            tun.tunnel.rms_residual_e,
            chi2_tun,
            bic_tun,
            tun.estimated_terrain_scale,
        ),
        (MultiHypClass::HiddenRoomVoid, void_est.rms_residual_e, chi2_void, bic_void, rho_void),
        (pos_class, pos_est.rms_residual_e, chi2_pos, bic_pos, rho_pos),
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
        .map(|(&(class, rms_e, chi2, bic, _), &w)| HypothesisScore {
            class,
            rms_e,
            chi2,
            bic,
            posterior_prob: w / w_sum,
        })
        .collect();

    let (best_idx, best_score) = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.posterior_prob.total_cmp(&b.1.posterior_prob))
        .unwrap();

    TerrainAwareMultiHypResult {
        winner: best_score.class,
        winner_posterior: best_score.posterior_prob,
        winning_soil_scale: raw[best_idx].4,
        glrt_vs_null: (chi2_0 - best_score.chi2).max(0.0),
        scores,
        best_tunnel: tun,
    }
}

/// Complete Layer 5B 3D Topographic Terrain Correction Benchmark Report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerrainCorrectionReport {
    pub terrain_voxels: usize,
    /// Peak terrain gradient tensor Frobenius norm across the `5×5` survey grid, E.
    pub terrain_peak_norm_e: f64,
    /// Maximum peak-to-peak spatial gradient variation across the grid (unremovable by `B_0`), E.
    pub terrain_spatial_span_e: f64,
    /// Clear ground (NO tunnel) raw verdict WITHOUT terrain correction (false alarm!).
    pub clear_raw_verdict: MultiHypClass,
    /// Clear ground verdict WITH CortenForge 3D terrain subtraction (`BackgroundOnly`!).
    pub clear_corrected_verdict: MultiHypClass,
    /// Blind `53°/11°` tunnel azimuth error WITHOUT terrain correction, deg.
    pub tunnel_raw_az_err_deg: f64,
    /// Blind `53°/11°` tunnel depth error WITHOUT terrain correction, m.
    pub tunnel_raw_depth_err_m: f64,
    /// Blind `53°/11°` tunnel azimuth error WITH terrain correction, deg.
    pub tunnel_corr_az_err_deg: f64,
    /// Blind `53°/11°` tunnel depth error WITH terrain correction, m.
    pub tunnel_corr_depth_err_m: f64,
    /// Blind `53°/11°` tunnel verdict WITH terrain correction (`DeepSmugglingTunnel`).
    pub tunnel_corr_verdict: MultiHypClass,
    /// True soil bulk density multiplier in unknown-density stress test (`1.20` = `+20%` denser soil).
    pub true_density_scale: f64,
    /// Recovered terrain density scale via Joint Terrain-Tunnel VarPro (with `+20%` density error).
    pub joint_cal_density_scale: f64,
    /// Tunnel depth error after Joint Terrain-Tunnel VarPro under `+20%` unknown soil density, m.
    pub joint_cal_depth_err_m: f64,
    /// Tunnel azimuth error after Joint Terrain-Tunnel VarPro under `+20%` unknown soil density, deg.
    pub joint_cal_az_err_deg: f64,
    /// Residual RMS error (E) if LiDAR DEM berm/ditch height has a systematic `+0.10 m` elevation bias.
    pub lidar_10cm_dem_rms_e: f64,
}

/// Generate a `5×5` areal survey grid at realistic tripod elevation `z_m` (e.g. `1.0 m` above ground).
#[must_use]
pub fn make_tripod_grid_positions(nx: usize, ny: usize, spacing_m: f64, z_m: f64) -> Vec<[f64; 3]> {
    let mut pts = Vec::with_capacity(nx * ny);
    let ox = 0.5 * (nx.saturating_sub(1)) as f64 * spacing_m;
    let oy = 0.5 * (ny.saturating_sub(1)) as f64 * spacing_m;
    for ix in 0..nx {
        for iy in 0..ny {
            pts.push([ix as f64 * spacing_m - ox, iy as f64 * spacing_m - oy, z_m]);
        }
    }
    pts
}

/// Run the full Layer 5B rugged border-corridor 3D terrain gravity benchmark:
/// 1. Proves near-field berm + drainage ditch + concrete wall break constant-`B_0` VarPro.
/// 2. Proves CortenForge 3D `Solid -> Lumps` terrain subtraction eliminates false alarms and
///    restores blind `53°/11°` dipping tunnel accuracy.
/// 3. Proves Joint Terrain-Density VarPro recovers both a `+20%` unknown soil bulk density AND
///    the dipping tunnel simultaneously, and quantifies `±0.10 m` LiDAR DEM elevation sensitivity.
#[must_use]
pub fn run_border_terrain_benchmark(noise_sigma_e: f64, seed: u64) -> TerrainCorrectionReport {
    let terrain = TerrainModel::border_corridor_rugged();
    let grid = make_tripod_grid_positions(5, 5, 3.0, 1.0);
    let (peak_norm, spatial_span) = terrain.spatial_variation_e(&grid);
    let ter_e = terrain.station_tensors_e(&grid);

    let bg_true = [180.0, -95.0, 120.0, -65.0, 85.0];
    let mut rng = Rng::seeded(seed);

    // 1. Clear-ground stress test (NO tunnel, ONLY rugged terrain + 200 E bg + sensor noise)
    let clear_raw: Vec<TensorStation> = grid
        .iter()
        .zip(ter_e.iter())
        .map(|(&pos, ter)| {
            let mut m = [0.0; 5];
            for k in 0..5 {
                m[k] = ter[k] + bg_true[k] + rng.normal() * noise_sigma_e;
            }
            TensorStation {
                position_m: pos,
                measured_e: m,
            }
        })
        .collect();
    let clear_raw_cls = classify_2d_survey(&clear_raw, noise_sigma_e);
    let clear_corr = subtract_terrain(&clear_raw, &ter_e, 1.0);
    let clear_corr_cls = classify_2d_survey(&clear_corr, noise_sigma_e);

    // 2. Blind 53° azimuth / +11° dip smuggling tunnel underneath rugged border topography
    let az_true = 53.0_f64.to_radians();
    let dip_true = 11.0_f64.to_radians();
    let depth_true = 6.5; // below z=0 surface (7.5 m below 1.0 m tripod!)
    let (sa, ca) = az_true.sin_cos();
    let (sd, cd) = dip_true.sin_cos();
    let tun_scene = SecurityScene {
        name: "border_rugged_tunnel".into(),
        targets: vec![Anomaly::InfiniteTunnel {
            label: "smuggling_tunnel".into(),
            axis_point_m: [1.6 * ca, -1.6 * sa, -depth_true],
            axis_dir: [sa * cd, ca * cd, -sd],
            radius_m: 1.0,
            density_contrast: -HOST_ROCK_DENSITY,
        }],
        clutter: Vec::new(),
    };

    let tun_raw: Vec<TensorStation> = grid
        .iter()
        .zip(ter_e.iter())
        .map(|(&pos, ter)| {
            let mut m = tun_scene.total_pull_at_m(&Point3::from(pos)).independent_e();
            for k in 0..5 {
                m[k] += ter[k] + bg_true[k] + rng.normal() * noise_sigma_e;
            }
            TensorStation {
                position_m: pos,
                measured_e: m,
            }
        })
        .collect();
    let raw_est = invert_arbitrary_tunnel(&tun_raw, (2.0, 20.0), true);
    let tun_corr = subtract_terrain(&tun_raw, &ter_e, 1.0);
    let corr_cls = classify_2d_survey(&tun_corr, noise_sigma_e);

    // 3. Unknown terrain bulk density (+20% wetter/denser soil than nominal DEM assumption!)
    let true_scale = 1.20;
    let tun_wet: Vec<TensorStation> = grid
        .iter()
        .zip(ter_e.iter())
        .map(|(&pos, ter)| {
            let mut m = tun_scene.total_pull_at_m(&Point3::from(pos)).independent_e();
            for k in 0..5 {
                m[k] += true_scale * ter[k] + bg_true[k] + rng.normal() * noise_sigma_e;
            }
            TensorStation {
                position_m: pos,
                measured_e: m,
            }
        })
        .collect();
    let joint_est = invert_tunnel_with_terrain_cal(&tun_wet, &ter_e, (2.0, 20.0), true);

    // 4. LiDAR DEM systematic +0.10 m vertical height bias sensitivity
    let perturbed_terrain = TerrainModel::build(
        "border_corridor_dem_plus10cm",
        vec![
            TerrainFeature::SlopingBerm {
                label: "north_border_berm".into(),
                x_center_m: 0.0,
                y_center_m: 9.5,
                length_x_m: 36.0,
                bottom_width_y_m: 4.6,
                top_width_y_m: 1.6,
                height_m: 2.9, // +0.10 m DEM bias
                density_kg_m3: 2000.0,
                voxel_mm: 500.0,
            },
            TerrainFeature::DrainageDitch {
                label: "south_drainage_ditch".into(),
                x_center_m: 0.0,
                y_center_m: -8.5,
                length_x_m: 36.0,
                top_width_y_m: 2.6,
                bottom_width_y_m: 1.2,
                depth_m: 1.9, // +0.10 m DEM bias
                host_density_kg_m3: 2000.0,
                voxel_mm: 450.0,
            },
            TerrainFeature::RetainingWall {
                label: "north_retaining_wall".into(),
                x_center_m: 0.0,
                y_center_m: 12.6,
                length_x_m: 36.0,
                thickness_y_m: 0.6,
                height_m: 3.1, // +0.10 m DEM bias
                density_kg_m3: 2400.0,
                voxel_mm: 300.0,
            },
        ],
    );
    let ter_pert = perturbed_terrain.station_tensors_e(&grid);
    let mut dem_ssr = 0.0;
    for (t0, t1) in ter_e.iter().zip(ter_pert.iter()) {
        for k in 0..5 {
            let d = t1[k] - t0[k];
            dem_ssr += d * d;
        }
    }
    let lidar_10cm_dem_rms_e = (dem_ssr / (5 * grid.len()) as f64).sqrt();

    let az_err = |est_rad: f64| -> f64 {
        let mut d = (est_rad - az_true).abs();
        if d > 0.5 * PI {
            d = PI - d;
        }
        d.to_degrees()
    };

    TerrainCorrectionReport {
        terrain_voxels: terrain.total_voxels,
        terrain_peak_norm_e: peak_norm,
        terrain_spatial_span_e: spatial_span,
        clear_raw_verdict: clear_raw_cls.winner,
        clear_corrected_verdict: clear_corr_cls.winner,
        tunnel_raw_az_err_deg: az_err(raw_est.azimuth_rad),
        tunnel_raw_depth_err_m: (raw_est.depth_m - depth_true).abs(),
        tunnel_corr_az_err_deg: az_err(corr_cls.best_tunnel.azimuth_rad),
        tunnel_corr_depth_err_m: (corr_cls.best_tunnel.depth_m - depth_true).abs(),
        tunnel_corr_verdict: corr_cls.winner,
        true_density_scale: true_scale,
        joint_cal_density_scale: joint_est.estimated_terrain_scale,
        joint_cal_depth_err_m: (joint_est.tunnel.depth_m - depth_true).abs(),
        joint_cal_az_err_deg: az_err(joint_est.tunnel.azimuth_rad),
        lidar_10cm_dem_rms_e,
    }
}
