//! Direct 3D quadratic `Tet10` FEM and 6-DOF MuJoCo verification using `cortenforge::sim`.
//!
//! Uses:
//! - `cortenforge::sim::soft` (`CpuTet10NHSolver<Tet10Mesh>`): exact static 3D Neo-Hookean FEM
//!   to verify analytical bending and Vlasov clamped-warping torsional stiffness of rectangular flexures.
//! - `cortenforge::sim::mujoco` (`sim::bridge::load_xml` + `step_checked`): time-domain 6-DOF
//!   rigid-body simulation of a suspended torsion bar to verify free-oscillation frequency `f_0`.

use std::f64::consts::PI;

use cortenforge::sim::autograd::Tensor;
use cortenforge::sim::bridge::{load_xml, step_checked};
use cortenforge::sim::mujoco;
use cortenforge::sim::soft::element::Tet10;
use cortenforge::sim::soft::{
    BoundaryConditions, CpuTet10NHSolver, HandBuiltTetMesh, LoadAxis, MaterialField, Mesh,
    NeoHookean, NullContact, Solver, SolverConfig, Tet10Mesh, pick_vertices_by_predicate,
};
use serde::{Deserialize, Serialize};

use crate::flexure::{rect_torsion_j, vlasov_warping_factor};
use crate::gravity::MM;
use crate::materials::Material;

/// Comparison of 3D quadratic `Tet10` FEM against analytical beam/warping theory.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FemValidationReport {
    /// 3D Tet10 FEM bending stiffness, N/m.
    pub fem_bending_n_per_m: f64,
    /// Analytical Euler-Bernoulli/Timoshenko bending stiffness, N/m.
    pub analytic_bending_n_per_m: f64,
    /// Relative bending difference `|FEM - analytic| / analytic`.
    pub bending_rel_diff: f64,
    /// 3D Tet10 FEM clamped-end torsional stiffness, N·m/rad.
    pub fem_torsion_nm_per_rad: f64,
    /// Free-warping Roark torsional stiffness (without clamping restraint), N·m/rad.
    pub roark_free_torsion_nm_per_rad: f64,
    /// Vlasov clamped-warping analytical torsional stiffness, N·m/rad.
    pub vlasov_clamped_torsion_nm_per_rad: f64,
    /// Relative torsion difference vs Vlasov clamped theory.
    pub torsion_vs_vlasov_rel_diff: f64,
    /// Number of quadratic Tet10 elements and vertices solved.
    pub n_tets: usize,
    pub n_vertices: usize,
}

fn material_field_from(mat: &Material) -> MaterialField {
    let nh = NeoHookean::from_young_poisson(mat.youngs_modulus, mat.poisson);
    MaterialField::uniform(nh.mu(), nh.lambda())
}

fn rest_positions_tensor(mesh: &Tet10Mesh) -> Tensor<f64> {
    let positions = mesh.positions();
    let mut flat = vec![0.0_f64; 3 * positions.len()];
    for (i, p) in positions.iter().enumerate() {
        flat[3 * i] = p.x;
        flat[3 * i + 1] = p.y;
        flat[3 * i + 2] = p.z;
    }
    Tensor::from_slice(&flat, &[flat.len()])
}

/// Run a 3D quadratic `Tet10` static FEM bending test on a rectangular flexure strip
/// (`length_mm` along +X, `width_mm` along +Y, `thickness_mm` along +Z), clamped at `x = 0`
/// and loaded in `+Z` at `x = length`. Returns `(k_fem_n_per_m, n_tets, n_vertices)`.
#[must_use]
pub fn fem_cantilever_bending(
    nx: usize,
    ny: usize,
    nz: usize,
    length_mm: f64,
    width_mm: f64,
    thickness_mm: f64,
    mat: &Material,
) -> (f64, usize, usize) {
    let l = length_mm * MM;
    let w = width_mm * MM;
    let t = thickness_mm * MM;
    let field = material_field_from(mat);
    let tet4 = HandBuiltTetMesh::cantilever_bilayer_beam(nx, ny, nz, l, w, t, &field);
    let mesh = Tet10Mesh::from_tet4(&tet4);

    let tol_x = 1e-9 * l;
    let pinned = pick_vertices_by_predicate(&mesh, |p| p.x <= tol_x);
    let tip_verts = pick_vertices_by_predicate(&mesh, |p| (p.x - l).abs() <= tol_x);
    let loaded: Vec<_> = tip_verts.iter().map(|&v| (v, LoadAxis::AxisZ)).collect();

    // Small tip force ensuring linear small-strain regime (tip deflection ~ 1e-3 * thickness)
    let k_est = 3.0 * mat.youngs_modulus * (w * t.powi(3) / 12.0) / l.powi(3);
    let f_total = k_est * (1e-3 * t);
    let f_per_v = f_total / tip_verts.len() as f64;
    let theta = Tensor::from_slice(&[f_per_v], &[1]);

    let bc = BoundaryConditions::new(pinned, loaded);
    let mut cfg = SolverConfig::skeleton();
    cfg.density = 0.0; // exact static equilibrium
    cfg.gravity_z = 0.0;
    // Scale absolute Newton tolerance to applied load and above f64 roundoff for GPa materials
    cfg.tol = (f_total * 1e-6).max(1e-6);
    cfg.max_newton_iter = 30;

    let solver = CpuTet10NHSolver::new(Tet10, mesh.clone(), NullContact, cfg, bc);
    let x0 = rest_positions_tensor(&mesh);
    let v0 = Tensor::zeros(&[3 * mesh.n_vertices()]);

    let step = solver.replay_step(&x0, &v0, &theta, 1.0);
    let mean_uz: f64 = tip_verts
        .iter()
        .map(|&v| {
            let idx = v as usize;
            step.x_final[3 * idx + 2] - mesh.positions()[idx].z
        })
        .sum::<f64>()
        / tip_verts.len() as f64;

    (f_total / mean_uz, mesh.n_tets(), mesh.n_vertices())
}

/// Run a 3D quadratic `Tet10` static FEM torsion test on a rectangular flexure strip
/// (`length_mm` along +X, `width_mm` along +Y, `thickness_mm` along +Z), clamped at `x = 0`,
/// with a pure twisting couple about the X centroidal axis applied at `x = length`.
///
/// NOTE: `x = 0` is fully clamped (zero axial warping at root) while `x = length` has free axial
/// warping (a clamped-free single-ended torsion test, whose warping stiffening factor equals
/// `vlasov_warping_factor(2 * L, w, t, mat)` by mid-plane anti-symmetry of a clamped-clamped beam
/// of length `2 L`!). Returns `(kappa_fem_nm_per_rad, n_tets, n_vertices)`.
#[must_use]
pub fn fem_clamped_free_torsion(
    nx: usize,
    ny: usize,
    nz: usize,
    length_mm: f64,
    width_mm: f64,
    thickness_mm: f64,
    mat: &Material,
) -> (f64, usize, usize) {
    let l = length_mm * MM;
    let w = width_mm * MM;
    let t = thickness_mm * MM;
    let field = material_field_from(mat);
    let tet4 = HandBuiltTetMesh::cantilever_bilayer_beam(nx, ny, nz, l, w, t, &field);
    let mesh = Tet10Mesh::from_tet4(&tet4);

    let tol_x = 1e-9 * l;
    let pinned = pick_vertices_by_predicate(&mesh, |p| p.x <= tol_x);
    let tip_verts = pick_vertices_by_predicate(&mesh, |p| (p.x - l).abs() <= tol_x);
    let loaded: Vec<_> = tip_verts.iter().map(|&v| (v, LoadAxis::FullVector)).collect();

    // Build a pure zero-net-force torque couple on the tip face about (y_c, z_c) = (w/2, t/2):
    // Assign force at each tip vertex v proportional to (-dz, +dy) so Σ F = 0 and Σ (r × F)_x = τ.
    let yc = 0.5 * w;
    let zc = 0.5 * t;
    let mut sum_r2 = 0.0;
    for &v in &tip_verts {
        let p = mesh.positions()[v as usize];
        let dy = p.y - yc;
        let dz = p.z - zc;
        sum_r2 += dy * dy + dz * dz;
    }

    let kappa_est = mat.shear_modulus() * rect_torsion_j(w, t) / l;
    let target_twist = 1e-3; // 1 mrad small-strain linear regime
    let torque_x = kappa_est * target_twist;
    let scale = torque_x / sum_r2;

    let mut theta_vec = Vec::with_capacity(3 * tip_verts.len());
    let mut f_norm_sq = 0.0;
    for &v in &tip_verts {
        let p = mesh.positions()[v as usize];
        let dy = p.y - yc;
        let dz = p.z - zc;
        let fy = -scale * dz;
        let fz = scale * dy;
        f_norm_sq += fy * fy + fz * fz;
        theta_vec.push(0.0);
        theta_vec.push(fy);
        theta_vec.push(fz);
    }
    let f_norm = f_norm_sq.sqrt();
    let theta = Tensor::from_slice(&theta_vec, &[theta_vec.len()]);

    let bc = BoundaryConditions::new(pinned, loaded);
    let mut cfg = SolverConfig::skeleton();
    cfg.density = 0.0;
    cfg.gravity_z = 0.0;
    cfg.tol = (f_norm * 1e-6).max(1e-6);
    cfg.max_newton_iter = 30;

    let solver = CpuTet10NHSolver::new(Tet10, mesh.clone(), NullContact, cfg, bc);
    let x0 = rest_positions_tensor(&mesh);
    let v0 = Tensor::zeros(&[3 * mesh.n_vertices()]);
    let step = solver.replay_step(&x0, &v0, &theta, 1.0);

    // Work-conjugate twist angle: φ = (Σ f · u) / τ_x (exact energy-consistent rotational compliance!)
    let mut work = 0.0;
    for (k, &v) in tip_verts.iter().enumerate() {
        let idx = v as usize;
        let p0 = mesh.positions()[idx];
        let ux = step.x_final[3 * idx] - p0.x;
        let uy = step.x_final[3 * idx + 1] - p0.y;
        let uz = step.x_final[3 * idx + 2] - p0.z;
        work += theta_vec[3 * k] * ux + theta_vec[3 * k + 1] * uy + theta_vec[3 * k + 2] * uz;
    }
    let phi_work = work / torque_x;
    (torque_x / phi_work, mesh.n_tets(), mesh.n_vertices())
}

/// Cross-check analytical bending & Vlasov clamped-warping torsion directly against
/// CortenForge `sim::soft` quadratic `Tet10` 3D FEM on a representative flexure coupon.
#[must_use]
pub fn validate_flexure_with_tet10_fem(
    length_mm: f64,
    width_mm: f64,
    thickness_mm: f64,
    mat: &Material,
) -> FemValidationReport {
    let l = length_mm * MM;
    let w = width_mm * MM;
    let t = thickness_mm * MM;

    let (fem_bend, n_tets, n_verts) =
        fem_cantilever_bending(10, 4, 2, length_mm, width_mm, thickness_mm, mat);
    // Timoshenko cantilever stiffness with wide-plate anticlastic modulus interpolation
    let ib = w * t.powi(3) / 12.0;
    let shear_k = 5.0 / 6.0;
    let e_eff = if w / t >= 4.0 {
        mat.youngs_modulus / (1.0 - mat.poisson * mat.poisson)
    } else {
        mat.youngs_modulus
    };
    let analytic_bend = 1.0 / (l.powi(3) / (3.0 * e_eff * ib) + l / (shear_k * mat.shear_modulus() * w * t));

    let (fem_torsion, _, _) =
        fem_clamped_free_torsion(10, 4, 2, length_mm, width_mm, thickness_mm, mat);
    let roark_free = mat.shear_modulus() * rect_torsion_j(w, t) / l;
    // Clamped at x=0, free warping at x=L corresponds by symmetry to half of a 2L clamped-clamped strip!
    let vlasov_clamped = roark_free * vlasov_warping_factor(2.0 * l, w, t, mat);

    FemValidationReport {
        fem_bending_n_per_m: fem_bend,
        analytic_bending_n_per_m: analytic_bend,
        bending_rel_diff: (fem_bend - analytic_bend).abs() / analytic_bend,
        fem_torsion_nm_per_rad: fem_torsion,
        roark_free_torsion_nm_per_rad: roark_free,
        vlasov_clamped_torsion_nm_per_rad: vlasov_clamped,
        torsion_vs_vlasov_rel_diff: (fem_torsion - vlasov_clamped).abs() / vlasov_clamped,
        n_tets,
        n_vertices: n_verts,
    }
}

/// Time-domain `cortenforge::sim::mujoco` verification of a suspended torsion bar:
/// simulates free oscillation with stiffness `kappa_nm_per_rad` and inertia `izz_kg_m2` and
/// measures the resonant frequency `f_0` from zero crossings!
pub fn mujoco_verify_torsion_freq_hz(
    kappa_nm_per_rad: f64,
    izz_kg_m2: f64,
    bar_mass_kg: f64,
) -> Result<f64, String> {
    let f_est = (kappa_nm_per_rad / izz_kg_m2).sqrt() / (2.0 * PI);
    let period = 1.0 / f_est;
    let dt = (period / 400.0).min(0.005);
    let xml = format!(
        r#"
<mujoco model="torsion_bar">
  <option timestep="{dt:.8}" integrator="RK4" gravity="0 0 0"/>
  <worldbody>
    <body name="dumbbell" pos="0 0 0">
      <inertial pos="0 0 0" mass="{bar_mass_kg:.8}" diaginertia="{izz:.10} {izz:.10} {izz:.10}"/>
      <joint name="torsion" type="hinge" axis="0 0 1" stiffness="{kappa_nm_per_rad:.10}" damping="0"/>
      <geom type="capsule" fromto="-0.05 0 0 0.05 0 0" size="0.004"/>
    </body>
  </worldbody>
</mujoco>"#,
        izz = izz_kg_m2,
    );

    let model = load_xml(&xml).map_err(|e| format!("MJCF load failed: {e:?}"))?;
    let mut data = mujoco::make_data(&model);
    data.qpos[0] = 1e-3; // 1 mrad initial twist

    let mut crossings = Vec::new();
    let mut prev_q = data.qpos[0];
    let mut prev_t = 0.0;
    let steps = (3.5 * period / dt).ceil() as usize;
    for _ in 0..steps {
        step_checked(&model, &mut data).map_err(|e| format!("MJCF step failed: {e:?}"))?;
        let q = data.qpos[0];
        let t = data.time;
        if prev_q > 0.0 && q <= 0.0 {
            // Linear interpolation of downward zero-crossing time
            let frac = prev_q / (prev_q - q);
            crossings.push(prev_t + frac * (t - prev_t));
        }
        prev_q = q;
        prev_t = t;
    }

    if crossings.len() < 2 {
        return Err(format!("expected >= 2 zero crossings, got {}", crossings.len()));
    }
    let avg_period = (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64;
    Ok(1.0 / avg_period)
}
