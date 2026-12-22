# CortenForge findings

Notes from using the published `cortenforge` 0.10.0 crates. Paths are under
`~/.cargo/registry/src/*/cortenforge-*-0.10.0/src/`.

- **works** (2026-12-22): `mechanism::mass::mass_properties` (mechanism/mass.rs) agrees with ours to
  1.5e-4 on a hollowed rod. Our gravity model copies its way of cutting a shape into cubes, on a
  fixed lattice instead of one that moves with the shape's bounds, so that changes are smooth.
- **works** (2026-12-22): `Solid::param_gradient` gives the change of gravity with a wall's
  thickness to 2.4e-5 of rebuilding the shape. Flat walls in line with the lattice need care: the
  cubes on either side each count half (`Lumps::per_mm_of`).
- **works** (2026-12-22): `Solid::mesh(resolution_mm)` returns an `AttributedMesh` whose
  `.geometry` is an `IndexedMesh`, and `cortenforge::mesh::io::save_stl(&mesh.geometry, path, true)`
  cleanly exports binary STL meshes for multi-part CSG assemblies (tested up to 250k triangles).
- **docs** (2026-12-22): `Solid::shell(t)` says it hollows a solid "to the given wall thickness"
  (solid/ops.rs), but `|f| - t` puts `t` on both sides of the surface: the wall is `2t` thick.
  Checked by mass, to 1.5e-5.
- **API** (2026-12-22): only spheres, shells, rounds, offsets and smooth blends take adjustable
  parameters (solid/params.rs). A box's or cylinder's sides can't, and a `Solid::user_fn` always
  answers 0 for a parameter's effect (param_gradient.rs:47), without a warning.
- **API** (2026-12-22): facade module paths in `cortenforge` 0.10.0 are `cortenforge::cf_design`
  and `cortenforge::mesh::io` (not `cortenforge::cf_mesh`). `save_stl` takes 3 args:
  `(mesh: &IndexedMesh, path: P, binary: bool)`.
- **works** (2026-12-22): `cortenforge::sim::soft` (`CpuTet10NHSolver<Tet10Mesh>` with
  `SolverConfig::density = 0.0` for exact static equilibrium) solves 3D Neo-Hookean bending to
  1.88% of Timoshenko-plate theory and clamped-end torsion to 0.57% of Vlasov restrained-warping
  theory (capturing +6.9% 3D warping stiffening over free-warping Roark) on a 480-element Tet10
  fused-silica coupon.
- **gotcha** (2026-12-22): `SolverConfig::tol` in `sim::soft` is an *absolute* force residual norm
  in Newtons. For stiff GPa materials (`E = 72.7 GPa`), f64 roundoff on `f_int(x)` sits around
  `1e-9 N`; setting `tol = 1e-10` triggers an Armijo stall at machine precision. Scaling
  `cfg.tol = (applied_force * 1e-6).max(1e-6)` converges cleanly.
- **works** (2026-12-22): `cortenforge::sim::mujoco` (`sim::bridge::load_xml` + `step_checked`,
  RK4 integrator) matches the 6-DOF analytical torsion frequency (`0.3000 Hz`) to `1.2e-4`, and
  cleanly drives 4-DOF closed-loop `data.qfrc_applied` nonlinear electrostatic rebalance at 200 Hz
  (7,000 RK4 steps in <0.15 s).
- **gotcha** (2026-12-22): `cortenforge::mesh::repair::RepairParams::default()` sets
  `degenerate_aspect_ratio = 1000.0`, which deletes valid high-aspect-ratio marching-cubes sliver
  triangles from `Solid::mesh(...)` and punches boundary holes into an otherwise watertight CAD
  mesh. Always use `RepairParams::for_cad()` (`degenerate_aspect_ratio = f64::INFINITY`) for
  SDF-meshed solids; all 4 BOM parts then pass `validate_mesh` 100% watertight & manifold.
- **works** (2026-12-22): `cortenforge::mesh::io::save_3mf` exports mm-unit 3MF archives natively
  alongside `save_stl` (`binary = true`).
