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
