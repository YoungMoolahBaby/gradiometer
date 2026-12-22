# gradiometer

A modular, pure-Rust engineering suite for high-tier room-temperature gravity gradiometers
targeting security void, tunnel, hidden-room, and shielded-mass detection, modelled with
[CortenForge](https://github.com/via-balaena/CortenForge) 0.10.0.

```
cargo test --workspace            # 67/67 verified physics, FEM, MuJoCo, servo, clutter & CAD checks
cargo run                         # full suite: checks, trade study, Gate 4 opt, Layers 2A/2B/2C/3B/3A
cargo run -- --json report.json   # export machine-readable scorecard + optimization JSON
cargo run -- --fab out_fab/       # export watertight STL + 3MF BOM parts, cutaway assembly & bom.json
```

## Workspace Architecture (Core + Pluggable Variations)

- **`crates/grad-core`**: Shared physics kernel—parallel `Lumps` voxel gravity & `param_gradient`,
  exact analytical primitives (sphere, Nagy cuboid, infinite/finite 2D tunnels), cited material
  library, viscous + structural (`1/f`, Saulson 1990) thermal noise, optical/capacitive readouts,
  4 deployment environments, deterministic Monte Carlo CMRR/tolerance engine, CortenForge housing
  self-gravity + CTE thermal drift, and unified `GradiometerVariant` trait.
- **`crates/grad-variants`**: Four architectures built on `grad-core` + CortenForge `Solid` CAD:
  1. `linear` — vertical linear spring-mass baseline (1000 Hz study nominal & 10 Hz softened)
  2. `gas` — Geometric Anti-Spring (Ni-Span-C Elinvar, models `Q_eff = Q/η` and `1g` drift)
  3. `crossed_bar` — Monolithic Fused-Silica Crossed-Bar Torsion Scissors (3-axis Full Tensor)
  4. `rag` — 3-Disk Full-Tensor Rotating Accelerometer Gradiometer (`2ω` lock-in demodulation)
- **`crates/grad-mission`**: 3D security scenes (smuggling tunnels, hidden rooms, shielded high-Z
  contraband, operator clutter), Neyman-Pearson detection / 5σ max depth, Levenberg-Marquardt
  5-component full-tensor 3D inversion, and Gate 4 constrained multidisciplinary optimizer.

## Key Results (`cargo run`, 2026-12-22, 67/67 physics checks passing)

| Variant | Quiet (60 s) | Urban (60 s) | Portal (30 s) | Mobile (10 s) | 1g Sag | Primary Bottleneck |
|---|---:|---:|---:|---:|---:|---|
| `linear_1000hz` (study) | 3237 E | 6092 E | 1853 E | 25515 E | 0.000 mm | 1g `dE/dT` drift |
| `linear_10hz` | 2252 E | 5629 E | 225 E | 1971 E | 2.484 mm | 1g `dE/dT` drift |
| `gas_elinvar` | 863 E | 2158 E | 86.3 E | 5144 E | 0.276 mm | 1g `dE/dT` drift |
| `crossed_bar_ft` (3-axis) | **0.003 E** | **0.099 E** | **0.003 E** | 15.72 E | **0.001 mm** | centrif / lin_vib |
| `crossed_bar_opt` (9.36 kg) | **0.009 E** | — | — | — | **0.001 mm** | portable constrained |
| `rag_ftg` (3-disk 2ω) | 0.116 E | 0.139 E | 0.164 E | **4.53 E** | 0.324 mm* | optical readout / vib |

*\*`rag_ftg` sag is closed-loop-nulled `1ω` dynamic component on canted umbrella disks.*

See [docs/PLAN.md](docs/PLAN.md) and [docs/CORTENFORGE.md](docs/CORTENFORGE.md).

Licensed under MIT or Apache-2.0, at your option.
