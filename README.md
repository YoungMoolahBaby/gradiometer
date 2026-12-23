# gradiometer

A modular, pure-Rust engineering suite for high-tier room-temperature gravity gradiometers
targeting security void, tunnel, hidden-room, and shielded-mass detection, modelled with
[CortenForge](https://github.com/via-balaena/CortenForge) 0.10.0.

```
cargo test --workspace                            # 121/121 verified physics, FEM, stochastic MuJoCo/RAG, servo, TED/UHV/NEG, EM, 3D self-grav, USGS/tilt seismic, optics/thermal, shock, 3-axis triaxial, CAD & 2D multi-hyp inversion checks
cargo clippy --workspace --all-targets -- -D warnings  # zero-warning CI gate
cargo run                                         # full 6-class suite: checks, trade study, Gate 4 opt, Layers 2A–5A + D1–D10b
cargo run -- --json report.json                   # export machine-readable scorecard + optimization JSON
cargo run -- --fab out_fab/                       # export watertight STL + 3MF BOM parts, cutaway assembly & bom.json
```

## Workspace Architecture (Core + Pluggable Variations)

- **`crates/grad-core`**: Shared physics kernel—parallel `Lumps` voxel gravity & `param_gradient`,
  exact analytical primitives (sphere, Nagy cuboid, infinite/finite 2D tunnels), cited material
  library, viscous + structural (`1/f`, Saulson 1990) thermal noise, optical/capacitive readouts,
  4 deployment environments, deterministic Monte Carlo CMRR/tolerance engine, CortenForge housing
  self-gravity + CTE thermal drift, and unified `GradiometerVariant` trait.
- **`crates/grad-variants`**: Six physical instrument classes built on `grad-core` + CortenForge `Solid` CAD:
  1. `linear` — vertical linear spring-mass baseline (1000 Hz study nominal & 10 Hz softened)
  2. `gas` — Geometric Anti-Spring (Ni-Span-C Elinvar, models `Q_eff = Q/η` and `1g` drift)
  3. `crossed_bar` — Monolithic Fused-Silica Taut-Band Crossed-Bar Torsion Scissors (3-axis Full Tensor + watertight BOM CAD)
  4. `rag` — 3-Disk Full-Tensor Rotating Accelerometer Gradiometer (`2ω` lock-in demodulation)
  5. `quantum_atom` — Differential Cold-Atom ⁸⁷Rb Interferometer (`Nature` 2022 portable & 4ħk LMT)
  6. `superconducting` — Cryogenic 4.2 K Niobium + DC-SQUID Superconducting SGG (Paik/Moody class)
- **`crates/grad-mission`**: 3D security scenes, Neyman-Pearson detection, clutter-robust VarPro 3D full-tensor inversion (unknown-azimuth/dipping & finite-length tunnels on 2D grids), 5-way BIC/GLRT Bayesian target classifier, Fisher/CRLB, Gate 4 optimizer, and 100 m security corridor survey planner.

## Key Results (`cargo run`, 2026-12-22, 121/121 physics checks passing, D1–D10b + L5A)

### 100 m Border-Corridor Sweep (10 m deep 2 m tunnel, >=5σ worst-case, <=0.25 m depth 1σ)

| Class | All-Up Mass | Power | Spacing | Dwell | Floor (E) | Worst SNR | Depth 1σ | Sweep Time | Meets Spec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `crossed_bar_opt` *(room-temp, 3-axis 1g)* | **17.5 kg** *(8-part BOM+elec)* | **8.5 W** | 5.0 m | 5 s | **0.015 E** | **856.7σ** | **0.010 m** | **7.0 min** | **YES** |
| `rag_ftg` *(room-temp, 3-disk 2ω)* | **60.9 kg** *(6-part BOM+elec)* | **95.7 W** | 5.0 m | 5 s | **0.203 E** | **61.6σ** | **0.146 m** | **7.0 min** | **YES** |
| `quantum_rb87` *(Nature 2022 class)* | 51.2 kg | 450 W | 2.5 m | 300 s | 1.257 E | 8.0σ | 1.011 m | 215.2 min | NO |
| `quantum_lmt4` *(next-gen 4ħk)* | 86.7 kg | 450 W | 5.0 m | 5 s | 0.287 E | 30.3σ | 0.206 m | 7.0 min | **YES** |
| `sgg_4k_squid` *(4.2 K cryo)* | 68.0 kg | 1200 W | 5.0 m | 5 s | **0.009 E** | **1343.0σ** | **0.007 m** | **7.0 min** | **YES** |

| Variant | Quiet (60 s) | Urban (60 s) | Portal (30 s) | Mobile (10 s) | 1g Sag | Primary Bottleneck |
|---|---:|---:|---:|---:|---:|---|
| `linear_1000hz` (study) | 3237 E | 6091 E | 1853 E | 25606 E | 0.000 mm | 1g `dE/dT` drift |
| `linear_10hz` | 2252 E | 5629 E | 225 E | 1975 E | 2.484 mm | 1g `dE/dT` drift |
| `gas_elinvar` | 863 E | 2157 E | 86.3 E | 5162 E | 0.276 mm | 1g `dE/dT` drift |
| `crossed_bar_ft` (3-axis) | **0.004 E** | **0.081 E** | **0.002 E** | 18.71 E | **0.000 mm** | drift / centrif / lin_vib |
| `crossed_bar_opt` (17.5 kg, 3-axis 1g) | **0.0142 E** | **0.254 E** | — | — | **0.009 mm*** | triaxial 1g + tilt vib |
| `rag_ftg` (60.9 kg, 3-disk 2ω) | 0.058 E | 0.273 E | 0.083 E | 83.97 E | 0.325 mm* | 3ω heterodyne / thermal |

*\*`rag_ftg` sag is closed-loop-nulled `1ω` dynamic component on canted umbrella disks.*

See [docs/PLAN.md](docs/PLAN.md) and [docs/CORTENFORGE.md](docs/CORTENFORGE.md).

Licensed under MIT or Apache-2.0, at your option.
