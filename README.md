# gradiometer

A modular, pure-Rust engineering suite for high-tier room-temperature gravity gradiometers
targeting security void, tunnel, hidden-room, and shielded-mass detection, modelled with
[CortenForge](https://github.com/via-balaena/CortenForge) 0.10.0.

```
cargo test --workspace                                 # 133/133 verified physics checks + SVG & JSON report unit tests
cargo clippy --workspace --all-targets -- -D warnings  # zero-warning CI gate
cargo run -- check                                     # fast 133/133 physics verification gate only
cargo run -- trade                                     # target signals + 6-class architecture scorecard
cargo run -- optimize                                  # Gate 4 constrained optimization + D1–D9 reports
cargo run -- twin                                      # Layer 3B + D7 stochastic MuJoCo twin + D12 RLS feedforward
cargo run -- fab out_fab/                              # Layer 3A + D6 + D10b BOM/CAD check + STL/3MF/3-chamber/RAG export
cargo run -- survey                                    # Layers 2C, 4B, 5A, 5B, D11, D12 terrain/QA/multi-env/mobile trade
cargo run -- report out_report/                        # full deliverable bundle: report.json (D1–D12) + 4 SVG plots + SUMMARY.md
cargo run                                              # full verified suite (`all`, also accepts --json/--fab/--stl/--plots)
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
- **`crates/grad-mission`**: 3D security scenes, exact `HᵀH` GLS Fisher/CRLB & 6-ch matched-filter detection, clutter-robust VarPro 3D full-tensor inversion (blind azimuth/dipping & finite-length stopped tunnels on 2D grids), 6-way BIC/GLRT Bayesian target classifier, 3D CortenForge terrain gravity subtraction & per-material terrain-marginalized VarPro, Laplace-closure station-fault gating & Earth `3086 E` tripod-tilt QA, Gate 4 optimizer, and multi-environment 100 m corridor survey planner.

## Key Results (`cargo run`, 2026-12-22, 133/133 physics checks passing, D1–D12 + L5A–L5B)

### 100 m Border-Corridor Sweep (Exact `HᵀH` GLS & 6-ch SNR, 10 m deep 2 m tunnel, >=5σ)

| Class | Head SWaP | Gain | Quiet Tripod (`<=0.25 m`) | Urban Tripod (D9 Tilt) | Mobile `1.0 m/s` Drive-By (Nav-Gimbal+FF, `1.7 min`) |
|---|---|---:|---|---|---|
| `crossed_bar_opt` *(room-temp, 3-axis 1g)* | **17.5 kg / 8.5 W** | 1.155 | **0.017 E / 677.8σ / 7.0 m (YES)** | **0.28 E / 40.7σ / 8.8 m (YES)** | `59.6 kg / 118 W`: **1.685 E / 5.7σ / 1.09 m (YES)** |
| `rag_ftg` *(room-temp, 3-disk 2ω)* | 60.9 kg / 95.7 W | 1.155 | 0.235 E / 48.7σ / 7.0 m (YES) | 0.44 E / 26.1σ / 15.8 m (YES) | `101.4 kg / 206 W`: **0.859 E / 11.1σ / 0.56 m (YES)** |
| `quantum_rb87` *(Nature 2022 class)* | 51.2 kg / 450 W | 1.000 | 1.257 E / 8.0σ / 215.2 m (NO) | 10.08 E / 1.0σ (NO) | — |
| `quantum_lmt4` *(next-gen 4ħk)* | 86.7 kg / 450 W | 1.000 | 0.287 E / 30.3σ / 7.0 m (YES) | 3.00 E / 3.3σ (NO) | `128.7 kg / 560 W`: 0.492 E / 19.5σ / 0.37 m (YES) |
| `sgg_4k_squid` *(4.2 K cryo)* | 68.0 kg / 1200 W | 1.000 | **0.009 E / 1343.0σ / 7.0 m (YES)** | **0.08 E / 160.2σ / 7.0 m (YES)** | `110.0 kg / 1310 W`: **0.013 E / 841.2σ / 0.01 m (YES)** |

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
