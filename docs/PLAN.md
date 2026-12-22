# Plan

The goal: a high-tier room-temperature gravity gradiometer suite for security void/tunnel/room
detection, built as a shared physics core + pluggable mechanical variations in pure Rust on
CortenForge 0.10.0.

## Status

| Step / Gate | What | Status |
|---|---|---|
| Step 1 | Gravity model: CortenForge `Solid` -> `Lumps`, exact cuboid/ball/2D-tunnel, `param_gradient` | done 2026-12-22 |
| Core + Gate 1 | Workspace (`grad-core`), materials, seeded Monte Carlo tolerance/CMRR engine | done 2026-12-22 |
| Gate 2 | Viscous & structural (`1/f`, Saulson 1990) thermal noise + optical/capacitive readouts + 4 deployment environments | done 2026-12-22 |
| Gate 3 | CortenForge housing self-gravity + uniform (`-3αΓ`) and asymmetric thermal-gradient CTE drift + vertical `1g` spring `dE/dT` drift | done 2026-12-22 |
| Variations | 4 pluggable architectures (`linear`, `gas`, `crossed_bar`, `rag`) on unified `GradiometerVariant` scorecard | done 2026-12-22 |
| Gate 4 + Mission | Constrained joint optimizer (`<= 12 kg`, `f0 >= 0.30 Hz`, `SF >= 3`, `sep >= 5x`), 3D full-tensor LM inversion, STL export | done 2026-12-22 |
| Layer 2A | 6-DOF tensioned-beam & Vlasov warping mechanics, `TautBand` vs `TopHanging`, CortenForge `Tet10` 3D FEM & `MuJoCo` RK4 verification | done 2026-12-22 |
| Layer 2B | First-principles electrostatic force-rebalance, 1 kHz AC-carrier trim (kills patch-potential back-action), derived CMRR, PID+notch stability | done 2026-12-22 |
| Layer 2C | Clutter-robust VarPro multi-target 3D inversion (tunnel + vehicle + 200 E wall bg), analytical Fisher/CRLB (verified vs 120-trial MC), GLRT threat classifier | done 2026-12-22 |

## Key Physics Findings (all numbers from `cargo run`, 2026-12-22, 38/38 checks passing)

1. **Static vertical springs hit a $1g$ thermoelastic wall (`linear` & `gas`):**
   Supporting Earth's $g_0$ creates a $g_0/B \approx 2\times 10^{10}\text{ E}$ internal bias. Even a
   $2\text{ mK}$ temperature gradient across two vertical springs drives **2,252 E** drift in silicon
   (`linear_10hz`) and **863 E** even in Ni-Span-C Elinvar (`gas_elinvar`). Additionally, GAS
   dilutes structural $Q$ by $\eta$ ($Q_{\text{eff}} = Q_{\text{mat}}/\eta$, Cella et al. 2005).
2. **Monolithic Crossed-Bar Torsion (`crossed_bar_ft`) eliminates both $1g$ sag and $1g$ drift:**
   Gravity loads the stiff vertical ribbon axis ($0.002\text{ mm}$ axial sag), while orthogonal bars
   sense gradients in the scissors mode—mechanically rejecting linear accel (to $1.3\times 10^{-17}$
   when balanced) and common angular accel. Under a 12 kg / 0.30 Hz portable constraint, Gate 4
   optimization reaches **0.0082 E** (quiet, 60 s dwell), **0.146 E** (urban, baseline head), and
   **0.004 E** (fixed portal, heavy head).
3. **Rotating Accelerometer (`rag_ftg`) wins high-drift / mobile regimes:**
   $2\omega$ lock-in demodulation eliminates DC spring drift ($0.000\text{ E}$ drift), yielding
   **0.116 E** (quiet), **0.139 E** (urban), and **4.53 E** (mobile rover with FOG gimbal -> 7.5 m
   5σ tunnel detection depth).
4. **2D tunnels are 2–7× stronger than the Step 1 sphere proxy:**
   A 2 m diameter horizontal tunnel in 2500 kg/m³ rock gives **116.5 E @ 3 m**, **41.9 E @ 5 m**,
   **10.48 E @ 10 m** (exact infinite-cylinder model).

## Next Engineering Deep Dives (Layer 3 — Fabrication & Digital Twin)

- **Layer 3A — Parametric CortenForge Assembly & Fabrication Package:** Full printable/wire-EDM/laser-silica CAD assembly (3-axis octahedral Invar-36 vacuum chamber, monolithic taut-band silica flexure blank, tungsten bobs, gold guard-ring electrode mounts) with `cf_mesh` printability/wall-thickness checks, BOM, and STEP/STL/3MF exports.
- **Layer 3B — Coupled Time-Domain `cortenforge::sim::mujoco` Closed-Loop Digital Twin:** Simulate the actual 3-axis scissors dumbbells + PID+notch electrostatic servo + seismic floor shaking + passing tunnel/vehicle in time domain end-to-end.
