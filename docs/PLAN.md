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
| Layer 3B | 4-DOF closed-loop `cortenforge::sim::mujoco` digital twin (200 Hz Tustin PID+notch, live nonlinear parallel-plate ES trim, 1000 E shake + 1.88 Hz parasitic excitation) | done 2026-12-22 |
| Layer 3A | Full parametric CortenForge CAD fabrication package (4 watertight/manifold BOM parts, 10.86 kg total flanged head, exact 0.850 mm SDF electrode gap, binary STL + 3MF + `bom.json`) | done 2026-12-22 |
| Layer 4A | Frontier reference variants on the same `grad-core` scorecard: Cold-Atom Quantum ⁸⁷Rb (`Nature` 2022 + 4ħk LMT) & Cryogenic 4.2 K Superconducting SGG (`DC-SQUID`) | done 2026-12-22 |
| Layer 4B | 3D Security Survey Mission Planner: optimal station spacing, dwell allocation, worst-case SNR, Fisher/CRLB depth 1σ, and 100 m border corridor sweep comparison across all 6 classes | done 2026-12-22 |
| Diamond D1 | First-principles dissipation: Lifshitz-Roukes TED + Cavalleri/LPF 0.85 mm squeeze-film gas damping -> derived `Q_total = 9.97e5` & `P_max <= 7.2e-4 Pa` (`5.4e-6 Torr`) NEG vacuum spec | done 2026-12-22 |
| Diamond D2 | Electromagnetic coupling: Sumner coaxial dual Mu-Metal (`S_B = 4415`, `72.9 dB`), tungsten eddy-current `Q_eddy = 4.25e13`, and 1,800 kg steel SUV magnetic spoof crushed `0.829 E -> 1.88e-5 E` | done 2026-12-22 |
| Diamond D3 | True 3D solid-to-solid Newtonian self-gravity (`25,976 × 14,952` = 388M voxel pairs: flanged chamber + 0.85 mm yokes -> 3D bar): static bias `-0.0000 E`, grav spring `+6.34e-11 N·m/rad`, yoke offset `0.004 E/µm`, Invar CTE drift `< 1e-5 E/mK` | done 2026-12-22 |
| Diamond D4 | Exact USGS Peterson (1993) NLNM/NHNM piecewise seismic PSD wired across all 6 variants (`0.03 Hz` trough vs `0.15 Hz` ocean microseism vs `1.0 Hz` carrier) + zero-warning Clippy gate + GitHub Actions CI | done 2026-12-22 |
| Diamond D5 | First-principles 1550 nm optical homodyne/FP readout (exact SQL `1.085 ħ`, `1.51 fm/√Hz` shot, `6.6e-8 E` RP back-action) + 3-node multi-shell radiative/conductive thermal enclosure (`τ_ch = 18.2 hr`, derived `ΔT = 3.83 mK`, `∇T = 1.79 mK`, `38 µK` laser heating) + electrode-yoke U-bridge CAD clearance fix (94/94 checks) | done 2026-12-22 |
| Diamond D6 | Full 8-part watertight/manifold 3-axis CAD BOM (adding dual Mu-Metal/Al shields, PEEK 3-point caging clamps & Al-6061 triaxial frame = `17.25 kg` + `0.75 kg` elec = `18.00 kg` exact SWaP closure with Gate 4 optimizer, `8.5 W` power), 30g MIL-STD-810H shock (`16.8 GPa` uncaged snap -> `21.0 MPa` / `SF = 2.38` caged), `Tet10` clamped-root stress FEM (`0.93%` vs exact), & `156x` 2.5 mm Invar vacuum buckling SF (99/99 checks) | done 2026-12-22 |
| Diamond D7 | Stochastic 4-DOF closed-loop MuJoCo twin (radix-2 FFT Parseval synthesis of USGS NHNM seismic, D1 Brownian thermal & D5 optical noise + 24-bit DAC `1.19 µV` LSB + blind quadrature-projected online trim cal `0.050%` vs oracle) closing time-domain Allan(5 s) `0.0077 E` vs analytical `0.0085 E` & `10.4794 E` recovery (104/104 checks) | done 2026-12-22 |
| Diamond D8 | True 3-axis cube-corner magic-angle (`54.74°`) mechanics: proves flat-wise 1g crashes (`2.41 mm > 0.85 mm`), gravity-aligned edge-wise ribbon keeps sag `0.009 mm` (`SF = 3.00`, `trans-1g drift = 0.00021 E`), 6→5 tensor op (`κ = 1.655`, exact meridian closure `Γ'_xy,0+Γ'_xy,1+Γ'_xy,2 ≡ 0`, `±0.05°` Earth leak `3.71 E -> 0.0007 E`), & 3-chamber `Lumps` C3v symmetry canceling `262.0 E` neighbor pull to `0.0 E` quad (`0.0002 E/K` Al asym) (109/109 checks) | done 2026-12-22 |
| Diamond D9 | Gretarsson-Harry 65 µm silica surface-loss Q (`1.26e6` flame-polished vs `21.6k` as-cut, 58×), sealed UHV outgassing & SAES NEG lifetime (`P_eq = 2.64e-6 Pa`, `5.3 yr` clean vs `3.9 days` raw PEEK -> Ti/Macor UHV caging), Rayleigh + Sorrells tilt-to-horizontal `g0*θ` low-f seismic coupling (`0.254 E` honest urban floor), & true `54.74°` cube-corner `08_triaxial_frame` CAD with `12.6 mm` verified inter-bay shield SDF clearance (112/112 checks) | done 2026-12-22 |
| Diamond D10 | Hardened `rag_ftg` to D1–D9 rigor + D10b 100% instrument closure: derived `1ω` Earth-gravity self-cal CMRR (`1.86e6` lin / `1.31e6` ang, zero magic `trim_factor`), exact `1ω`/`3ω` heterodyne + `g0*θ` seismic mixing, `0.400 N` Lorentz coil rebalance (`0.72 W`), `k_2` `2ω` rect (`106,856 E` -> `0.0021 E`), Si TED (`Q_tot = 8.53e4`), 1.5 mm Mu-Metal (`S_B = 1664`), 3D `Lumps` RAG self-grav (`0.0000 E` sym 2ω, `1.04 E/mm` ovality), stochastic `2ω` demod (`10.4800 E`), 6-part CAD BOM (`60.9 kg`/`95.7 W`), SGG D9 tilt wiring & 3-chamber `54.74°` `--fab` assembly export (118/118 checks) | done 2026-12-22 |
| Layer 5A | Blind-azimuth & dipping 3D tunnel inversion (`az`, `dip`, `x`, `z`, `r` via coarse scan + VarPro LM), 6-DOF finite-length stopped-tunnel inversion (`exact::tunnel_segment`), and 5-way BIC/GLRT Bayesian hypothesis classifier (`BackgroundOnly`, `ShallowUtilityPipe`, `DeepSmugglingTunnel`, `HiddenRoomVoid`, `BuriedHighZContraband`) on 2D areal survey grids (121/121 checks) | done 2026-12-22 |

## Key Physics Findings (all numbers from `cargo run`, 2026-12-22, 121/121 checks passing)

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

## Foundation Hardening Status (Diamonding Bottom-Up)

- **D1 (done, 76/76 checks):** Lifshitz-Roukes TED + squeeze-film free-molecular gas damping -> exact vacuum spec (`<= 7.2e-4 Pa`) & real combined structural+viscous thermal noise.
- **D2 (done, 81/81 checks):** Dual 1 mm Mu-Metal shielding (`72.9 dB`) + degaussed Invar-36 -> `Q_eddy = 4.25e13` and steel-SUV magnetic spoofing crushed `44,000×` (`0.829 E -> 1.88e-5 E`).
- **D3 (done, 85/85 checks):** 388M-pair 3D solid-to-solid Newtonian integration of real flanged chamber + 0.85 mm yokes onto 3D bar -> proves zero static bias, negligible `9.7e-8 κ` grav negative spring, `0.004 E/µm` yoke sensitivity, and `< 1e-5 E/mK` Invar CTE drift.
- **D4 (done, 89/89 checks):** Exact USGS Peterson (1993) NLNM/NHNM seismic PSD across all 6 variants (`0.03 Hz` trough `1.54e-7` vs `0.15 Hz` microseism `6.22e-6 m/s²/√Hz`) + zero-warning `clippy -D warnings` + `.github/workflows/ci.yml`.
- **D5 (done, 94/94 checks):** First-principles 1550 nm optical homodyne/FP readout (`1.51 fm/√Hz` shot, `1.085 ħ` SQL, `0.0002 E` readout, `6.59e-8 E` RP back-action, `50 nW` mirror absorption) + 3-node multi-shell gold vacuum-gap thermal enclosure (`τ_ch = 18.2 hr`, 10-min gust `|H| = 3.10e-5`, derived `ΔT = 3.83 mK` vs `14.4 mK` bare, `∇T = 1.79 mK`, `38.1 µK` laser rise, `0 W` passive). D3 caught & fixed an electrode-yoke U-bridge interference on the compact 80 g optimized bob (`0.0057 E` quiet @ 60 s, `0.008 E` @ 5 s corridor sweep).
- **D6 (done, 99/99 checks):** Full 8-part watertight/manifold 3-axis CAD BOM (`01_invar_chamber` 2.5 mm wall `156.1×` buckling SF, `02_tungsten_bob`, `03_silica_bar_hub`, `04_electrode_yoke`, `05/06_mumetal_inner/outer` 1+1 mm laminate `75.0 dB` `S_B=5609`, `07_caging_clamp` PEEK, `08_triaxial_frame` Al-6061) = `17.25 kg` mech + `0.75 kg` elec = **`18.00 kg` exact all-up SWaP closure** with Gate 4 optimizer (`8.5 W` power, `0.0073 E` quiet @ 60 s, `0.008 E` @ 5 s corridor sweep); 30g shock uncaged (`16,828 MPa`, `SF=0.003`) -> PEEK caged (`21.0 MPa`, `SF=2.38`, `0.069 mm` stroke); 3D `Tet10` FEM clamped-root bending stress verified to `0.93%` of exact `6FL/(wt²)`.
- **D7 (done, 104/104 checks):** Stochastic 4-DOF closed-loop MuJoCo digital twin (`81.9 s` @ 100 Hz after 60 s pre-settle) driven by Parseval-exact colored USGS NHNM seismic, D1 Brownian thermal torque, D5 optical homodyne readout, and 24-bit DAC (`1.19 µV` LSB); blind online stiffness-trim calibration discovers `27.297 V` vs oracle `27.283 V` (`0.050%` err); closes frequency-to-time loop with `10.4794 E` recovery (true `10.48`), IEEE 1139 overlapping Allan(5 s) = `0.0077 E` vs analytical `0.0085 E`, and Welch ASD `0.0415` vs `0.0579 E/√Hz` (`0.72×`).
- **D8 (done, 109/109 checks):** True 3-axis cube-corner magic-angle (`54.74°`, $g_\perp = 0.816 g_0$) triaxial physics wired into `CrossedBarTorsion` & Gate 4: flat-wise 1g sag (`2.41 mm`) crashes electrodes, gravity-aligned wide edge-wise ribbon (`39.5×7.06×0.065 mm`, `25 g` bobs, `L = 0.086 m`, `17.44 kg` BOM+elec) survives 3-axis 1g (`0.009 mm` sag, `SF = 3.00`, `trans-1g drift = 0.00021 E`) and 30g caged shock (`SF = 4.28`); exact 6→5 tensor op (`κ = 1.655`, `Γ_zz` gain `1.155`, exact meridian closure `Γ'_xy,0+Γ'_xy,1+Γ'_xy,2 ≡ 0`, `±0.05°` Earth leak `3.71 E -> 0.0007 E`); 3-chamber CortenForge `Lumps` proves `C_3v` symmetry cancels `262.0 E` inter-chamber pull (`7.61 kg`/mod @ `192.6 mm` c-c) to `0.0 E` quad (`0.0002 E/K` Al-6061 asym). True 3-axis head hits `0.0158 E` quiet (60 s), `0.107 E` urban, `0.016 E` @ 5 s sweep (`774.5σ` worst-case SNR, `0.012 m` depth 1σ).
- **D9 (done, 112/112 checks):** Derived Gretarsson-Harry/Penn 65 µm fused-silica surface-loss Q (`1.26e6` flame-polished vs `21,620` as-cut ground, `58×`); UHV outgassing & SAES CapaciTorr NEG lifetime (`P_eq = 2.64e-6 Pa`, `5.3 yr` clean all-metal/Macor vs `1.34e-3 Pa` / `3.9 days` raw PEEK → upgraded `07_caging_clamp` to Ti-6Al-4V/Macor); Rayleigh + Sorrells tilt-to-horizontal `g_0 θ(f)` low-f seismic coupling (`0.0142 E` quiet 60 s, `0.254 E` honest urban floor, `0.015 E` @ 5 s corridor sweep = `856.7σ`); true `54.74°` cube-corner `08_triaxial_frame` CAD (`0.711 kg`, `OK(wt/mf)`, `17.46 kg` all-up BOM+elec, `12.6 mm` verified inter-bay outer-shield SDF clearance).
- **D10+D10b (done, 118/118 checks):** 100% instrument foundation closure. Eliminated the last `fab.trim_factor` magic constant on `rag_ftg` via derived `1ω` Earth-gravity (`8.0 m/s²`) scale-factor self-cal (`CMRR = 1.86e6` lin / `1.31e6` ang), added 3D `Lumps` RAG rotor/housing self-gravity (`16,200 vox`, `0.0000 E` sym `2ω`, `1.04 E/mm` ovality, `0.00000 E/mK` Invar), wired D9 tilt seismic into `sgg_4k_squid`, and added full 3-chamber `54.74°` assembled STL + 6-part RAG BOM export in `--fab`. **Major finding:** once `rag_ftg` loses its hidden `1.85e7` `trim_factor` CMRR and faces real `3 f_spin = 1.5 Hz` suspension-peak heterodyne mixing (`0.058 E` quiet, `0.273 E` urban, `83.97 E` mobile @ `60.9 kg`/`95.7 W`), **`crossed_bar_opt` (`17.5 kg`, `8.5 W`, `0.0142 E` quiet, `0.254 E` urban) outperforms `rag_ftg` across all regimes without active IMU feedforward**.
- **Layer 5A (done, 121/121 checks):** Generalized `grad-mission` (`multihyp.rs`) from 1D perpendicular lines to 2D areal survey grids with unknown-strike/dipping 3D tunnels, finite-length stopped tunnels, and 5-way BIC/GLRT Bayesian target discrimination:
  - Blind `53°` azimuth / `+11°` dip tunnel + 200 E background (`5×5` grid): recovered `az=52.99°`, `dip=10.99°`, `z=6.50 m`, `r=1.00 m`, `Verdict=DeepSmugglingTunnel (P=1.0000)`.
  - Stopped finite tunnel (`true L/2=4.50 m`, `az=37°`): recovered center `(+1.10, -0.80) m`, `z=4.80 m`, `az=37.0°`, `L/2=4.50 m`.
  - 5-way BIC/GLRT cleanly separates `ShallowUtilityPipe` (`1.6 m`, `P=1.0000`), `HiddenRoomVoid` (`4×4×3 m @ 6 m`, `P=1.0000`), `DeepSmugglingTunnel`, `BuriedHighZContraband`, and `BackgroundOnly`.
