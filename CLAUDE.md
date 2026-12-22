# gradiometer

A gravity gradiometer for finding tunnels and hidden rooms, designed with CortenForge.
Read `docs/PLAN.md` first (steps, gates, what changed from the study), then `docs/CORTENFORGE.md`
(what works and what doesn't; add to it while building).

- CortenForge as an end user: the published 0.10.0 crates only. Pure Rust.
- Check physics against known answers (`src/checks.rs`) before building on it. Every number in the
  docs comes from a real run or a cited source; say so when one is an assumption.
- Units: shapes and positions in mm, density in kg/m³, results in SI. Gradients are printed in
  Eötvös (1e-9 per s²).
- Commit right after reviewing a piece of work. Push only when Jon says so.
- Build output goes to D: (`.cargo/config.toml`, gitignored).
