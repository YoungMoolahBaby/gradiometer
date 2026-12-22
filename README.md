# gradiometer

Designing a gravity gradiometer: an instrument that finds tunnels and hidden rooms by feeling how
gravity changes from one place to the next. Modelled with
[CortenForge](https://github.com/via-balaena/CortenForge) 0.10.0.

It picks up the study [docs/studies/gradiometer](https://github.com/via-balaena/CortenForge/tree/main/docs/studies/gradiometer)
from July 2026, which worked out whether this is possible and what to build in which order.

```
cargo run     # the checks, then the numbers below
cargo test
```

## So far

**Step 1, the gravity model, works.** Give it any CortenForge shape and it returns the pull at a
point, how that pull changes from place to place, and how both change when the shape does. All 13
checks against known answers pass; the gradient of a steel ball or a tilted steel box is within
0.06% of exact with 0.5 mm cubes.

What it says, in Eötvös (E), the unit of gravity gradient:

| | 3 m | 5 m | 10 m |
|---|---:|---:|---:|
| tunnel, 2 m across | 52 | 11 | 1.4 |
| chamber, 4 m across | 414 | 89 | 11 |
| a person | 0.35 | 0.07 | 0.01 |

The plan, and what has changed from the study: [docs/PLAN.md](docs/PLAN.md).

Licensed under MIT or Apache-2.0, at your option.
