# Plan

The goal: a room-temperature gravity gradiometer for voids and tunnels a few metres away, held
still while it measures. The study (CortenForge, `docs/studies/gradiometer`) has the reasoning.

## Steps

| Step | What | Status |
|---|---|---|
| 1 | Gravity model: shape in, gradient out, and its change with the shape | done 2026-12-22 |
| Gate 1 | Does designing the two masses as a pair match them better than hand-trimming, with real tolerances? Needs about 1 part in a million; by hand it is 1 in 1,000 to 10,000 | next; can stop the project |
| Gate 2 | Noise: heat (how long the masses ring) plus the readout | hard |
| Gate 3 | The instrument's own gravity, and its drift with temperature | |
| Gate 4 | All of it in one optimisation | |

## What step 1 changed

All numbers are from `cargo run`, 2026-12-22, for the study's middle device (100 mg masses, 0.5 m
apart, Q 10,000).

1. **The springs must be far softer than the study's 1000 Hz.** At 1000 Hz a 10 E signal moves the
   masses 1.3e-16 m, less than a tenth of the width of a proton. At 10 Hz it is 1.3e-12 m, 10,000
   times more, and heat hides less too (0.29 E after 100 s, not 2.85). The price: the mass sags
   2.5 mm under its own weight at 10 Hz, and 28 mm at 3 Hz. This holds Q at 10,000 throughout,
   which soft springs have yet to earn.
   Still to look up: the smallest movement a real room-temperature readout can see.
2. **Heat hides 1.4 times more than the study says**: 2.85 E after 100 s, not 2.0. The two masses
   jiggle independently, so their difference is noisier than either one.
3. **The instrument's own gravity may be easier than feared.** The study's ~1000 E is a lump on one
   side (a 200 g steel block 3 cm away gives 846 E). A closed can around the mass mostly cancels
   itself: 39 E in the middle of a 60 x 40 mm can, 0.1 E in a 60 x 60 mm one. That is one point
   in an empty can; a real mass has a size, and springs and electronics around it.

So the spring stiffness should be settled before Gate 1, because it sets the shape of the parts
that have to match.
