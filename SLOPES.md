# Fitted sloped roofs as a spot fix

`fix_slopes.py` rebuilds a badly modelled pitched roof. Before this, `fix_tiers.py` refused those roofs and
triage only recorded them. The wing search and roof fitting are adapted from
[Open Cambridge](https://github.com/burhanazeem/open-cambridge) (MIT, see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

1. Turn the plan to its main wall direction and cover it with up to 12 rectangular wings.
2. Fit each wing with a flat, shed, gable, hip, mansard or gambrel roof, whichever explains its 0.5 m LiDAR
   cells best with a small penalty for complexity. Cut a wing in two where that is at least 15% better.
3. Join the wings into one closed solid. Where they meet, the higher roof wins, which draws the valleys.

Triage sends sloped roofs here from 0.5 m mean error. The rule for keeping a fix is the one flat tiers
already use: error down by at least 20% and 0.25 m, 90th percentile not worse, under 25% vegetation.

## Test on buildings it was not tuned on

The [City3D dataset](https://github.com/yidahuang/City3D_dataset) holds real airborne point clouds of single
buildings. A random sample from the Netherlands, Canada and Germany gave 2,552 modelled buildings of 30 m² or
more, 1,917 of them pitched. Each cloud was thinned to at most 15 points per m² and placed on made-up flat
ground. The current pipeline (wall filter, V7, Roofer 1.0.0, `--policy regular --flat`) then ran on them.
At least a quarter of the points were hidden from both methods and used only for the scores below.

| Pitched roofs, error on hidden points | Buildings | Current, median / mean | Fitted, median / mean | Fitted is better |
|---|---:|---:|---:|---:|
| Roofer's roof was kept | 1,816 | 0.21 / 0.23 m | 0.24 / 0.27 m | 33% |
| Roofer's roof was rejected | 101 | 0.52 / 0.94 m | 0.45 / 0.61 m | 72% |
| **Accepted by the rule** (any size) | **41** | **1.04 / 1.43 m** | **0.60 / 0.79 m** | **40 of 41** |

So this is a fallback and not a replacement for Roofer. The rule flagged 138 roofs and kept 41 fixes. The one
that got worse went from 0.85 to 0.88 m. Thirteen of the 41 are still 1 m or more off.

![Accepted fixes from the largest to the smallest gain](docs/img/sloped-fixes.jpg)

## Limits

* **Not yet run on Cambridge.** The test buildings stand alone on flat ground. Cambridge has attached houses,
  hills and more trees.
* **Trees.** Of 366 tree crowns cut to house-sized boxes, 55% fitted a sloped roof within 1 m. Missed
  roofprints with a sloped top are therefore still left to a person. Some of the largest gains in the test
  look like trees or messy clouds, and the vegetation check was not exercised (there is no imagery for them).
* **Long merged terraces** fit poorly. Row-house splits still come first.
* Dormers, chimneys and rooftop plant are not modelled.
* The 0.5 m threshold was chosen on these buildings: at 1 m the rule keeps about half as many fixes.
