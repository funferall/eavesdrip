# Regular policy: one Roofer run, Roofer by default

`--policy regular` is now the default in hybrid_finish.py and roofer_hybrid.py. It trades a little roof accuracy for smoother, more regular buildings and a shorter run. The earlier policies remain available as `--policy roofer-first` and `--policy strict`.

## Why there used to be two Roofer runs

roofer_pair.py ran two identical native Roofer reconstructions. Only the first ever supplied a roof. The second existed to check that Roofer gave the same answer twice: an exact solid signature, or a symmetric-difference volume within a few tenths of a cubic metre. A parent whose two runs differed more kept V7. On the Cambridge test tile this check rejected 12 of 841 parents, and the second run cost about half of the 207 s Roofer stage.

The regular policy runs Roofer once. Every other check on the Roofer shell stays: coverage, footprint match, closed topology, grade clearance and the 5% volume test. For the old check, run `roofer_pair.py ... --runs 2` and pass `--repeat native/second` to hybrid_finish.py. The strict and roofer-first policies still require it.

## What the regular policy changes

* **Outlines are straightened before Roofer** (straighten.py, in `roofer_trial.py prepare`). Edges within 25° of the building's two main directions snap to them, collinear edges merge, and steps under 1 m and short chamfers under 2 m between square corners are removed. An outline is kept unchanged if the result is invalid, moves any vertex more than 0.75 m or changes area by more than 3%. Use `--no-straighten` to turn it off.
* **Roofer wins unless it is clearly worse.** Roofer's planar roof is accepted when its mean absolute error against class 6 returns is at most 0.30 m worse than V7, its 90th percentile error at most 0.90 m worse, and its own mean error at most 2.0 m. The small-patch veto (four 1 m cells) is replaced by a large-patch veto: 60 m² or 20% of the roof, whichever is larger.
* **Flat tiers for V7 leftovers** (tiers.py). A single-piece parent that still keeps V7 is tried as a stack of flat prisms at the dominant roof heights. It is used only when at least 60% of returns lie within 0.4 m of a tier and mean error stays within 0.20 m of V7. On Cambridge this rescues only a handful of flat or stepped buildings, since most leftovers are pitched or tree-covered.

## Cambridge tile CAMB_326300_4691800

Same machine, same tiles and the same 4 cores for both runs. Roof error compares the final roof with the original class 6 returns inside each parent.

| | main | regular |
|---|---|---|
| Parents with Roofer roofs | 253 of 841 | 653 of 841 (plus 7 flat tiers) |
| Roof mean abs error, median parent | 0.66 m | 0.64 m |
| Roof 90th percentile error, median parent | 2.10 m | 2.31 m |
| Parents with mean error over 1 m | 24.3% | 24.3% |
| Roof triangles | 506,398 | 326,484 |
| Bent roof edges, m per 100 m² of roof | 47.1 | 25.2 |
| Outline edge length on the main axes | 62% | 73% |
| Full pipeline time | 434 s | 306 s |
| Roofer stage | 207 s | 78 s |

Of the 415 parents whose source changed, mean roof error changed by -0.01 m at the median and +0.20 m at worst. Their 90th percentile error rose by 0.21 m at the median and 0.98 m at worst. Roofer is not fully deterministic, so a repeat of the same run can differ by a parent or two.
