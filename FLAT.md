# --flat: planar buildings without losing accuracy

`hybrid_finish.py ... --policy regular --flat` (also `run_city.py --flat` and `city/refinish.py --flat`)
replaces the smoothed V7 mesh, which looks blobby in a viewer, wherever a planar shape fits nearly as
well. Without `--flat` nothing changes.

A parent that the regular policy would leave on V7 is tried, in order, as:

1. **Roofer's own shell under a relaxed gate** (`roofer_hybrid.FLAT_ROOFER`): taken when its mean
   error against class 6 returns is at most 0.60 m worse than V7 and at most 1.50 m overall. Only
   `fit` and `local_loss` rejections are relaxed; broken shells (open surface, bad projection,
   volume, grade clearance) stay rejected.
2. **Roofer's shell as one piece** for multipart V7 parents whose shell fitted but could not be split
   into the V7 parts (`retain_parts`).
3. **Flat tiers** (`tiers.py`): the strict gate of the regular policy first, then a relaxed gate
   (`tiers.RELAXED`): at most 3 levels, mean error at most 0.50 m worse than V7 and at most 1.50 m,
   volume within 5% of V7.
4. **One volume-matched prism** (`tiers.prism`): its volume equals the V7 volume, so mean height is
   kept. Used only if its roof error is at most 0.50 m worse than V7 (`hybrid_gis.PRISM_COST`);
   otherwise the parent keeps V7. A box over a pitched roof that Roofer could not model costs about
   1.5 m of roof error, which this guard refuses.

Every rebuilt parent is reassembled and checked (ground projection, grade plane) before it is used;
one that fails falls through to the next step.

## Trial: Cambridge tile 19TCG324693 (2,085 parents)

Same LiDAR, same V7 stage. "Yesterday" is the city run of 2026-12-16 (roofer-first policy, two Roofer
runs). The other three reuse one Roofer run and differ only in the finish stage. Roof error is
each parent's mean absolute error against its own class 6 returns (not independent of the input).

| | Yesterday | Regular (new default) | `--flat`, no prism guard | **`--flat`** |
|---|---|---|---|---|
| Roofer roofs | 1,199 | 1,843 | 1,983 | 1,983 |
| Flat tiers / prisms | 0 / 0 | 9 / 0 | 36 / 66 | 36 / 7 |
| Still V7 (blobby) | 42.5% | 11.2% | 0% | **2.8%** |
| Median roof error | 0.333 m | 0.327 m | 0.330 m | **0.327 m** |
| Mean roof error | 0.372 m | 0.361 m | 0.408 m | **0.364 m** |
| Median 90th-pct error | 0.612 m | 0.548 m | 0.538 m | **0.537 m** |
| Roofs off by > 1 m | 1.6% | 1.7% | 4.2% | **1.8%** |
| Volume vs V7, median / 95th pct | 0.1% / 2.3% | 0.5% / 2.7% | 0.6% / 2.9% | **0.6% / 2.9%** |
| Total volume vs V7 | −0.24% | −0.29% | −0.30% | **−0.30%** |
| Triangles (parents) | 1.37 M | 0.79 M | 0.46 M | **0.63 M** |

All 59 parents still on V7 failed the prism guard. Roofer had returned a broken shell for 38 of
them (24 open surface, 14 bad projection); 18 more had a shell off by over 5% in volume or too close
to the ground, and 3 failed the fit gate. Rerunning Roofer on just those with other settings
(`--complexity-factor`, `--plane-detect-epsilon`) is the next lever.

Compare the runs in 3-D: `python city/compare_city.py LABEL=OWNER_DIR ... --out compare.html`.
Tables: `python city/flat_compare.py LABEL=quality.csv ...`.

## Spot fixes on the --flat tile (gpt-6-sol as the fixer)

`city/spotfix_city.py --root runs/flat_trial --owners runs/flat_trial/mosaic --only 324693
--fixer gpt-6-sol --no-audit --budget 0.90 --batch 8 --max-batches 2 --sessions 1`, then
`city/merge_city.py --root runs/flat_trial --owners runs/flat_trial/flat --only 324693`.
The budget is a hard cap: sessions in flight are killed when it is reached.

* Triage flagged 557 candidates: 79 for rule splits, 90 for an agent, 388 needing nothing.
* Rule splits (free): 77 of 79 merged parents split along MassGIS roofprints and tax parcels.
* Sol: 2 batches of 8 of the 92 agent candidates, 5.8 min, **$0.76**. It accepted 14 splits (each
  checked against the 2025 aerial, e.g. "separate Appleton and Huron houses with distinct roof
  planes") and rejected 2 missed roofprints over yards with no roof in the photo or LiDAR.
* Result: 91 parents replaced by 222 pieces; 2,216 buildings in all, 3.0% still V7.

Covering the rest of the agent queue on this tile with Sol would cost about $4 (92 candidates at
roughly $0.05 each); luna remains the cheap option at about a twentieth of that.
