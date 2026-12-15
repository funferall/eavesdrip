# Eavesdrip | Wall returns in class 6 (Cambridge trial)

Notes from a 3×3 tile trial in Cambridge, MA (2026-12-15), run with commit 2624034 and no code changes. It compares the Northampton pilot tile with a denser urban acquisition, and tests one remedy: reclassify near-vertical class 6 returns before staging. The trial changes inputs only. No model code changed.

## Setup

| Item | Value |
|---|---|
| Code | 2624034, Roofer 1.0.0 (bb2a85a) Windows x64 release |
| Environment | `environment.yml` (Python 3.12, numpy 2.3.5, scipy 1.17.0, shapely 2.2.0, pyproj 3.8.0, laspy 2.7.0, GDAL 3.13), Windows 11, CPU only |
| Northampton | USGS MA_Western_B24 (2024), `USGS_LPC_MA_Western_B24_18TXM694687`, EPSG 6347 + 5703 |
| Cambridge | USGS MA_CentralEastern_2021_B21 (flown June 2022), 9 tiles `19TCG{324,325,327}{690,692,693}`, LAS 1.4 pf 6, EPSG 6348 + 5703. Owner = centre tile 19TCG325692, box 325500 4692000 327000 4693500, all 9 tiles staged |
| Validation only | MassGIS 2-D building structures (roofprints), reprojected from EPSG 26986 with NADCON5 grids |

Commands match PILOT7.md and PERFORMANCE.md: `build.py stage`, `build.py run --grid 2 --workers 4 --halo 250 --smooth`, `volumes.py --smooth`, `roof_lines.py`, `roofer_trial.py prepare`, `roofer_infill.py`, `roofer_pair.py --jobs 8 --serial`, `hybrid_finish.py --workers 4`, `export_open.py`, `validate_cityjson.py`.

## Finding: the Cambridge survey classifies walls as building

First Cambridge run (unfiltered):

| Measure | Northampton | Cambridge centre tile |
|---|---:|---:|
| Parents | 1,302 | 1,880 |
| Roofer shells kept | 1,028 (79%) | 695 (37%) |
| local_loss vetoes | 113 | 694 |
| Median roof MAE (pipeline, own class 6) | 16.0 cm | 58.9 cm |
| MassGIS roofprint recall / precision (≥50% overlap) | 90.0% / 97.1% | 94.8% / 96.8% |

The outlines are sound, but the roof error grows with building height: 21 cm under 6 m, 55 cm at 6–10 m, 89 cm at 10–15 m, 141 cm at 15–25 m and 298 cm above 25 m. Northampton stays between 9 and 28 cm.

Evidence that wall returns, not misregistration, cause it:

* Flight lines agree to about 1 cm on flat roofs in both surveys.
* 9.6% of Cambridge class 6 returns have a local surface tilt above 80° (PCA over k = 16 class 6 neighbours); Northampton has 0.1%. The tilt histogram has a clear 85–90° peak, separated from mansard slopes by a trough at 55–75°.
* 17% of Cambridge class 6 returns sit more than 2 m below the top of their 1 m cell (Northampton 4%), and 64% of those lie within 1 m of an outline edge.

Both engines treat these returns as roof evidence. That inflates MAE, and the local-loss veto then rejects most Roofer shells.

## Remedy tested: `wall_filter.py`

`wall_filter.py IN_DIR OUT_DIR [--max-tilt 80] [--k 16] [--wall-class 64]` fits a plane to each class 6 return's k nearest class 6 neighbours. It moves returns tilted more than 80° to class 64 (user-definable in LAS 1.4; here it means "was class 6, wall"). Nothing else in the file changes, so Eavesdrip and Roofer simply no longer see them as building points. The filter moved 6.18 M of 70.9 M class 6 returns (7.6–9.7% per tile) in 5.4 minutes. The full block rerun took 28 minutes.

To compare runs fairly, `rescore.py` scores every run against the same 2 M wall-free class 6 sample (top roof surface, per-parent MAE over parents with ≥ 25 points). On Northampton it reproduces the pipeline figure (16.1 vs 16.04 cm), so the two scales agree.

| | Unfiltered | Walls filtered |
|---|---:|---:|
| Parents | 1,880 | 1,889 |
| Roofer shells kept | 695 (37%) | 1,034 (55%) |
| local_loss / fit vetoes | 694 / 363 | 425 / 267 |
| Pipeline roof MAE (each run vs its own class 6) | 58.9 cm | 35.0 cm |
| **Same-points MAE (`rescore.py`)** | **39.2 cm** | **37.3 cm** |

Most of the drop from 59 to 35 cm comes from the metric no longer counting walls. The roofs themselves improved by about 2 cm. The filter is still worth running on surveys like this one, because Roofer keeps 339 more shells. All solid, reassembly and CityJSON schema audits pass in both runs.

## What remains

Error still rises with height after filtering: 15.5 cm under 6 m, 36 cm at 6–10 m, 51 cm at 10–15 m, 86 cm at 15–25 m and 175 cm above 25 m (same-points MAE). The misses fall into two groups:

* **More than 1 m below the roof:** 55% of these lie within 1 m of an outline edge (Northampton 34%). These are wall and eave returns that the 80° cut kept: points at the base of a wall, and points where the k = 16 neighbourhood straddles the wall and the roof. A next step is an edge rule for class 6 returns that lie near an outline and well below the local roof top.
* **More than 1 m above the roof:** these lie inside the footprint (median 2.5 m from the edge). They are rooftop structures (penthouses, mechanical rooms) that neither engine models.

Before staging other surveys, check the share of class 6 returns tilted more than 80°. Run the filter only where that share is well above Northampton's 0.1%.
