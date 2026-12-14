# Eavesdrip | Smoother roof planes

Use `--smooth` for a LiDAR-only trial on a new output directory. It runs the V6 joint fit, then adjusts the elevations of eligible roof vertices. V6 remains available with `--arrange`. The earlier methods and survey evidence remain in METHOD and EVIDENCE. Join smooth_qa.csv by PIECE_ID to identify the final edits. This is an experimental envelope model targeting LoD2.2. No part of the smoothing step uses parcels, image outlines or assumed wall offsets.

## Run on Windows

Follow START.md for the environment and sample. Use fresh outputs throughout. These commands assume a staged Northampton tile in cacheFull and the Python environment from that guide.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest discover -v
& $py test_real_seams.py fixture\Northampton-strip.laz
& $py build.py run --cache cacheFull --out pilot7 --grid 2 --workers 4 --halo 250 --smooth
```

Review the architecture folders for each populated owner. For a combined pilot, use the same retained owner folders, contact results and original cache to produce both versions. This repeats the partition and fitting stages. The comparison expects matching owner and feature order. Skip consolidation for statewide batches.

```powershell
& $py volumes.py pilot7 --cache cacheFull --out joint6 --arrange
& $py volumes.py pilot7 --cache cacheFull --out smooth7 --smooth
& $py roof_lines.py joint6
& $py roof_lines.py smooth7
& $py check_smoothing.py joint6 smooth7
& $py review.py joint6 smooth7 cacheFull compare7.html --smooth
```

For four A10Gs, follow PILOT6.md for CUDA setup. Benchmark a representative owner on the actual instance before scaling up. The new sparse solves run on CPU in the existing worker jobs. The GPU code still handles upstream work. Test fresh directories because the batch manifest includes code hashes.

```powershell
& $py benchmark.py cacheFull USGS_LPC_MA_Western_B24_18TXM694687 bench7 --workers 4 --grid 2 --gpus 0 1 2 3 --repeat 3 --smooth
& $py batch.py D:\Lidar\OneProject --scratch D:\Work\Scratch --out D:\Work\V7 --batch-size 4 --cache-tiles 32 --stage-workers 2 --gpus 0 1 2 3 --halo 250 --smooth
```

## What changed

A triangle mesh represents a piecewise-linear height function. On adjacent triangles its slope can change only perpendicular to their shared edge. The solver constructs a sparse operator for those changes and penalizes them in proportion to edge length. Iteratively reweighted least squares favors small or zero slope changes within planes and reduces the penalty on large folds. It also protects joins that were almost flat before the solve. Robust residuals compare barycentrically interpolated heights with class 6 returns. A second term anchors the mesh where returns are missing. The pilot uses the original triangulation, so a diagonal crease cannot migrate freely to a better alignment.

The formulation draws on [Pourya, Goujon and Unser on Hessian total variation](https://arxiv.org/abs/2208.07787), [He and Schaefer on sparse mesh denoising](https://people.engr.tamu.edu/schaefer/research/L0Smoothing.pdf) and [TU Delft's roof complexity controls](https://research.tudelft.nl/files/219878281/1-s2.0-S0360132324008205-main.pdf). The weights, continuation schedule and constraints here are pilot choices.

* Fixed plan coordinates and connectivity keep the outlines and triangle count intact. Base vertices and coincident vertices shared between linked solids stay fixed. Each piece is solved separately. A triangle contributes one third of its horizontal area to the volume derivative for each of its three vertices. Constraining the weighted sum of displacements to zero preserves each piece's volume up to coordinate rounding.
* Vertical motion is capped at 0.40 m on core and section roofs and 0.20 m on raised roofs, with tighter bounds near their bases. Analytic forms and very sparse or very large meshes are skipped. Weakly supported or invalid changes fall back to V6. Triangulation, height limits and fixed interfaces leave visible facets at some transitions. Missing returns alone do not prove that a gap is roof.
* Deterministic 0.5 m cells split the later fitting, acceptance and audit samples in proportions of 4 to 1 to 1. Compared to V6, allowed increases on both fit and acceptance cells are 1.5 cm in mean absolute residual and 3.5 cm in the 90th percentile. Candidate changes must reduce the length of 2°–25° folds by more than 2%. Nearly flat edge share may fall by at most one percentage point and steep edge share may increase by at most 2.5 points. Earlier stages saw the full survey. These are internal diagnostics and the Northampton tile informed development.
* In a local ArcGIS Pro scene use parents.shp for the whole solids or pieces.shp for their linked components. Use absolute elevations. Avoid adding their volumes together. This pilot uses EPSG 6347 with heights in metres, NAVD88. Check vertical settings explicitly. Use GROUP_KEY for assembly, PIECE_ID for per-piece attributes and HOST_ID for supporting solids. Geometry checks do not establish real wall position, building identity, missing overhangs or survey truth.

## Northampton comparison

USGS MA_Western_B24, tile 18TXM694687, acquired 2024. These figures compare V6 to V7 on four retained owner windows. See smooth_summary.json for unrounded values. The tile has 1,302 parents, 136 sections and 248 raised pieces. Of the 1,686 pieces, 1,150 changed across 988 parents. All 1,302 parents and all 1,686 pieces passed closed-edge, orientation, volume and read-back tests, including reassembly of 22,112 paired triangles. Maximum parent volume difference between V6 and V7 was below 0.00001 m³. The max_delta_m3 field in report.json compares the entire pipeline with the earlier pre-regularization mesh.

| Measure | V6 | V7 |
| --- | ---: | ---: |
| Visible internal edge length with 2°–25° bends | 301.88 km | 178.43 km |
| Visible internal edge length within 0.5° of flat | 44.4% | 61.2% |
| Visible internal edge length at 25° or more | 191.15 km | 159.16 km |
| Mean absolute height difference at 668,830 audit returns on changed pieces | 26.97 cm | 25.94 cm |

The edge totals include unchanged pieces. They exclude hidden backing under projections and omit cross-piece boundaries. Each piece's own diagnostic in smooth_qa.csv includes its full top. A bend can be real architecture. For V6 ridge or valley line segments of at least 0.35 m and 25°, 96.6% of ridge length and 90.9% of valley length were detected again at the same XY endpoints with the same label. V7 redetection uses the ordinary line extractor's 7° threshold. This checks repeatability, not the absolute accuracy of a ridge. Inspect losses and the 264 changed pieces whose audit error increased. Keep REVIEW flags in place.

The real strip test returned identical 106 parent meshes and 142 architectural pieces in one-file and three-file runs. Six parents crossed artificial cuts. Four CPU workers and simulated four-device routing, including six input blocks and resume, produced identical strip geometry. No physical GPU was available for benchmarking. The serial combined run from retained contacts through read-back took about 163 seconds here, excluding tile staging, initial detection, line extraction and the separate comparison.
