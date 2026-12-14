# Northampton pilot  /  version 2

Use the 3D viewer for visual checks. Open the primary solids in a GIS for full precision. The primary and alternate layers overlap. Never add their counts or volumes.

## What changed

The most promising improvement is estimating a missing hip peak from the remaining four slopes. Wall detection produced much sparser evidence. Keep both research questions separate when evaluating the results.

The experiment uses USGS 3DEP MA Western B24 tile 18TXM694687 (39,389,431 points, 1,500 m square, horizontal EPSG 6347). The source is a **2024 acquisition published in 2025**. It cannot establish performance on a 2025 flight or on projects with different classification. No external building outlines are used.

### Hiding roof returns

For each eligible candidate, remove a circular patch of class 6 points up to 3 m in radius. Re-extract the local outline and refit the roof. Compare the reconstructed surface to withheld heights. The table summarizes the distribution of per-roof mean absolute errors across matched successful tests. Every roof gets one vote regardless of sample count.

| Matched group | Count | Median v1 | Median v2 | 90th percentile v1 | 90th percentile v2 |
|---|---:|---:|---:|---:|---:|
| All successful pairs | 1,266 | 17.45 cm | 16.12 cm | 60.35 cm | 57.90 cm |
| Four-sided hips identified by v1 before masking | 38 | 44.19 cm | 4.09 cm | 63.11 cm | 6.83 cm |

There were 1,279 eligible pairs, with incomplete coverage in 13 cases in each version. The other 23 primary solids were ineligible. The same IDs, disk centers, radii and hidden counts were checked. At a 0.01 mm change threshold, 30 cases improved, one worsened and 1,235 were unchanged. In the hip subset 25 improved and 13 were unchanged. The new model worsened one case outside that subset (d601276016f2f70c7b9d, 14.45 to 16.68 cm). The 38 are a fixed comparison group. The new unmasked run labels 44 roofs as hip4.

The assumed common pitch can fail on additions, broken slopes and shallow roofs. This pilot informed development. It is an internal stress test with known candidate locations. It does not measure error on truly hidden returns, wall position or total building volume. On a separate synthetic canopy test covering an exterior edge, the median signed change in volume remained −4.19% across 1,279 cases. A fully hidden extension has no reliable reconstruction.

### Wall evidence

The audit tested 8,832 outside segments and retained 1,451 lines across 706 primary solids. Only 159 lines had two usable point-source IDs. The rest used a weaker split into alternating bands along the edge. Two source IDs need not be independent measurements.

| Outcome | Candidates | Meaning |
|---|---:|---|
| NO_LINE | 596 | No retained line |
| LINES_ONLY | 192 | Lines present, no edit met the stricter criteria |
| VETO | 348 | At least one eligible edge, edit rejected on geometry |
| SCENARIO | 166 | Full edit passed geometric checks, alternate solid exported |

Of 204 edges used in the 166 alternate solids, only 13 edges on 13 models had two-source support. Median adjusted share of exterior perimeter was 15.66%. No building had its full exterior perimeter adjusted. The median paired volume change was −2.14% (10th to 90th percentile −6.15% to −0.78%). This is sensitivity to moving a few walls. Do not apply it to other buildings as an overhang factor. A hypothetical uniform 30 cm inset gave a much larger median loss of 8.21% on the primary models with a usable inset estimate.

### Geometry, seams and exclusions

The primary run produced 1,302 positive closed meshes (1,718,452 triangles). Readback tests also passed for all 166 alternatives (235,736 triangles). Only 73 primary models passed the automatic quality screens. 1,229 have review flags, including 1,079 mixed roofs. 71 candidates were deferred for missing surrounding tiles. These are candidates, which can merge touching buildings or split parts of one building.

A CPU run on four windows with 250 m halos reproduced the single-window primary meshes, alternate meshes and wall line records exactly by ID. Fifty primary bounds crossed an internal split. This is a within-tile seam test. Splitting the bundled strip into three physical LAZ files also reproduced 106 primary meshes, 21 alternatives and 96 wall records exactly. Six primary bounds crossed a cut. A separate two-batch run on the three files verified all outputs and reported zero owners remaining on restart. All ten unit tests passed. Real seams between acquisitions, survey transformations and statewide processing remain unvalidated.

### How to evaluate on MassGIS data

Start with one owner surrounded by its neighbors, then run four adjacent owners. Repeat with a larger halo. Compare IDs and geometry using compare.py. Inspect deferred rows even when the two outputs match. Repeat on low-density woodland, attached urban buildings, hillsides and industrial roofs before scaling up. Use independent, contemporaneous measurements for wall setbacks, roof heights and above-grade volume, with separate sites held out for final evaluation. Track omissions and mergers alongside errors on successful fits. Include sites with no wall evidence in the sample. Report separately by flight and canopy.

The experiments were run on Linux CPU. GPU throughput, GPU numerical agreement, ArcGIS Pro import and geodatabase tolerance effects have not been measured here.
