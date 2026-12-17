# Roofer selection and canopy gaps

The default hybrid workflow now prefers a validated Roofer shell. Since the regular policy (see [REGULAR.md](REGULAR.md)) it runs Roofer once and accepts Roofer much more often; the rules below describe `--policy roofer-first`. Eavesdrip supplies the LiDAR outline, local grade, component links and fallback geometry. The upstream tile owner, halo and GPU scheduler are unchanged. The standalone V7 workflow still runs without Roofer.

## Running an owner batch

Start with [Windows setup](OPEN_DELIVERY.md) and the [terrain workflow](TERRAIN.md) through preparing the outlines. Update the Python environment from requirements.txt, including Manifold3D for comparing solids and cutting linked parts. Use fresh output paths for each batch. The following PowerShell example assumes the prepared inputs and the Northampton bounds from that workflow. Set the source array to **every** real LAS or LAZ required for the owner batch, including neighbors.

~~~powershell
& $py -m pip install -r requirements.txt
if ($LASTEXITCODE) { throw "Dependency installation failed" }
$clouds = @($laz)
& $py roofer_infill.py inputs cacheFull smooth7 $clouds[0] proxies.las
if ($LASTEXITCODE) { throw "Infill failed" }
if (Test-Path proxies.las) { $clouds += "proxies.las" }
& $py roofer_pair.py inputs $exe native @clouds --jobs 4
if ($LASTEXITCODE) { throw "Native runs failed" }
& $py hybrid_finish.py cacheFull inputs smooth7 native\first result @box --workers 4
if ($LASTEXITCODE) { throw "Hybrid failed" }
& $py export_open.py result\buildings distribution
if ($LASTEXITCODE) { throw "Export failed" }
~~~

Use the same acquisition, grid, metre units and CRS throughout. The first source supplies the proxy LAS header. Never stage proxies into the survey cache, use them to build the DEM or include them as observations for scoring. The proxy file has synthetic class 6 points. Keep its companion CSV with the batch for per-parent counts. No eligible gaps means no proxy file.

To compare policies on identical candidates, rerun hybrid_finish.py with a new output directory and `--policy strict` or `--policy roofer-first`. Both need the repeat run: produce it with `roofer_pair.py ... --runs 2` and pass `--repeat native\second`. This restores the earlier fit, exact repeat and multipart retention rules. To compare infill separately, run roofer_infill.py with `--legacy` into a different LAS and rerun the native pair. Recompute scores after changing candidates or upgrading from older builds.

## What changes

* Sample inside the LiDAR outline, inset by 0.65 m and away from class 2 ground evidence. Respect polygon holes. For gaps over 0.70 m from a building return, fit nearby class 6 planes using trimmed local neighborhoods. Require agreement at the query point from several distinct anchors around the gap. Reject implausible departures from V7. Within 3.25 m, fall back to the V7 height when the plane evidence is weak.
* From 3.25 m to just under 5 m, require stronger support from at least seven anchors and nearby class 5 vegetation above the predicted surface. Vegetation supplies evidence of occlusion only. More distant or unsupported gaps get no proxies. A closed shell can still span those areas. Its height there is uncertain. The algorithm cannot discover a wholly obscured wing beyond the detected outline.
* Compare roof elevations against the original class 6 returns. Preserve the strict fit path. Allow an additional 2.5 cm of mean absolute error and 6.5 cm of 90th percentile absolute error in near ties. Allow 6 and 15 cm when roof triangles fall by at least 35% or crease length falls by more than 40% plus 2 m. Both relaxed paths limit the increase in absolute bias to 5 cm and candidate MAE to 45 cm.
* Veto any of those choices if four edge-connected 1 m cells each have at least three shared observations, absolute median signed residual over 50 cm and deterioration over 25 cm. This protects measured roof features that a whole-building average can hide. Small details can still be lost.
* Keep the coverage, footprint, topology, grade clearance and 5% volume checks before terrain adjustment. Compare two native reconstructions. For changed signatures, check the volume of the symmetric difference on the same grade. The maximum is the smallest of 0.25 m³, 0.002 m times plan area and 0.1% of first volume. This permits tiny geometric differences and changes of triangulation. Save both native runs.
* For linked structures, cut the selected envelope at the original vertical joint and raised-feature seats. Check closed parts, contact, volume and reassembly. Ambiguous cuts or unsafe transfers retain all original pieces. Multipart IDs and host links survive accepted cuts. As before, a single Roofer core has its own piece ID. Join alternative versions by PARENT_ID or GROUP_KEY.

Read buildings/quality.csv for final source, decision, fit_rule, loss_cells, repeat_check and repeat_delta_m3. A blank repeat delta means the difference was not computed. The primary candidate supplies the final roof. The repeat is a consistency check. All outputs remain for review.

## Northampton pilot

2024 Western Massachusetts QL1 tile 18TXM694687, Linux CPU, Roofer 1.0.0. Both selection runs used the same two native runs with the new infill. These data were used to tune thresholds. The fit columns measure agreement with the same survey.

| Measure | Strict | Roofer first |
|---|---:|---:|
| Roofer parents out of 1,302 | 558 | 1,037 |
| Median per-parent roof MAE | 16.77 cm | 16.00 cm |
| Parent shell triangles | 886,852 | 674,034 |
| Median triangles per parent | 261 | 176 |
| Total modeled volume | 3,204,844 m³ | 3,203,064 m³ |
| Finish stage with four CPU workers, one run | 35.5 s | 35.9 s |

213 linked parents transferred successfully. 265 parents retained V7, including 111 local loss vetoes. Of 1,037 accepted shells, 928 matched the repeat signature and 109 passed the bounded difference check. The 95th percentile absolute change in final parent volume between policies was 1.42%. A stable total does not establish true volumetric accuracy.

All 1,302 parents and 1,686 parts passed the solid and reassembly audits. With the same native pair the serial and four-worker finish outputs matched byte for byte across 37 files. The upstream strip test matched 106 meshes including six crossing a cut. Native Roofer can still vary. Neither this test nor the CPU worker count verifies Windows or four-GPU throughput.

### Simulated occlusion

The unmasked run added 1,668 proxies across 67 parents, including 103 supported by vegetation. For a separate test, remove class 6 returns inside disks of radius 1.35–3 m before fitting V7 and Roofer, retaining the original outlines. Compare native predictions with the hidden returns. Use only parents with valid scores and at least 25 shared returns per run. The earlier proxy run and this trial used different CPU job counts. Native variability and differences in which points could be scored can affect the comparison.

| Median per-parent MAE on hidden points | V7 proxies | Plane and canopy proxies |
|---|---:|---:|
| 1,155 paired buildings | 12.96 cm | 10.74 cm |
| 236 near higher vegetation | 12.87 cm | 10.10 cm |

795 of 1,155 improved, including 155 of 236 in the vegetation subset. The subset requires at least 25 hidden roof returns whose nearest class 5 point within 1.25 m horizontally was over 0.25 m higher. This evaluates simulated gaps near trees. It cannot verify heights under actual opaque crowns or the extended 3.25–5 m rule. Cambridge and other acquisition areas still need independent tests.
