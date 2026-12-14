# Massachusetts LiDAR buildings | Pilot 5

Start here for the optional roof regularization pass. PILOT5.md explains the included pilot results. README.md, VOLUMES.md and VALIDATION.md document earlier stages. Keep each version in a separate output folder.

## Windows quick start

PowerShell in the extracted code folder. Use a separate 64-bit Python 3.12 environment. To reproduce the reference versions use tested-versions.txt in place of requirements.txt. NumPy, SciPy and Shapely handle most processing. The optional GPU path also needs CuPy compatible with your CUDA installation. See the NVIDIA section in README.md.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m unittest discover -v
& $py make_fixture.py
& $py test_real_seams.py fixture\Northampton-strip.laz
& $py build.py stage fixture --cache demoCache
& $py build.py run --cache demoCache --out demo --workers 1 --regularize --planes
& $py changes.py demo\Northampton-strip\architecture
```

Run make_fixture.py once. It downloads the USGS tile to the sample folder or verifies an existing copy. If you already have the strip in the fixture folder, skip that command. The fixture contains a real 4.2 million point strip. Keep it outside the full project inventory. For one complete example the following commands download the original source and process four windows. Adding neighbors to the cache allows edge owners to see context. The single-tile demo defers candidates lacking context at the external boundary.

```powershell
& $py download_sample.py sample
& $py build.py stage sample --cache cacheFull
& $py build.py run --cache cacheFull --grid 2 --halo 250 --workers 4 --planes --regularize --out full
& $py volumes.py full --cache cacheFull --out baseline
& $py volumes.py full --cache cacheFull --out revised --regularize
& $py changes.py revised
& $py review.py baseline revised cacheFull comparison.html
& $py reassemble.py revised\pieces.shp
```

The two volumes.py calls optionally consolidate a small run for comparison. They repeat partitioning. To save time in production use the existing architecture folder for each populated owner. If v4 has already run and the compatible cache, original owner summaries, meshes, candidates and contacts folders are still present, start at volumes.py. Supply the root of the original owner folders. The old pieces alone lack the measurements for the refit.

## Four A10Gs

With CuPy installed, compare CPU and GPU on the same staged owner. The command below runs each configuration three times. Each run is retained separately, so allow several GB. The first CPU run serves as the reference. Read benchmark.json for wall seconds, missing or additional groups, differing shell hashes, changed piece counts and maximum volume difference.

```powershell
& $py benchmark.py cacheFull USGS_LPC_MA_Western_B24_18TXM694687 timings --workers 4 --grid 2 --gpus 0 1 2 3 --repeat 3
```

For a nonoverlapping project with at least four owners, batch.py schedules one tile per worker with neighbors, staging ahead of reconstruction. See the batch section of README.md for --cache-tiles and memory. Keep one CRS and acquisition per inventory. Choose fresh output and fast local scratch directories. Add --tiles and four actual stems to limit a pilot while keeping all neighbors available. Choose the worker settings based on measured throughput. GPUs accelerate plane hypothesis scoring in the original roof fit. CPU handles outline recovery, spatial queries, regularization, topology and export. The --planes layer describes the upstream mesh and is optional. Omit it when only finished solids are required.

```powershell
& $py batch.py D:\Lidar\OneProject --scratch D:\Work\Scratch --out D:\Work\V5 --batch-size 4 --stage-workers 2 --gpus 0 1 2 3 --halo 250 --regularize
```

For CPU replace --gpus 0 1 2 3 with --workers 4. Baseline-only mode uses --volumes in place of --regularize. The latter implies --volumes. Both generate and validate architecture/parents.shp and architecture/pieces.shp. Individual owner solids.shp, contacts and optional planes remain upstream products. Do not add their volumes to the architecture layers. Run changes.py on a populated architecture folder once to index edits. The standalone viewer requires the staged point cache, a matching baseline folder and one or more accepted changes.

## Decision rules

- Existing outline, mask and tree-gap rules remain in place. No orthophotos, roofprints, parcels or invented overhangs enter the fit. Courtyards and occlusion risks retain the existing screens.
- New fits use class 6 returns assigned by fixed half-metre map cells. Four of six cell labels feed fitting, one feeds the selection screen and one is used only for reporting the new fit. Earlier stages see the full cloud. This is an internal check with correlated samples. The split does not simulate continuous tree occlusion or supply independent reference geometry.
- For complex single-piece envelopes, re-estimate planes from existing proposals using robust regression. Move supported vertices vertically at most 18 cm before rounding. Retriangulate coplanar interiors while retaining the grade surface. Require an increase of at least three percentage points in near-coplanar area or at least ten percent fewer roof triangles, without loss of near-coplanar area. A triangle counts if at least one adjacent triangle across a full edge has a normal within 0.5 degrees. The metric is plan-area weighted and sensitive to triangulation. Screen mean error on both fitting and selection points, the 90th percentile and the share within 40 cm. Skip multi-piece main roofs to protect shared interfaces.
- For raised pieces, try oriented rectangles with a single plane or a shared ridge with opposing slopes. Require sampled support, containment inside the original interface and clearance from the host. Search the host orientation and the measured elevated-point rectangle. Reject sparse or inconsistent trials. Compare across the entire old plan, including the newly exposed host area. The selection mean must improve by more than 1 cm and fall below or equal to 28 cm. The fitted sidewalls are vertical modeling assumptions. LEVEL means slope below 0.075. Feature identity, including whether a window exists, stays unknown.
- Replace the old host interface with a triangulated ring and a coincident new base, preserving the exterior seam. Rerun topology, volume and reassembly tests. The budget is one percent of parent volume, summed over absolute edit differences. Individual raised pieces can change considerably more. Piece keys in revised models preserve the source lineage even when the plan changes. Each mesh stores its top triangles first. Do not infer floor indices by doubling ROOF_N. Use reassemble.py on original shapefiles to remove paired faces exactly.
- See features_qa.csv and roof_qa.csv for decisions and metre errors. Rejected rows can have trial measurements. Only accepted rows describe edits. Audit status does not alter geometry. Inspect projections with small samples, foliage, atypical roof equipment and complex steps before operational use. File-wide Z ranges are explicitly written for the pinned pyshp 2.3.1 MultiPatch writer.

## CPU tests in this pilot

One Northampton tile from 2024 published in 2025, four processes, --grid 2 --halo 250 --planes, same staged point cache. Timings include process startup, contacts, geometry, exports and partition verification. They exclude downloading, LAS decoding and staging. Each full-tile configuration ran once in a shared Linux environment. These figures are indicative. No A10G or ArcPy measurement is included.

| Configuration | Wall seconds |
| --- | ---: |
| v4 with volumes | 74.38 |
| v5 with volumes | 61.68 |
| v5 with regularization | 62.05 |

The v5 speed path uses buffered MultiPatch records, sorted numeric rows for topology checks, fewer redundant nearest-neighbor queries, spatial prefilters and early exits during contact screening. With the optional edits disabled, all 1,302 baseline mesh records and all 1,302 linked JSON groups matched v4 byte for byte. The file headers differ. An earlier three-pair comparison on the smaller strip with a single process measured 13.67 versus 12.00 median seconds before the final spatial prefilters. The final edited run also matched the consolidated reprocessing of all original owner outputs. All 23 unit tests passed. The split-strip test gave identical 106 envelopes and 142 pieces, including six envelopes spanning a cut. These checks do not establish statewide coverage or an accuracy class.
