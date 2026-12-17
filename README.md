# Eavesdrip

[CPU and CUDA benchmark for the city workflow](CITY.md#compare-cpu-and-cuda)

[Current hybrid defaults, canopy infill and selection results](ROOFER_FIRST.md)

[Windows Roofer, CityJSON and GeoPackage delivery](OPEN_DELIVERY.md)

[Fast hybrid processing and benchmark](PERFORMANCE.md)

[Hybrid roofs, terrain grids and GIS validation](TERRAIN.md)

[Roofer 1.0 comparison and optional hybrid trial](ROOFER.md)

Massachusetts LiDAR building reconstruction · Pilot 7

[Volume-preserving roof smoothing and V7 results](PILOT7.md) · [Joint roof fitting and v6 results](PILOT6.md) · [Windows setup](START.md)

Use `--smooth` for joint fitting followed by edge-preserving roof denoising. Use `--arrange` for the experimental whole-roof solver. It includes the earlier regularization, protects linked pieces and leaves baseline commands unchanged. Run `roof_lines.py` on the final architecture folder for 3D ridge and valley segments.

**Start with [START.md](START.md) for the v5 workflow, CPU and GPU benchmark, and linked outputs.** The earlier version notes below document the baseline stages.

Reconstruct candidate building solids from LAS or LAZ with class 2 ground and class 6 buildings. Class 5 high vegetation supplies evidence of edge risk. **There is no polygon input.** Existing MassGIS roofprints do not enter the outlines, roof fits, gap filling, ownership or volumes.

A solid represents the space between modeled roof and local grade, with vertical walls under the detected roof edge. This envelope includes overhangs and potentially open canopies. A fully obscured wing, attached house, foundation, basement, actual wall setback or interior floor area cannot be inferred reliably from these measurements alone. Treat this as a research prototype until independent checks cover your acquisition, landscape and building types.

![Two Northampton roof projections before and after regularization](docs/Northampton-Roof-Details.png)

[Northampton pilot results](PILOT5.md) · [Linked building volumes](VOLUMES.md)

**Cache compatibility**  Use fresh output and cache directories. Schema 2 retains classes 1–6 and the point-source ID. The four-sided roof fit runs automatically. Add `--walls` to a run or batch to create the optional wall evidence and alternative solids. See VALIDATION.md for the actual pilot results and limitations.

## Version 4

Read VOLUMES.md for field definitions, limitations, ArcGIS relationships and exact reassembly. Version 4 partitions the original primary roof into keyed architectural pieces. The previous validation report describes the underlying v3 model.

After installing the dependencies below, use this command on Windows with a new output folder. Run on a small block first. The CPU path substitutes `--workers 4` for the GPU list. With a single input tile, build.py run supports `--grid 2` for four ownership windows.

```powershell
python batch.py D:\Lidar\OneProject --scratch D:\Work\Scratch --out D:\Work\V4 --batch-size 4 --stage-workers 2 --gpus 0 1 2 3 --halo 250 --volumes --planes
```

Each populated owner gets an architecture subfolder. The --volumes option runs the contacts screen, generates both parents and pieces, verifies the on-disk MultiPatches and checks reassembly. Separate contacts and walls layers are research alternatives. Do not add their volumes. Avoid duplicate exports. The batch manifest rejects a changed inventory, source or settings. The v4 postprocessing is CPU-based. Retain an acquisition identifier outside the per-run geometry IDs.

### Reproduce the supplied v4 pilot

From a retained v3 run with contacts and a compatible schema 2 point cache, start at volumes.py. These explicit commands create one combined layer per feature type for the single tile. Use per-owner outputs for large inventories. The optional repeat test needs the retained cache. The last command adds repeatability attributes to a new GIS folder.

```powershell
python download_sample.py sample
python build.py stage sample --cache demoCache
python build.py run --cache demoCache --out pilot3 --workers 4 --grid 2 --halo 250 --mask-test --contacts --planes
python volumes.py pilot3 --cache demoCache --out volumes4
python raised_test.py volumes4 --cache demoCache --out volumes4\raised_qa.csv
python piece_viewer.py volumes4 --out Volumes.html
python mark_qa.py volumes4 GIS
```

For a single owner generated with --volumes, substitute its architecture directory for volumes4 in the last three commands. The viewer accepts --ids followed by parent IDs to choose examples. It contains a default sample when none are specified. The supplied HTML uses 24 selected examples. The original v3 roof viewer and its tests are retained below.

## Version 3

Regularization is automatic. No parcels or legacy roofprints are read. A v2 point cache is compatible. Use a fresh output folder. The two new optional switches work with build.py run and batch.py.

- `--planes` exports near-planar PolygonZ faces and 3D crease segments under planes/. The full mesh remains authoritative, since irregular portions may have no exported face.
- `--contacts` records possible height breaks and creates separate, independently closed part alternatives in contacts/. The primary layer always retains one parent. See VALIDATION.md for selection criteria and cautions.
- `--walls` retains the previous wall experiment. Its alternatives and the new roof parts are independent scenarios. Do not overlay them as additive volume.

## Start on Windows

Use a separate 64-bit Python 3.12 environment. Run from the extracted code directory. ArcGIS Pro is optional. No administrator or ArcPy access is needed to build the models.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m unittest -v test_pipeline test_v2 test_architecture test_volumes
```

### Quick check using the Northampton fixture

Run make_fixture.py once. It downloads the USGS tile to the sample folder or verifies an existing copy. If you already have the strip in the fixture folder, skip that command. The fixture contains 4,198,398 returns from the northern 152 m of the USGS tile. It preserves all classes and was recompressed with laspy. It is a subset for testing. Keep it outside any full-tile inventory.

```powershell
& $python make_fixture.py
& $python test_real_seams.py fixture\Northampton-strip.laz
```

On the tested CPU environment this yielded 106 identical mesh records, six with bounds crossing an artificial split. These checks evaluate geometry and determinism. They do not establish detection recall or absolute dimensional accuracy.

### Reproduce the Northampton pilot

```powershell
& $python download_sample.py sample
& $python build.py stage sample --cache demoCache
& $python build.py run --cache demoCache --out demoOut --inset 0.30 --mask-test --edge-test --walls
& $python verify.py demoOut
& $python summarize.py demoOut
& $python viewer.py demoOut\USGS_LPC_MA_Western_B24_18TXM694687 --cache demoCache --out Inspector.html
```

For the exact v3 pilot use the staged sample above. This run processes one source tile in four windows. The optional gallery needs the earlier v2 output directory with matching BIDs and meshes. The ordinary viewer.py works for one owner without v2. The strip test below also checks contact reproducibility.

```powershell
& $python build.py run --cache demoCache --out pilot3 --workers 4 --grid 2 --halo 250 --mask-test --planes --contacts
& $python verify.py pilot3
& $python summarize.py pilot3
& $python test_contacts_holdout.py pilot3 --cache demoCache --out pilot3\step_holdout.csv
& $python tile_layers.py pilot3 GIS
& $python gallery.py pilot3 --old pilot2 --cache demoCache --out Compare.html
```

Keep the GIS folder separate from pilot3. tile_layers.py is for a small single-CRS group, normally the four windows of one source tile. It creates one copy per layer and joins step_holdout.csv if present. It checks size and feature counts and rereads the closed solids. Mask testing requires a retained point cache. For production, use batch.py with the optional exports and repeat selected owners through build.py with a retained cache to run detailed QA. Do not run mask tests on every tile unless needed. The default batch halo is 100 m. Inspect need_halo deferrals and compare against larger halos before committing to that distance.

The download helper verifies the pilot SHA-256 and resumes partial transfers from the USGS host. The [source LAZ](https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/MA_Western_B24/MA_Western_1_B24/LAZ/USGS_LPC_MA_Western_B24_18TXM694687.laz) is a compressed LAS file. Use the original name for the commands above. A different checksum can indicate a USGS revision.

Run `python figure.py Inspector.html Example.png` to create a comparison plate for the Northampton demonstration. It expects a mix of simple and complex roofs with successful mask tests.

The standalone viewer presents selected examples, including difficult cases. Use **Wall test** for the separate clipped scenario on entries marked “wall”. The headline and roof metrics refer to the primary model. Gold points in this mode are wall inliers, visible through the solid. Use **Overlay** and **Trees** to inspect canopy. **Mask test** shows withheld returns in gold against a model fitted without those returns when the test succeeded. Point views use a subsample. It is a lightweight inspection aid with painter's order rendering, so foreground surfaces may not always hide the correct points or triangles. Use the multipatch for precise inspection.

For the real seam regression, this command extracts a 1,500 by 152 m northern strip, reconstructs it once as a single input and again in three 500 m columns, then compares the complete mesh records. It is specific to the named source tile.

```powershell
& $python test_real_seams.py sample\USGS_LPC_MA_Western_B24_18TXM694687.laz
```

### Prepare your tile inventory

- Use a single acquisition, vertical reference and projected metric horizontal CRS per input directory. Split UTM zones and projects. Reconcile cross-project seams independently in a consistent, nonoverlapping metric grid before treating them as complete. Never assign a different EPSG just to match another file.
- Use original, unbuffered tile cores with unique filenames. Do not mix copies, overlapping delivery versions or pre-buffered LAS files. The software checks overlapping bounding boxes in a local batch, but does not deduplicate flightlines or perform datum transformations.
- Verify that class 6 is populated and representative. A ground-only or unclassified point cloud needs a classifier first. Withheld points are excluded. Only class 6 seeds a building. Additional classes can support the optional wall audit. Candidate generation suppresses very small clusters and outlines below 10 m². Missing or entirely misclassified buildings will be absent, without a rejection row.
- Source headers provide rectangular coverage. A bound within 0.15 m of an integer is snapped to that integer. Header extents are a proxy for coverage and cannot prove that a file has no internal voids. For irregular or sparsely sampled bounds use the single-file stage command with `--bounds xmin ymin xmax ymax` from an authoritative tile index. For missing horizontal CRS metadata only, supply `--epsg 6347` if that is the actual coordinate system. Check Z units and vertical reference separately.
- Keep work directories outside the LAS tree. Start with a center tile plus all eight neighbors. Include additional neighbors for large structures. Stage all context before running the center tile. Adding neighbors changes the evidence available to earlier outputs, so rebuild affected owners into a fresh output directory.

### One owner tile or a few tiles

Replace the paths and stem names with your delivery. The cache uses integer millimeter XYZ, class and point-source ID in 16 m spatial bins. It occupies about 20 bytes per retained point plus small indexes. Staging decompresses in chunks, then sorts one tile in RAM per staging worker. Start with one or two CPU staging workers and monitor committed memory. Store the cache on local NVMe. Each owner reads only its neighborhood. Point spacing and classification accuracy still limit achievable precision.

```powershell
& $python build.py stage D:\Lidar\PilotBlock --cache D:\Work\Cache --workers 2
& $python build.py run --cache D:\Work\Cache --tiles CenterStem --out D:\Work\Cpu --halo 100 --workers 4 --grid 2 --inset 0.30 --walls
& $python verify.py D:\Work\Cpu
```

`--grid 2` assigns four subwindows of a single core to separate workers. Each has its own result folder and reads a halo. Omit this option for one output per source tile. With `--tiles` omitted every staged tile becomes an owner. With more than one worker, the workers also share per-building work: fitting, contact checks, partitions and the read-back audits. A worker waiting on its own window, or with no window left, takes buildings from the others. The slowest window no longer sets the run time, and one owner without `--grid` still uses every worker. Results come back in their original order, so outputs are identical for any worker count.

### Four NVIDIA A10Gs

Use the instance driver and a compatible CuPy build. With a CUDA 12 compatible Windows Python environment the following is a starting point. If your installed CUDA toolkit differs, match the package to it. Use [CuPy's install instructions](https://docs.cupy.dev/en/stable/install.html) for a driver-only install or a different toolkit. Install a single CuPy variant.

```powershell
nvidia-smi
& $python -m pip install cupy-cuda12x
& $python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceCount()); cp.show_config()"
& $python build.py run --cache D:\Work\Cache --tiles CenterStem --out D:\Work\Gpu --gpus 0 1 2 3 --grid 2 --inset 0.30 --walls
& $python verify.py D:\Work\Gpu
& $python summarize.py D:\Work\Gpu
```

By default each device gets one process. Pass `--workers 2 --gpus 0` to keep two reconstruction workers on one GPU. Extra workers share devices in round-robin order and each has its own CUDA context and memory pool. The minimum is one worker per listed device. GPU work covers coarse occupancy dilation and scoring larger RANSAC jobs. LAS decoding, spatial indexing, local neighborhoods, polygon regularization, triangulation, validation and output remain CPU tasks. Floating-point reductions can select different near-tied planes. The fused scoring kernel still needs a hardware benchmark. See the [paired test](CITY.md#compare-cpu-and-cuda). Measure throughput and compare output IDs, volumes, rejected features and fit errors on the same block before choosing the GPU path. GPU speedup is uncertain, especially on small residential roofs. Workers share per-building jobs, so one owner without subdivision still uses every worker.

### Bounded batches for a large inventory

```powershell
& $python batch.py D:\Lidar\OneProject --scratch D:\Work\Scratch --out D:\Work\Models --batch-size 4 --stage-workers 2 --gpus 0 1 2 3 --halo 100 --planes --contacts
& $python verify.py D:\Work\Models
& $python summarize.py D:\Work\Models
```

First test a few owners by appending `--tiles StemA StemB StemC StemD` to the batch command. It still reads the inventory to select neighbors. For CPU, replace the GPU option and its device numbers with `--workers 4`. The runner keeps one reconstruction pool for the whole run and stages neighbors in a second pool while owners are processed. Owners follow a Hilbert curve, and each starts as soon as its own neighbors are staged, so a slow tile does not hold up the others. `--batch-size` is the number of owners admitted ahead of reconstruction; it is raised to at least the workers plus the staging workers. A staged tile stays in scratch until no remaining owner needs it. `--cache-tiles` (default 32) caps the staged tiles; above the cap the tile needed furthest in the future is removed first and decoded again later. Allow about 20 bytes per retained point per cached tile, roughly 0.8 GB for a dense 1.5 km tile. Staging and reconstruction now overlap, so plan memory for both pools at once: a 40 million point tile needs about 2.6 GB per staging worker. Each owner sees the same neighbors as before, so results do not depend on these settings. Only temporary files the runner generated are removed, and the temporary cache is removed at normal exit. Re-stage your sample block to create viewers.

An unchanged batch can resume by repeating the command. Only completed owner directories with a summary are skipped. The manifest checks code, settings, input paths, sizes and modification times. Keep the inventory fixed. Use a new output root if any source, algorithm, GPU selection or halo changes. Run a single coordinator per output root. Interrupted runs can leave temporary directories prefixed with pending- or lidar-cache-. Inspect those separately. Direct build.py runs intentionally refuse to overwrite populated folders.

## Reconstruction

1. Establish a common half-meter search grid. Group nearby building returns with a dilated occupancy mask. Within each cluster, trace locally thresholded density contours on a 25 cm grid. Smooth gaps and fit dominant directions and edge positions to the measured outer bands. Preserve oblique features where support for regularization is weak. Dense clusters may still merge.
2. Treat small interior voids as gaps. For voids from 1.5 m², inspect class 2 returns inside an eroded ring. Ground-supported openings retain their inner walls. A ground-poor void over the larger of 40 m² or 27% of the outer area defers that candidate. Lesser ground-poor voids are roof hypotheses. A tree-covered courtyard can still be filled in error.
3. Estimate sloping grade from a thinned, robust plane on nearby class 2 points within 8 m of the outline. Avoid roof-edge returns when fitting the roof. Filter isolated 3D points, then fit local and global random plane hypotheses, refit inliers and peel away supported facets.
4. Attempt a single plane, gable, valley, hip or intersecting gable pair. Intersect planes to retain sharp ridge lines. The generic mixed roof uses a triangulated irregular network with sampled breaklines and locally supported plane predictions. It can smooth a step into a ramp, bridge a narrow gap or miss dormers. Every mixed model receives a review flag.
5. Triangulate the roof, mirror its connectivity on grade, and close exterior and inner boundaries. Check clearance, area, perimeter, Euler characteristic, directed edges, orientation and volume consistency. Integrate triangle area times mean vertex height and compare with the signed tetrahedral volume. Output only positive solids that pass. The separate verifier rereads the shapefile and checks triangle fans, vertex links, connectedness and volume.

### Estimating a hidden peak

For near-rectangular roofs up to 600 m² the supplemental fit uses a common pitch, common angular correction and four independent edge elevations. Iterative robust least squares reassigns points to the lowest plane. Each facet needs at least 12 distributed inliers. The solver checks errors, slopes, clearance and improvement over a competing simple shape. It leaves a prior four-plane hip fit intact. Check coupled_hip in candidates.csv and coupled in withheld.csv. A fit cannot recover a structure with no supporting returns.

### Optional wall evidence

Use `--walls` during processing, or run `python walls.py demoOut --cache demoCache` once when a v2 primary run has no facades folder. The second pass reads only the outlines and roofs generated from the same LAS/LAZ. It looks under eaves for vertical surfaces in classes 1, 3, 4, 5 and 6 at least 0.85 m clear of local ground and the modeled upper surface. Outside edges under 3.5 m are skipped. Search from 0.65 m outward to 1.35 m inward.

A retained line needs at least 12 inliers, 1.4 m of height variation, 52% longitudinal span, vertical variation in two sectors and agreement between two subsets. At most 35% of inliers may be vegetation. The sources test compares two nonzero point-source IDs. If a usable pair cannot be fitted, bands compares alternating 0.65 m strips along the wall. The latter checks spatial repeatability within a scan and can repeat its bias. Trees, porches and fences can still produce convincing alignments.

An alternate model needs stronger evidence, including less than 18% vegetation, more than 70% span, less than 12 cm split discrepancy and edge endpoint offsets between 7 and 110 cm inward. Only eligible edges shift. Adjacent lines intersect at new corners. The edit must preserve a valid footprint inside the roof without strong corner displacement or loss of more than 25% of plan area. The code clips the primary roof triangles to the reduced plan, rebuilds the base and walls and checks closure. Unstable geometry cancels the edit for that entire candidate. There is no imputed offset for an unseen side.

| File in facades/ | Interpretation |
| --- | --- |
| buildings.csv | One row per primary BID. Join id to BID. Use status, veto, used, src_edges, edge_frac, alt_m3 and delta_pct. edge_frac is the fraction of the original exterior perimeter adjusted. |
| wall_lines.shp and edges.csv | Retained segments. Positive inset_m goes inward at edge midpoint. split_m is the larger discrepancy at ±35% of edge length from the midpoint. Filter USED = 1 to see applied lines. An eligible line may belong to a vetoed building. |
| profiles.jsonl | Samples near each retained line, in order along-edge position, signed inward offset, absolute Z, LAS class, source ID. Recover XY with center + position × axis + offset × normal. |
| scenario_solids.shp, scenario_outlines.shp and scenario_meshes.jsonl | Alternate geometry only for SCENARIO rows. Treat all as REVIEW. Support and fit diagnostics refer to the primary roof. Never sum these volumes with primary volumes. |
| audit.json | Counts and verification results. Layers without any features may be absent. |

To rerun the comparison on the same demo tile, use the following commands. The optional --old argument takes the earlier pilot output folder with its original mask tests. compare.py reports unmatched and different records separately. For exact comparisons, keep the environment and source inventory fixed.

```powershell
& $python build.py run --cache demoCache --out demoSplit --workers 4 --grid 2 --halo 250 --walls
& $python verify.py demoSplit
& $python compare.py demoOut --split demoSplit
& $python wall_figure.py demoOut\USGS_LPC_MA_Western_B24_18TXM694687 Wall.png
```

### Border ownership and gaps

Only the tile containing the final polygon's representative point owns it. The minimum bounds are inclusive and the maximum bounds exclusive. A component truncated by the work area yields `need_halo`. A missing neighbor or insufficient grade context yields `missing_tile`. Increase the halo and rerun affected owners together if needed. Very large connected city blocks can exceed the default 100 m halo. Deferred component rows can occur in several adjacent jobs and are not counts of distinct buildings.

The conservative default leaves ambiguous exterior gaps in the measured outline. Density smoothing and line fitting still move boundaries. `--repair-notches` is experimental and disabled by default. It can bridge one small indentation bracketed by nearly collinear measured edges with compatible roof planes, vegetation evidence and little interior ground. Every such change is marked `inferred_edge`. A real recessed entrance can look like a gap. There is no 2D fallback.

## Read the results

| File | Purpose |
| --- | --- |
| solids.shp and sidecars | One MultiPatch per modeled candidate. XYZ are in the source coordinates. |
| outlines.shp and sidecars | LiDAR-derived polygons with matching BID, model, flags and metrics. |
| candidates.csv | Bounding boxes and audit metrics for identified candidates, including deferred and rejected cases. Join id to BID. IDs are hashes of rounded bounds and can change on rerun with new data. |
| meshes.jsonl | World XYZ stored to five decimal places, zero-based triangle indices and the number of roof faces. Roof faces come first, then the same number of base faces, then walls. |
| summary.json | Input metadata, class counts, owner bounds, neighbor names, backend and counts. Source WKT is authoritative for Z. |
| withheld.csv and masked.jsonl | Optional interior tests and successful replacement meshes with withheld XYZ. |
| edge_test.csv | Optional boundary stress tests. A successful fit may still have lost an entire edge. |
| errors.log | Unexpected numeric or geometry failures encountered during reconstruction, if any. |

**SCREENED** passed automated screens. **REVIEW** passed closure checks but has one or more quality warnings. **DEFERRED** has unresolved context or geometry. **REJECTED** failed fitting or geometry checks. Neither of the last two produces a solid. Review is intentionally conservative. Do not publish a sum of only screened buildings as a complete inventory.

- `area_m2` is horizontal roof plan area. `volume_m3` is the modeled envelope. `mean_h_m` divides volume by plan area. `max_h_m` is maximum modeled vertical separation. `roof_z_m` is absolute peak elevation. `grade_z_m` evaluates the ground plane at the local cluster origin.
- `--inset 0.30` integrates the same fitted height field after moving all wall lines 30 cm inward, including around courtyards. The result is `inset_vol_m3`. This tests sensitivity without changing the delivered geometry. It is not a correction or confidence interval.
- `support` is the sampled fraction of the modeled plan within 1 m of a fitted class 6 return whose vertical residual is under 40 cm. `gap_m` is the largest sampled support distance. Neither detects an entirely missing extension. `fit_med_m` and `fit_p90_m` are in-sample absolute vertical residuals on filtered returns. `grade_p90_m` and `ground_gap_m` indicate grade uncertainty.
- `infill_m2` covers explicit enclosed void fills after density smoothing. `edge_add_m2` tracks optional notch repair. `edgeveg` is the high-vegetation fraction among class 5 and 6 returns near the boundary. Examine tree_edge, local_canopy, edge_gap, infill, neck, court, grade and residual flags before trusting an estimate.
- `--mask-test` removes a disk of class 6 returns near the largest inscribed circle, with radius capped at 3 m. `--edge-test` masks the midpoint of a longest edge up to 2.25 m radius and substitutes high synthetic canopy. Both require at least 25 hidden returns and a radius of at least 1.35 m. They reuse the original candidate location and test a local rebuild, not end-to-end detection recall. Metrics condition on successful tests. Always report exclusions and failures.
- Results are per candidate. Inspect neighboring overlaps and obvious merges. For independent validation, sample simple, complex, dense urban, forested and hillside structures in each project. Check detection recall, split and merge rates, boundary distances and signed area and volume errors against independent same-vintage wall and roof measurements. Reserve separate sites for final evaluation.

## ArcGIS Pro

Open solids.shp in a local scene and use absolute heights. The PRJ carries the horizontal CRS. Confirm the correct vertical reference and meters in the scene. Avoid adding terrain elevation twice. The optional script below runs with the ArcGIS Pro Python interpreter and 3D Analyst, copies one shapefile into an existing geodatabase and runs [Is Closed 3D](https://pro.arcgis.com/en/pro-app/latest/tool-reference/3d-analyst/is-closed-3d.htm) on that copy. Inspect any failures after geodatabase precision snapping. This step has not been exercised in ArcGIS Pro.

```powershell
& "C:\Program Files\ArcGIS\Pro\bin\Python\Scripts\propy.bat" arcgis_check.py D:\Work\Models\CenterStem\solids.shp D:\Work\Review.gdb\Center3D
```

## Sources

USGS 3DEP, MA_Western_B24, [project directory](https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/MA_Western_B24/MA_Western_1_B24/). The [USGS Massachusetts fact sheet](https://pubs.usgs.gov/publication/fs20253044/full) distinguishes the 2024 western acquisition from the earlier eastern one. The [MassGIS Structures documentation](https://www.mass.gov/info-details/massgis-data-building-structures-2-d) gives context for roofprint vintage and lean. These are independent experimental outputs, not official MassGIS or USGS building products.

The optional tested-versions.txt records the reference environment. The fixture builder extracts a subset of USGS public data. All 4,198,398 fixture point records and attributes were compared against the complete downloaded tile using the northern strip extent. The source LAZ checksum in download_sample.py is from the download used here.
