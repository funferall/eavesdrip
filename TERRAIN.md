# Eavesdrip hybrid terrain pilot

[Current hybrid defaults, canopy infill and selection results](ROOFER_FIRST.md)

[Faster combined command and equivalence checks](PERFORMANCE.md)

This branch uses the survey for detection, grade and QA. No parcels or external roofprint vintages enter the model. Use this as an optional postprocess on one owner batch at a time. The original reconstruction and four-GPU scheduler are unchanged.

## ArcGIS Pro

Extract the full package. Open buildings/parents.shp as a MultiPatch layer with absolute elevations, zero vertical offset and metre units. Use buildings/plans.shp for the actual projected base polygons in 2D. Use buildings/pieces.shp separately to examine or reassemble solids. Drawing both solid layers together produces overlapping surfaces. All records are for review.

The Northampton survey is NAD83(2011) / UTM zone 18N (EPSG 6347), NAVD88 height (EPSG 5703), GEOID18, in metres. The shapefile PRJ contains the horizontal reference. The original compound WKT2 accompanies each group in survey.wkt. Set the scene's vertical reference explicitly. Do not assign a different zone, apply a second geoid correction, or drape the models on a hillshade. Use a verified geographic transformation for other project CRSs. This pilot keeps the native coordinates.

Parent volume encloses the roof envelope down to estimated grade, including potential overhangs and open areas. It excludes basements. It is not a measurement of occupied space. Touching structures can share an envelope. No ownership boundaries, eave offsets or verified dormer labels are inferred.

| Field | Meaning |
|---|---|
| PARENT_ID, GROUP_KEY | Relate parent, component and plan tables. Group keys include the horizontal EPSG code. |
| PIECE_ID, HOST_ID, KIND | Unique part, supporting part if present, and CORE, SECTION or RAISED. An accepted single Roofer part uses a new part ID. |
| VOL_M3, TOTAL_M3 | Feature volume and full parent volume. Sum VOL_M3 on one layer only. |
| PLAN_M2, MEAN_H_M, BASE_Z_M | Parent projected area, volume divided by area, and estimated mean base elevation. |
| SOURCE, DECISION, GRADE | Chosen roof engine, roof decision, and ground decision. |
| DZ_M, DV_M3 | Applied base shift and resulting volume change from the selected roof on its previous grade. Positive DZ_M raises the base. |
| ROOF_MAE | Mean absolute vertical discrepancy in metres against original class 6 returns at least 20 cm inside the input outline. Same-survey fit only. |
| EDGE_M, EDGE_BINS | Median across-source edge spread in metres and supported segments. Missing evidence is unknown. |
| MAX_GAP, COVER6 | Largest distance to ground support inside the masked footprint in metres and fraction of plan cells with building returns. Unavailable where the terrain test was skipped. |
| H_EPSG, V_EPSG, SHELL_HASH | Source references and digest for reassembly. |

Fields other than component identity and volume describe the parent. See buildings/quality.csv for alternatives, source support, centroid displacement, symmetric difference area, roof residuals, missing intersections, and signed ground changes. Use validation/decisions.csv and scores.csv for the earlier native comparison. These are intermediate decisions before preserving multipart groups. The final choices are in buildings/quality.csv.

## Tile products

The five 0.5 m Float32 GeoTIFFs have aligned cell edges, north-up rows, and NoData of -9999. Elevation grids carry compound CRS metadata. Differences and distances carry the horizontal CRS and metre units. grid.json records bounds, sources, coverage and the projection round trip. The 0.5 m cell size follows the [USGS QL1 table](https://www.usgs.gov/ngp-standards-and-specifications/lidar-base-specification-tables). These are diagnostic derivatives without hydroflattening or formal product certification.

* dem.tif averages staged class 2 observations in each cell, withholding cells that also contain class 6. Missing cells use normalized Gaussian interpolation blended between adjacent powers of two according to ground distance. Kernel support ends at 48 m per axis. Gaps beyond 24 m remain empty.
* dsm.tif takes maximum observed elevation across staged non-withheld classes 1–6. ndsm.tif subtracts the DEM from this surface. Canopy and outliers remain visible. Small negative differences are retained.
* roof_agl.tif uses only the class 6 maximum above terrain. A blank roof cell means insufficient support. No synthetic returns enter any grid.
* ground_gap.tif measures distance to the nearest accepted class 2 cell center, zero for observed cells. Its NoData mask includes gaps exceeding 24 m.

The building model recomputes terrain with each full footprint plus 0.5 m masked. This prevents stray ground classifications inside a building from pulling the floor upwards. Consequently the model's grade can differ from the public DEM sample. The mean masked DEM residual shifts the existing plane vertically. No roof vertex is moved by this correction. The algorithm preserves slope and shared interfaces, keeps raised pieces on their hosts, and checks the predicted change of minus area times shift against the integrated solid.

Ground adjustment requires full surrounding coverage, at least 25 interior cells, maximum ground distance 12 m, residual standard deviation at most 30 cm, and changes within 25 cm and 3% of volume. Unsupported, uneven, oversized or unsafe proposals retain the local grade. These pilot thresholds have not been calibrated statewide. Review edge_context records again with adjacent tiles.

## Windows reproduction

Follow [PILOT7.md](PILOT7.md) to stage the survey, retain owner outputs in pilot7 and produce smooth7. Use the [Roofer setup](ROOFER.md), Python requirements, and GDAL command line tools on PATH for GeoTIFF export. Tested with GDAL 3.10.3. Use fresh output folders. The example includes the pilot's original owner set, native tile and model-derived gap estimates.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$exe = "D:\Tools\roofer\bin\roofer.exe"
$laz = "D:\Lidar\USGS_LPC_MA_Western_B24_18TXM694687.laz"
$box = @(694500,4687500,696000,4689000)
& $py -m unittest discover -v
& $py terrain.py cacheFull grids @box
& $py check_terrain.py cacheFull validation @box
& $py roofer_trial.py prepare inputs pilot7
& $py roofer_infill.py inputs cacheFull smooth7 $laz proxies.las
& $py roofer_trial.py native inputs first $exe $laz proxies.las --retry --precise --keep-outline
& $py roofer_trial.py native inputs second $exe $laz proxies.las --retry --precise --keep-outline
& $py roofer_score.py inputs cacheFull smooth7 first scores
& $py roofer_hybrid.py inputs smooth7 first scores hybrid --repeat second
& $py hybrid_gis.py cacheFull inputs smooth7 hybrid scores buildings @box --keep-parts
& $py reassemble.py buildings\pieces.shp
~~~

If no proxy LAS is generated, leave it out of both native runs. For neighboring tiles pass all actual halo LAZ files to both native calls and keep the matching schema 2 caches. Use one CRS and acquisition per batch. Maintain the original 250 m owner halo and defer unresolved boundary structures. The gridding step needs at least 48 m of context beyond core cells and the building step beyond whole outlines. Use the same upstream owner subset throughout. The bounds set the grid and select nearby caches. The owner list controls which whole parents are exported. Never export the same owner in two batches. Use matching known horizontal and vertical EPSG codes and metre axes. Process different UTM zones in separate native runs and resolve zone-boundary ownership before combining.

The terrain and Roofer stages run on CPU. Keep batches small enough for memory and shapefile limits and cap concurrent native processes to fit available CPUs. Use one Roofer job per batch with two successive passes. This remains an opt-in workflow. There is no measured four-A10G throughput yet.

## Earlier Northampton results with strict selection

* Two Roofer runs used the same LiDAR outlines with terrain clipping and simplification disabled. Each candidate must pass the earlier repeat, roof fit, coverage, grade clearance and volume checks. Reject base differences above 1% symmetric difference or 0.30 m Hausdorff distance. Of 763 candidates, 204 remained V7 to preserve existing linked pieces. The final 559 Roofer and 743 V7 roofs retained 1,302 parent keys with 1,686 components. Repeat checks rejected 162 changed candidates. Preserve the accepted artifacts for exact reproducibility.
* On 1,275 comparable parents, median per-parent roof MAE went from 19.14 cm to 16.56 cm. The 559 replacements went from 263 to 50 median roof triangles. The same survey influenced selection. These are fit diagnostics with selection bias. No independent roof truth was available.
* The grade screen adjusted 982 models. All 1,302 parents and 1,686 pieces passed on-disk directed-edge, vertex-link, connectivity, nondegenerate-face, positive-volume and reassembly checks. These checks do not certify all geometric self-intersections or LoD 2.2 compliance.
* The holdout uses 529 regularly spaced pads of 8 × 10, 12 × 16 and 16 × 24 m. It requires at least 60% visible ground cells, at most 1% building cells and a solvable ring. All 262 eligible pads had paired predictions. Ground returns within the pad plus a 0.5 m margin were hidden. Signed mean elevation error on observed cells times negative full area estimates volume error. The screened model assumes an 8 m mean height and adjusted 215 pads.

| Error across 262 pads | Existing plane | Raw DEM | Screened plane |
|---|---:|---:|---:|
| Median absolute mean grade error | 7.30 cm | 4.78 cm | 5.16 cm |
| Median absolute volume error | 10.17 m³ | 7.70 m³ | 7.80 m³ |
| Mean absolute volume error | 27.82 m³ | 22.15 m³ | 25.26 m³ |
| 90th percentile absolute volume error | 68.16 m³ | 58.18 m³ | 66.69 m³ |

The controlled test estimates error from grade alone on exposed terrain. Construction can change the hidden ground. Large-error cases remain, especially on irregular slopes. The raw DEM scores better here, while the screened solution limits model changes and retains the existing planar base.

For positional QA, each long exterior segment is split into bins of up to 3 m. Each nonzero point-source ID needs eight class 6 observations within the sampling band. Compare the second outermost return across sources. The median building spread was 13.6 cm for 754 parents with at least one qualifying bin. This includes density, occlusion and edge sampling effects. It cannot identify shared offsets or locate the wall under an overhang. Absolute accuracy requires independent higher-accuracy control.

For the strip test, stage the same points as one continuous strip and six adjacent 250 m cores. Run the following with those caches and fixed trial models.

~~~powershell
& $py terrain_seams.py stripCache sixCache 694500 4688848 696000 4689000 --trial hybrid\trial.shp
~~~

No cells changed in any of the five grids. All 121 fixed trial parents in the strip had identical grade decisions and edge statistics. Eight crossed internal cuts. This isolates the terrain stage. Native Roofer can still vary between runs.
