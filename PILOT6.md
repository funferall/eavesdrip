# Eavesdrip | Joint roof fitting

This opt-in pilot follows the v5 reconstruction, partition and regularization. The baseline remains available with `--regularize`. No parcels, image footprints or external shape templates are read. Use a fresh output directory. Keep one acquisition and horizontal/vertical reference system per run.

## Reproduce on Windows

Follow START.md to install Python dependencies, create the sample folder and stage the USGS tile into cacheFull. In PowerShell, from the project folder with the same Python environment, run

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest discover -v
& $py test_real_seams.py fixture\Northampton-strip.laz
& $py build.py run --cache cacheFull --out pilot6 --grid 2 --workers 4 --halo 250 --arrange
```

Each populated ownership window contains an architecture folder. To consolidate a small pilot, or reprocess retained owner folders with contact results and their original staged cache, run

```powershell
& $py volumes.py pilot6 --cache cacheFull --out prior5 --regularize
& $py volumes.py pilot6 --cache cacheFull --out joint6 --arrange
& $py changes.py joint6 --arrange
& $py check_roofs.py prior5 joint6
& $py roof_lines.py joint6
& $py review.py prior5 joint6 cacheFull comparison.html --arrange
& $py reassemble.py joint6\pieces.shp
```

For production trials use the per-owner folders. The consolidation commands repeat a portion of the processing. For four A10Gs with a compatible CuPy environment first run the same staged owner through both backends. All repetitions are retained. Review timing, parent IDs, hash differences and volume changes in benchmark.json. CPU and GPU hypothesis scores may differ near ties.

```powershell
& $py benchmark.py cacheFull USGS_LPC_MA_Western_B24_18TXM694687 bench6 --workers 4 --grid 2 --gpus 0 1 2 3 --repeat 3 --arrange
& $py batch.py D:\Lidar\OneProject --scratch D:\Work\Scratch --out D:\Work\V6 --batch-size 4 --cache-tiles 32 --stage-workers 2 --gpus 0 1 2 3 --halo 250 --arrange
```

Use a cache budget large enough for all neighbors of at least one owner and preferably several concurrent owners. A 250 m halo is a pilot setting. Inspect deferred edges and large complexes. A changed source hash requires a fresh batch folder. The arrangement stage runs on CPU. The four-worker comparison used a CPU stand-in for device selection and array operations. It verifies routing and job serialization only. Actual CUDA execution and Windows file-lock behavior remain to be tested on EC2.

## Read in ArcGIS Pro

Northampton tile 18TXM694687, USGS MA Western B24, acquired 2024, published 2025. NAD83(2011) UTM 18N, EPSG 6347. Vertical heights in metres NAVD88. The PRJ files describe horizontal coordinates. Use absolute heights and toggle parents and pieces separately. The new algorithm changes only the final architecture layers. Upstream solids and the earlier optional planes layer describe earlier stages.

- parents.shp contains one closed shell per detected structure. pieces.shp contains the matching closed solids. GROUP_KEY, PARENT_ID, PIECE_ID and HOST_ID preserve lineage. Add VOL_M3 across the pieces only once. Each TOTAL_M3 repeats a parent total. EVIDENCE records ARRANGEMENT for a complete replacement or JOINT for selective fitting. METHOD and STATUS retain the earlier screen. Maintain an acquisition/version identifier alongside these local keys.
- arranged.shp indexes accepted host edits. Filter AUDIT = 'WORSE' to review increased point residuals. BEFORE_CM and AFTER_CM are vertical mean absolute differences on audit cells. GAIN_CM is positive for an improvement. DELTA_M3 measures the parent change relative to v5. Piece plans can overlap at supported projections. joins.shp indicates cuts to grade.
- roof_lines.shp contains final 3D ridge and valley segments across all parents. It skips mirrored cap interfaces and requires two sufficiently planar patches with at least two triangles and 1 m² of plan area each, a fold over 7° and a segment at least 35 cm in plan. This diagnostic omits shorter or uncertain creases. It includes hip lines in RIDGE.
- arrangement_qa.csv records the v6 decision for every candidate. Use only accepted rows for statistics. On selective rows, pitch fields may describe an earlier rejected full trial. flat_before and flat_after measure near-exact coincidence with newly fitted planes and thus favor the new geometry. Use coplanarity.csv for symmetric comparisons. It measures the fraction of projected host area with an adjacent triangle within 0.5° on each mesh separately. The viewer uses this measure.
- parents.csv records arranged, prior_m3 and delta_m3 relative to the original pre-partition envelope. features_qa.csv and roof_qa.csv record earlier v5 decisions. Ignore repeated estimates for aggregate volume. report.json records geometry checks. ArcGIS users can run arcgis_relate.py with the architecture folder and a fresh geodatabase path. The separate arcgis_check.py requires 3D Analyst.

## Algorithm and limits

The solver searches combinations of plane intersections and unions, jointly refits active planes and estimates common pitches for compatible orientations. It nodes intersection lines across the footprint, dissolves inactive cuts and tests one continuous surface. A complete replacement must materially simplify geometry or demonstrably align pitch without increasing fit or selection mean errors on the pitch-only path. A rectangular raised solid can be seated on a single supporting facet with exactly mirrored interface triangles. A crossing or uncertain interface blocks the complete replacement.

When a simple arrangement fails, the selective path moves supported interior vertices to jointly fitted planes or their intersection lines. It fixes footprint XY and locks projection seams. It checks for folds and collapses only coplanar interiors. Unsupported portions retain the earlier mesh where possible. Multiple sections reaching grade keep v5 geometry. The code requires positive volumes, exact joins, stable point residuals and at most 1% change against both the v5 and original parent. Exact shell hashes check reassembly. These tests do not certify all possible geometric intersections, building identity or LoD2.2 accuracy.

## Northampton results

- 335 of 1,302 parents changed. 17 complete fits regularized pitch and 318 selective fits preserved more complex geometry. The latter included 77 parents with 101 existing raised volumes. All 131 multi-section cases were protected. One unsuccessful triangulation retained v5 geometry. The remaining parents also retain v5 when an edit fails the evidence tests.
- 152,002 host top triangles became 140,324 across accepted cases. Mean host coplanarity increased from 66.0% to 68.9%. Complete fits can add triangles to represent a consistent pitch. The largest absolute parent volume change versus v5 was 0.623%.
- Pooled absolute height difference fell from 26.58 to 26.45 cm over 220,046 class 6 audit points. 254 changed hosts improved and 81 worsened. The largest increase was 1.33 cm. The audit uses fixed 0.5 m cells reserved from the new fitting and selection steps. Initial detection, base geometry and plane proposals use all returns. These figures measure agreement with this survey and cannot establish independent physical accuracy. 1,229 parents retain REVIEW.
- Four ownership windows and a consolidated run produced matching JSON groups. 1,302 parent and 1,686 piece MultiPatches passed readback and reassembly. A separate real strip reconstructed identically across three splits and across six owners with forced cache eviction. Four simulated device slots each processed work. No GPU speed claim follows from these tests.
