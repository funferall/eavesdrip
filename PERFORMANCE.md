# Faster hybrid processing

Use this after the two native Roofer runs in [TERRAIN.md](TERRAIN.md). Keep the same cache, LiDAR outlines, V7 volumes, native runs and owner bounds together. The two native runs must come from the same inputs and options. Use their original order.

## Run on Windows

In the repository environment with Python 3.12, the dependencies from requirements.txt and GDAL CLI on PATH, run the following in PowerShell. These are the pilot extents in the original projected coordinates. Change them with the owner batch.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$box = @(694500,4687500,696000,4689000)
& $py hybrid_finish.py cacheFull inputs smooth7 first second output4 @box --workers 4
if ($LASTEXITCODE -ne 0) { throw "Hybrid export failed" }
Get-Content output4\performance.json
~~~

The command combines roof scoring, repeat and grade screening, GIS export, raster export and final checks. Skip the separate terrain.py, roofer_score.py, roofer_hybrid.py and hybrid_gis.py commands when using it. The optional hidden-ground experiment in check_terrain.py remains separate. Use a fresh output directory. The parent process writes only one set of owner records. It never reassigns ownership based on the grid bounds.

* **buildings** contains parents, pieces, plans and quality.csv. Only use a batch after the command succeeds and audit.json has been written.
* **grids** contains the five terrain and surface layers and reference metadata.
* **scores** and **hybrid** contain intermediate comparisons and candidate geometry. The final linked layers are in buildings.
* **performance.json** lists timings for the three child commands, including process startup and on-disk audits, plus SHA-256 digests of their files. The reported stage sum excludes the final digest pass.

Keep the two native run folders. Native Roofer can change its solutions on fresh runs, even with identical inputs. The timing and equivalence tests below isolate downstream processing by holding both candidate sets fixed. They exclude LAS staging, detection, V7 fitting, proxy generation, the two native Roofer calls, and optional experiments.

## Verify before scaling

For an exact comparison, create a serial reference output and run with four workers on the same files. A previous export can serve as the reference if it contains the same four stage folders. The command returns a failure on a missing, extra or changed file. Compare on the same machine with the same dependencies and DBF creation date, before opening the outputs in a GIS that may add indexes or sidecars. A changed hash requires inspection even if geometry appears identical.

~~~powershell
& $py hybrid_finish.py cacheFull inputs smooth7 first second serial @box --workers 1
if ($LASTEXITCODE -ne 0) { throw "Serial export failed" }
& $py hybrid_finish.py cacheFull inputs smooth7 first second parallel @box --workers 4 --reference serial
if ($LASTEXITCODE -ne 0) { throw "Check the differences in parallel\performance.json" }
& $py -m unittest discover -v
~~~

For a staged strip and six matching cores, the following checks numerical equality across source tile cuts. It uses the original trial shells to isolate changes in terrain and edge measurements.

~~~powershell
& $py terrain_seams.py stripCache sixCache 694500 4688848 696000 4689000 --trial parallel\hybrid\trial.shp --workers 4
~~~

## Resource use

The worker count controls CPU parallelism within the current stage. The stages run consecutively. Start with one batch and four CPU workers on the EC2 instance. The existing GPU scheduler is unchanged. Budget the total number of simultaneous CPU workers across all batches, native Roofer jobs and other upstream work. Check CPU use, free RAM and disk throughput before increasing concurrency. Four GPUs do not imply four CPU workers per GPU.

A separate `volumes.py` run takes `--workers N` too. It uses the same shared building queue as `build.py run`, and its output is byte-identical for any worker count. On the Northampton pilot (`volumes.py pilot7 --smooth`, 1,302 parents, all 28 files SHA-256 identical), the time fell from 226 s with one worker to 35 s with four on a 24-thread laptop.

Use local fast storage for the cache and output. Workers open shared, read-only maps of survey points and the two observation grids. Temporary grid maps use eight bytes per padded cell, about 78 MiB on this tile, and are removed when the workers exit. Each active process still has private geometry, libraries and scratch arrays. The queue holds at most four outstanding tasks per worker. Only one worker is used by default.

## What changed

* Read schema 2 survey blocks in integer millimetres. Each thread owns a disjoint band of rows with the same half-open cell rules. Reuse the observation grids for the masked building grade and the five GeoTIFFs.
* Interpolate in 640-cell blocks with 96 cells of overlap. Keep the same distance cap, Gaussian kernels, masks, precision and NoData. Restrict point-in-polygon tests to the occupied window plus the ground exclusion margin.
* Group short faces by ring size and use the same GEOS constrained triangulation in batches. Retain the original routine for holes, long rings and ambiguous projections. Emit results in original face order.
* Use bounded process queues for building work, one ordered writer per layer and independent read-back checks of parents, pieces and reassembly. Keep the original native repeat check, grade limits, roof scores and topology tests.

## Northampton benchmark

The test used one 1,500 m square tile (USGS_LPC_MA_Western_B24_18TXM694687), 39,389,431 source records, a schema 2 cache and 1,302 owner envelopes. The two fixed Roofer 1.0 CityJSONSeq runs were made with the clipping and simplification settings in TERRAIN.md. This was a Linux CPU test with nine logical CPUs available, Python 3.12 and local storage. The four-worker setting uses Python's spawn method. Windows and the four-A10G host still need separate throughput measurements.

The baseline used the serial scripts from commit 7f50edb. Each measurement includes interpreter startup, output writing, reassembly and validation. The previous command time is the sum of the four individual programs. The new command time also includes the launcher and both sets of file hashes for the comparison. CPU seconds sum user and system CPU time across the process tree. They can exceed elapsed seconds. The pilot used a warm filesystem cache and individual timings can vary.

| Postprocessing configuration | Scoring, s | Selection, s | Grids and GIS, s | Elapsed, s | CPU, s |
|---|---:|---:|---:|---:|---:|
| Previous serial | 26.6 | 18.0 | 82.1 | 126.7 | 126.4 |
| One worker | 20.9 | 13.5 | 63.1 | 98.2 | 97.8 |
| Four workers, first run | 8.6 | 8.7 | 23.2 | 41.1 | 133.8 |
| Four workers, repeat | 7.6 | 7.1 | 18.7 | 34.2 | 108.2 |

The comparison covers all 37 files in the four output directories. Each optimized run reproduced the same SHA-256 digests. This includes 559 selected Roofer roofs, 743 retained V7 roofs, 982 ground adjustments, 1,302 parent solids and 1,686 linked pieces. A separate direct comparison against the distributed Northampton-Terrain ZIP matched all 27 corresponding data and comparison files.

On the first native run, comparing all 78,027 faces across 1,302 shells yielded the same triangles in the same order or the same exception for every shell. That isolated operation took 10.34 seconds individually and 3.89 seconds batched. It is already included in scoring. Across the six-core strip, all five raster arrays matched exactly, including NoData. All 121 fixed trial parents matched on terrain and edge metrics, including eight crossing cuts.

For this tile, use four workers to minimize waiting for a single batch. The two runs averaged 37.6 seconds, about 3.4 times faster than the previous serial commands. The optimized single worker used the least CPU time, about 23% below the previous serial run. When other stages saturate CPU or memory, test one worker per independent owner batch. This pilot does not determine the fastest statewide schedule.
