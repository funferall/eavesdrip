# Windows Roofer and open distribution

[Current hybrid defaults, canopy infill and selection results](ROOFER_FIRST.md)

The two tools are independent. Use export_open.py directly on an existing final hybrid buildings folder to reproduce the accepted geometry. Rerunning the native reconstruction can change roofs.

## Windows x64

Roofer supplies a [Windows archive](https://github.com/3DBAG/roofer/releases/download/v1.0.0/roofer-windows-x86_64-v1.0.0.zip). The [installation guide](https://innovation.3dbag.nl/roofer/getting_started.html) describes the extracted bin directory. The benchmark used the Linux version of the same release. Windows Server 2022 and the EC2 GPUs still need a host test. Use PowerShell in an environment with Python 3.12, requirements.txt and GDAL 3.10 CLI tools on PATH. Extract the complete bundle and keep its share directory intact. The checks below use a fresh destination and verify the published v1.0.0 archive digest.

~~~powershell
$ErrorActionPreference = "Stop"
$zip = Join-Path $env:TEMP "roofer-windows-x86_64-v1.0.0.zip"
$dest = Join-Path $env:LOCALAPPDATA "Programs\roofer-1.0.0"
Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/3DBAG/roofer/releases/download/v1.0.0/roofer-windows-x86_64-v1.0.0.zip" -OutFile $zip
if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne "143413f13f347138dae731b345b8bcdc70f66e3f8bf77da260068f577b40ae7f") { throw "Unexpected release digest" }
Expand-Archive -LiteralPath $zip -DestinationPath $dest
$exe = (Get-ChildItem -LiteralPath $dest -Filter roofer.exe -Recurse | Select-Object -First 1).FullName
& $exe --version
if ($LASTEXITCODE -ne 0) { throw "Roofer failed to start" }
ogr2ogr --version
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest discover -v
~~~

## Run two native candidates

Follow [TERRAIN.md](TERRAIN.md) through the proxy generation step. Replace the two native commands with this invocation. Pass every real neighboring source needed for the owner batch, in the same order. Omit proxies.las if there are no infill points. The bounds below are only for Northampton.

~~~powershell
$laz = "D:\Lidar\USGS_LPC_MA_Western_B24_18TXM694687.laz"
$box = @(694500,4687500,696000,4689000)
& $py roofer_pair.py inputs $exe native $laz proxies.las --jobs 4 --cache-las
if ($LASTEXITCODE -ne 0) { throw "Native runs failed" }
& $py hybrid_finish.py cacheFull inputs smooth7 native\first result @box --workers 4
if ($LASTEXITCODE -ne 0) { throw "Review hybrid errors" }
~~~

The default reads original files directly. The example opts into the temporary LAS optimization. The default runs Roofer once with four CPU jobs. Add `--runs 2` for the older repeat check, which runs two processes at once. Use --serial to reduce peak memory, or decrease --jobs when other tiles compete for cores. The launcher sets the same keep-outline, precise and retry options as the terrain pilot. Keep the native folder, including pair.json and the run logs. The temporary cloud paths inside the logs expire when the pair completes.

With --cache-las, only ordinary LAZ files are expanded. The temporary LAS retains point order, dimensions, flags, original scales and offsets. The launcher checks headers after decoding. It refuses waveform and COPC inputs on this path. Allow local disk space for all uncompressed LAZ sources in the batch plus output and temporary files. Pass --scratch with an existing local directory to choose a fast disk. The sample needed about 1.2 GB for the temporary LAS. The original files remain unchanged.

## Publish a reviewed owner batch

~~~powershell
& $py export_open.py result\buildings distribution
if ($LASTEXITCODE -ne 0) { throw "Do not publish a partial export" }
& $py -m pip install fastjsonschema==2.22.3
Invoke-WebRequest -UseBasicParsing -Uri "https://raw.githubusercontent.com/cityjson/specs/2.0.1/schemas/cityjson.min.schema.json" -OutFile cityjson.min.schema.json
& $py validate_cityjson.py distribution cityjson.min.schema.json
if ($LASTEXITCODE -ne 0) { throw "Schema check failed" }
~~~

The exporter reads the accepted MultiPatch layers from hybrid_gis.py. It decodes both CityJSON views, checks oriented topology and positive volume for every solid, and compares the assembled parent hashes after removing matching internal faces. It checks GeoPackage counts, key lookups, roof Z metadata and SQLite integrity. The optional second command checks the official JSON schema. Neither step certifies absolute accuracy, exterior wall locations, all self-intersections or LoD 2.2.

* **parents.city.json** contains one Solid per Building, with source and QA fields. Use this view for envelope volumes.
* **pieces.city.json** has Building containers with linked BuildingPart solids. HOST_ID identifies the support for raised components. The two views represent the same structures. Sum a single representation.
* **buildings.gpkg** contains the projected base polygons, an attributes table of components, and a spatially indexed Polygon Z layer of upward-facing roof triangles. This layer has no walls or floors. Join to buildings on PARENT_ID.
* Keep the full survey.wkt, audit, validation and quality files with the geometry. The referenceSystem URI identifies the horizontal CRS. H_EPSG and V_EPSG preserve the two codes on the parents. Heights are absolute orthometric metres for this pilot. Readers need 64-bit integers or doubles for the 1e-7 m storage lattice. The lattice preserves stored coordinates. Survey accuracy is a separate question.

Use one download per owner batch and a statewide tile index. Include acquisition and processing versions, license, CRS, coverage caveats, checksums and the release identifier in a public catalog. A 3D Tiles visualization is a separate derivative. This pilot does not publish to a public catalog.

## Northampton pilot measurements

On Linux, two concurrent native Roofer 1.0 processes each used four jobs, the same 1,302 LiDAR outlines, original point order and proxy LAS. Each row measures the elapsed time to complete both runs. The temporary LAS time includes decompression. The first trial used a Python benchmark harness and the second used roofer_pair.py with its header checks. Trial order was reversed in the second test. No EC2 performance is inferred.

| Trial | Read LAZ twice | Share decoded LAS | Elapsed reduction |
|---|---:|---:|---:|
| Benchmark harness | 76.55 s | 63.00 s | 17.7% |
| New launcher | 74.86 s | 68.63 s | 8.3% |

An additional point-by-point byte check on the first trial matched all 39,389,431 records. Native output was variable. In the first trial, 159 of 1,302 geometry signatures differed between the two direct runs, and 176 differed between the two temporary LAS runs. After running the complete hybrid checks, the direct and temporary workflows differed on 101 final shell hashes, with a maximum relative volume change of 3.95% against direct. Comparing the earlier accepted LAZ pilot to the fresh direct LAZ result also produced 91 changed hashes. Median per-building mean absolute roof residual was 16.71 cm for direct and 16.68 cm for temporary LAS. This test does not isolate the effect of input format from native run variation. Preserve an accepted release and use the independent exporter for distribution.

The open pilot used the original accepted 1,302 parents and 1,686 pieces. Both files passed the pinned schema. Each representation returned all 1,302 original shell hashes. The GeoPackage has 366,725 upward-facing triangles. A combined ZIP with the two 3D representations, GeoPackage, QA, audit and metadata was about 36 MB.
