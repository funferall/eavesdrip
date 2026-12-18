# Cambridge whole-tile test

This page records the original constant-offset experiment. See [Placement and QA](PLACEMENT.md) for the updated export and [the current command](README.md#cambridge-example).

**1,351 buildings on 2.25 km²** | **1,344 with image-derived wall colors** | **179.65 seconds for texturing and export**

The test paired MassGIS ortho tile **19TCG270920** with USGS LiDAR tile **19TCG327692**. The 1,500 × 1,500 m square spans Kendall Square and nearby residential blocks in Cambridge. The southwest corner is (327000, 4692000) in EPSG:6348. Survey heights are NAVD88 metres (EPSG:5703). The web and scene layers use the handoff's approximate −28.4 m separation to get ellipsoidal heights. Check this offset locally before overlaying precision data.

## Coverage and geometry

The input had 32,059,570 LiDAR points. The wall filter moved 960,296 of 11,167,045 class 6 returns to class 64. Eavesdrip used a 3 × 3 subdivision with an internal 250 m halo. There were no adjacent source tiles beyond the square, so edge buildings and color samples can be incomplete. The initial run counted 1,218 review and 133 screened parents, 97 deferrals and one rejection. The export covers every modeled parent. These counts do not establish how many physical buildings were missed.

The regular policy initially accepted 1,191 Roofer candidates. After checking the original pieces, 27 retained the Eavesdrip partition. Final geometry came from 1,164 Roofer models, 153 V7 models and 34 tiered models. Eavesdrip validated 1,351 closed parent shells and reassembled 1,705 pieces. The maximum volume difference was under 0.000084 m³.

Two consistency checks stopped the first attempts. The fixes run only when the original comparisons would fail. They keep the selection policy and thresholds unchanged.

- For parent `35a87d6d7c2f0937df86`, snapping a 75,600.866 m³ solid to the 0.0000001 m export grid changed volume by 0.0001004 m³. The raw trial must match its recorded volume and its snapped oriented triangles must have the same digest as the exported shell.
- For parent `08e2bb602b1bb3a13808`, the scorer used the 1,555 points shared by both roof surfaces. The GIS stage used all 1,559. Their mean absolute errors were 0.4975 m and 0.5105 m. The check now verifies return counts and recomputes the shared score when the baseline has missing returns. The output metric still describes the final model.

## Color

The four 10,000 × 10,000 RGB rasters have identical 15 cm grids. The first image (2023) supplies roof imagery and ground. On that image, 757 buildings used their own roof displacement fit and 594 borrowed nearby fits. All four years contribute to wall sampling. Style Y uses inferred windows and floors fitted to LiDAR height. No external wall patches or generated material grain were used in this run.

| Years contributing wall samples | Buildings |
|---|---:|
| 4 | 621 |
| 3 | 428 |
| 2 | 224 |
| 1 | 71 |
| Type default, sometimes tinted by roof | 7 |

A wall estimate was available for 99.5% of modeled parents. This measures coverage. It does not measure agreement with street-level photography. Illumination, lean, adjacent trees and changes between dates can bias the result. The display retained visible mesh triangles on 1,204 buildings and rebuilt 147 as stepped blocks. The GDB retains the original survey solids.

## Runtime

One CPU run on Linux with four workers where supported, Python 3.12, NumPy 2.3.5, SciPy 1.17.0, Shapely 2.2.0, Rasterio 1.5.2, GDAL 3.10.3, Roofer 1.0.0 and Node 24.24.0. Times are elapsed seconds for successful stages. They exclude downloads, JP2 preparation, failed attempts, independent read-back, browser rendering and ZIP packaging. Some tests ran concurrently.

| Stage | Seconds |
|---|---:|
| Filter and stage points | 54.93 |
| Smooth build | 111.29 |
| Volumes and roof lines | 71.11 |
| Prepare Roofer and infill | 18.31 |
| Native Roofer | 237.06 |
| Hybrid finish including checks and grids | 82.04 |
| **Reconstruction** | **574.73** |
| Read geometry | 2.77 |
| Read four orthos and estimate lean | 76.76 |
| Measure color and visibility | 41.20 |
| Tile buildings and generate preview ground | 18.70 |
| OpenFileGDB export and ID check | 13.30 |
| I3S staging and conversion | 21.06 |
| Draco encoding, Khronos validation and decode | 5.87 |
| **Texture and delivery** | **179.65** |

Total active processing was approximately **12 min 34 s**. The texture total uses the internal clock in run.json. Totals use unrounded values.

## Delivery checks

| Output | Bytes before distribution ZIP | Checks |
|---|---:|---|
| 3D Tiles building GLBs | 32,928,236 | 16 simplified overviews and 58 detailed cells, 317,961 detail triangles, one detail node per parent. Includes JPEG and Draco. Before Draco the same GLBs occupied 48,140,984 bytes. |
| tileset.json | 41,702 | 1.1, replacement refinement, mesh and child bounds, local frame, URI and parent coverage |
| Separate ground | 6,755,808 | Downsampled DEM and 2023 image. This preview surface can show ghosts of displaced structures. |
| I3S 1.7 SLPK | 56,658,088 | 74 input and 74 output resources, 74 JPEG atlases, 3D Object metadata, WGS84 ellipsoidal reference and ZIP CRC. Largest converter-reported position rounding was under 0.000014 m. |
| buildings.gdb | 23,704,558 | Esri Z-enabled multipatch schema, EPSG:6348 + 5703 and 1,351 matching parent IDs. All 1,050,674 triangles matched one-to-one with orientation preserved and at most 0.00000549 m difference on any axis. |

The read-back measures serialization changes only. Survey position uncertainty is larger. Khronos validation of all 75 GLBs before and after compression returned **zero errors and zero warnings**. The validator reports informational messages for unsupported extensions. Each Draco result was also reopened with a decoder and checked for mesh count. All 75 Python tests passed.

An additional read-back followed the I3S node hierarchy across two node pages, decoded all 74 JPEG atlases and checked face ranges, finite coordinates, unit normals and texture coordinates. It counted 83,946 overview triangles and 786,511 detail triangles. Cutting repeating facade strips at bay boundaries for the texture atlas increases the triangle count. After re-extracting the distribution archives, the GDB also passed a GDAL multipatch round-trip and the CSV regenerated byte for byte.

ArcGIS Pro desktop was unavailable in the Linux environment. File validation does not establish how a specific release of Pro will display the data. For a desktop review, load the SLPK in a global scene. Separately inspect the GDB Buildings layer with absolute heights in NAVD88 and join the color CSV by PARENT_ID. A scene layer feature represents a cell. A multipatch represents an individual parent.

## Visual checks

The first full-scene test at a 5-pixel screen-space error lost its WebGL context on the software renderer. The viewer now starts farther back, uses 16 pixels and disables multisampling. A second pass in Chromium with SwiftShader and CesiumJS 1.148.1 completed all three views at 1600 × 1000. The checks used the shipped viewer and locally served the same CesiumJS release. Each capture waited for the tileset to report that loading was complete.

| View | Source | Selected building triangles | Failed requests |
|---|---|---:|---:|
| Whole tile | 3D Tiles | 105,142 | 0 |
| Towers | 3D Tiles | 193,244 | 0 |
| Residential | 3D Tiles | 116,273 | 0 |
| Towers | I3S, default lighting | 257,721 | 0 |
| Towers | I3S, daylight | 230,037 | 0 |

The I3S check served node pages, geometries and JPEGs directly from the SLPK through a local SceneServer-compatible route. CesiumJS rendered that layer with the same camera and the separate preview ground. The 3D Tiles geometry was hidden for the I3S capture. Ground is excluded from the counts. The tower view showed similar building placement and window strips, with darker shading on I3S under the default lighting. A second capture used a June midday sun. Simplified roofs appear at a distance and the chosen LOD can vary with the renderer’s cache budget. On the residential blocks, changes between dates and roof displacement leave ghosts in the ground image. Use **Hide ground** to isolate the buildings.

## Replay the Cambridge run

Use an empty working folder. Set `E` to the absolute repository directory and `ROOFER` to the Roofer 1.0.0 CLI installed with its share directory. Install the [texture dependencies](README.md). The following Bash commands fetch the public data. The local LAZ is named kendall for the cache key.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir lidar
url=https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/MA_CentralEastern_2021_B21/MA_CentralEastern_1_2021/LAZ
curl -fL "$url/USGS_LPC_MA_CentralEastern_2021_B21_19TCG327692.laz" -o lidar/kendall.laz
echo '9fc51895fdf905cce56ec3d16be6066341daf7a8356522e870dd5a1f34e557fb  lidar/kendall.laz' | sha256sum -c -
images=https://s3.us-east-1.amazonaws.com/download.massgis.digital.mass.gov/images
for year in 2023 2019 2021 2025; do
    key=coq${year}_15cm_jp2/19TCG270920
    if [ "$year" = 2025 ]; then key=coq2025_jp2/oq25_19TCG270920; fi
    curl -fL "$images/$key.zip" -o "$year.zip"
    unzip -jq "$year.zip" '*.jp2' -d "$year"
    gdal_translate -b 1 -b 2 -b 3 -co TILED=YES "$year/"*.jp2 "$year.tif"
done
sha256sum -c - <<'CHECKSUMS'
bc87b32b569efc77df68e0e9f79c6cb89392fbaebeb73fad50e1a27acc6c49c2  2019.zip
5857add32e028e23a2f6c918f4a14d9e393e537d5c996295f3544d8d3c7cd960  2021.zip
3d68e77205fbf298057dcf08ba82398accee5a9ea44777f65ac924199911e981  2023.zip
a8331207c42907c3155df2fc493fa76735ec3cd2c425e5c44eb5bbdb7f3bfdec  2025.zip
CHECKSUMS

bounds=(327000 4692000 328500 4693500)
python "$E/wall_filter.py" lidar filtered
python "$E/build.py" stage filtered/kendall.laz --cache cache --epsg 6348 --bounds "${bounds[@]}" --workers 1
python "$E/build.py" run --cache cache --tiles kendall --out pilot7 --grid 3 --workers 4 --halo 250 --smooth
python "$E/volumes.py" pilot7 --cache cache --out smooth7 --smooth --workers 4
python "$E/roof_lines.py" smooth7
python "$E/roofer_trial.py" prepare inputs pilot7
python "$E/roofer_infill.py" inputs cache smooth7 filtered/kendall.laz proxies.las
python "$E/roofer_pair.py" inputs "$ROOFER" nativePair filtered/kendall.laz proxies.las --jobs 4 --serial
python "$E/hybrid_finish.py" cache inputs smooth7 nativePair/first result "${bounds[@]}" --workers 4 --policy regular
W=$PWD
cd "$E"
python -m texture "$W/result" "$W"/{2023,2019,2021,2025}.tif --roofs "$W/inputs/roofs.shp" --out "$W/Kendall" --workers 4 --geoid -28.4 --gdb --slpk --ground
python -m texture.check "$W/result" "$W/Kendall"
python -m texture.table "$W/Kendall/facades.json" "$W/Kendall/facades.csv"
```

For the independent multipatch comparison, use Python with GDAL bindings, NumPy and SciPy.

```bash
python texture/check_gdb.py "$W/result/buildings/parents.shp" "$W/Kendall/buildings.gdb"
```
