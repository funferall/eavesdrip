# Measured facades and 3D delivery

Run from the Eavesdrip root after `hybrid_finish.py`. This optional stage reads the result and leaves the survey files unchanged. It needs Python 3.11+, GDAL 3.10+ command-line tools for the geodatabase, and Node 22+ for Draco, Khronos validation and loaders.gl. Install the extra packages in the Eavesdrip environment.

```sh
python -m pip install -r texture/requirements.txt
npm install --prefix texture
python -m unittest -v test_texture test_placement
```

See the [Cambridge whole-tile test and replay instructions](KENDALL.md) for data URLs, timings and validation limits.

## Cambridge example

```sh
curl -fLO https://cdn.proj.org/us_noaa_g2018u0.tif
python -m texture result 2023.tif 2019.tif 2021.tif 2025.tif --out delivery --geoid-grid us_noaa_g2018u0.tif --epoch 2010.0 --cell 200 --workers 4 --gdb --slpk --ground
python -m texture.check result delivery
python -m http.server 8000 --directory delivery --bind 127.0.0.1
```

Open [the local Cesium viewer](http://127.0.0.1:8000/viewer.html). It loads CesiumJS from jsDelivr and serves the buildings and optional ground locally. No ion token is needed. Drag to pan, use the wheel to zoom, and hold Ctrl while dragging to orbit. Use **Full tile** to reset.

- Supply a fresh output directory. Provide one or more aligned, north-up, square-pixel, 8-bit RGB rasters in the same projected metre CRS as the parent meshes. Use a distinct file stem for each vintage. The first raster supplies roof and preview imagery. All contribute wall measurements. For JPEG2000 distributions, extract the JP2s and run `gdal_translate -b 1 -b 2 -b 3 -co TILED=YES tile.jp2 2023.tif` for each year, changing the output name.
- The default roofprint is `result/buildings/plans.shp`. Pass `--roofs inputs/roofs.shp` to use the Roofer input instead. IDs must match the parent layer. Prefer imagery with a halo when buildings extend beyond the core.
- For NAD83(2011) and NAVD88, use `--geoid-grid` with the pinned NOAA GEOID18 grid. The global Cartesian transformation defaults to coordinate epoch 2010.0. Use `--epoch` if your global reference requires a different epoch. The geodatabase retains the original projected coordinates and NAVD88 heights.
- In grid mode, the exporter fits the base perimeter to `result/grids/dem.tif`. Use `--max-shift` to change the 1.5 m safety limit or `--keep-base` to skip fitting. Examine `contact.json` for exceptions. See [Placement and QA](PLACEMENT.md) for controls and limitations. The explicit legacy `--geoid -28.4` option reproduces the earlier approximate frame and skips fitting.
- The default style is `measured` (Y). For Z, add `--style measured_ai --swatches DIR` with the handoff's brick, stone, concrete, clapboard and vinyl JPEGs. Only brightness comes from these synthetic swatches. No model download or inference is required. To blend in real rectified 15 cm wall crops, supply `--patches DIR` containing the handoff's patches.json and PNGs indexed by parent ID.
- Use `--compression jpeg` for a Python-only tileset with compressed images and uncompressed geometry. Add `--validate` to run the Node validator in this mode. The default uses JPEG and Draco, validates each GLB before and after compression and reopens it through the Draco decoder. The Khronos validator alone does not decode the compressed stream.
- `--ground` adds a separate DEM preview draped with the primary ortho for the viewer. In fitting mode the preview preserves DEM resolution along tested boundaries and uses a coarser mesh elsewhere. Only the preview fills DEM voids from the nearest valid sample. Expect image ghosts around leaning towers and temporal differences. This preview surface is excluded from the building tiles and scene layer.

For an optional ArcGIS table join, run `python -m texture.table delivery/facades.json delivery/facades.csv`. Join the CSV to Buildings on `PARENT_ID` for wall RGB, color source, representative roof RGB, estimated floor count and cell filename. The color fields describe the display model. The CSV leaves the closed multipatch geometry unchanged.

For an independent geometry check with the GDAL Python bindings, run `python texture/check_gdb.py result/buildings/parents.shp delivery/buildings.gdb`. This compares every oriented triangle by building, allowing cyclic vertex rotations and 0.00001 m per coordinate for geodatabase quantization.

## What is measured

For each vintage, fit horizontal roof displacement per metre of height to oriented image gradients along the wall tops. Keep estimates on buildings at least 8 m high with a score gain of 1.5 or more. Other buildings borrow nearby reliable estimates within 250 m or use zero. Project roof and wall samples into a depth buffer to reject occlusion. Aggregate visible wall pixels by direction, estimate a sun/shade correction across buildings, then take the median over available years. Weak coverage can leave a type default or roof-tinted default. See `facades.json` for the source, display geometry, estimated eave height, colors, layout and detail tile of each parent.

The windows, materials, use classes and floor counts are illustrative. Houses use fixed 3.2 m and 2.9 m storeys, a 3 m nominal bay and at most four rows. Offices fit storeys to the eave. Roofer and pitched meshes retain their visible triangles. For flat V7 meshes the display uses stepped, extruded roof levels from 0.5 m sampling. This can remove small rooftop features. Use the original closed shells for measurements.

## Outputs

| File | Use |
|---|---|
| `tileset.json` and GLBs | 3D Tiles 1.1. Each building belongs to one detail cell. Four adjacent cells share a simplified overview with replacement refinement. Bounds enclose the actual meshes even across grid lines. Each detailed glTF node carries its parent ID. |
| `buildings.gdb` with `--gdb` | One Z-enabled Buildings multipatch per original parent, including the floor and original attributes. When fitting is enabled, `Buildings_Fitted` contains a second copy with adjusted foundations or the original on review. Both layers are untextured. The exporter checks the Esri layer definition and matches non-null IDs on read-back. |
| `buildings.slpk` with `--slpk` | Textured I3S 3D Object layer. Wall strips are cut at bay boundaries and packed with roofs into one clamped atlas per cell. The converter generates normals and uses gzip-packed geometry. Its optional lossless I3S Draco pass rejected some real Cambridge triangles, so it is disabled for the SLPK. Scene lighting can differ from the unlit, directionally shaded web rendering. Scene features are grouped by cell. For individual buildings use the geodatabase. |
| `contact.json` | Per-parent fit and review reason for the closed solid and each display level. Summary maxima cover fitted buildings only. |
| `run.json`, `lean_*.json`, `facades.json` | Stage times, byte counts, fitted tilts and measurement provenance. Validation and conversion reports accompany the relevant options. |

In ArcGIS Pro add the SLPK to a global scene. Add either Buildings or Buildings_Fitted to a scene with the matching vertical reference and use absolute heights. Compare layers separately to avoid overlapping geometry. The [3D Tiles layer](https://pro.arcgis.com/en/pro-app/latest/help/mapping/layer-properties/work-with-3d-tiles-layers.htm) is another display option. Check the target release with the actual data.

Work one owner tile at a time. The pipeline holds the RGB vintages and visibility grids in memory. [Loaders.gl](https://loaders.gl/docs/modules/tile-converter/cli-reference/tile-converter-v5) limits a single conversion to 1,000 meshes and 256 MiB input. The SLPK stage uses a temporary hierarchy before Draco compression. Split larger surveys upstream.

## Optional ArcGIS Pro review

The open-source export does not need ArcPy. For a separate desktop check, the following command targets ArcGIS Pro's Python Command Prompt. Provide a local blank project, the scene package, the extracted geodatabase and a new output directory.

```bat
python texture\pro_review.py C:\Maps\Blank.aprx C:\Delivery\Kendall.slpk C:\Delivery\buildings.gdb C:\Delivery\ProReview
```

This helper checks the multipatch schema, geometries and IDs, creates two in-memory global scenes and requests overview and detail PNGs for each. The project is never saved. It derives both camera positions from the package. Inspect the images for blank layers, terrain overlap, vertical offsets and texture placement. File creation alone cannot confirm visual correctness.

The camera calculation was exercised on the Cambridge package. The ArcPy portion has not been run. It follows Esri's [project](https://pro.arcgis.com/en/pro-app/latest/arcpy/mapping/arcgisproject-class.htm), [map frame](https://pro.arcgis.com/en/pro-app/latest/arcpy/mapping/mapframe-class.htm) and [camera](https://pro.arcgis.com/en/pro-app/latest/arcpy/mapping/camera-class.htm) APIs.
