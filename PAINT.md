# Colored buildings and 3D tile exports (paint/)

`paint/run_paint.py` takes a finished eavesdrip tile (`result/buildings/parents.shp` from hybrid_finish.py and the
roofprints in `inputs/roofs.shp`), colors it from the MassGIS 15 cm orthos, and writes it out for CesiumJS and
ArcGIS Pro. Everything here is open source; nothing needs an Esri license except opening the results in ArcGIS.

## What the coloring does

- **Roofs:** the 2023 ortho, shifted per building to undo relief displacement (tall roofs lean away from the
  photo centre). The lean is measured per building and per ortho year by matching the building's roof edges to
  image edges; low or weakly matched buildings borrow the lean of their neighbours.
- **Walls:** orthos see walls at a steep angle, so real wall pixels smear. Instead the walls are drawn: wall color
  measured from the wall pixels that lean toward the camera and are not hidden, over the 2019, 2021, 2023 and
  2025 orthos (trees and deep shadow left out), a window grid with one row per floor (about 3.9 m for offices,
  2.9 m for houses) and bays that fit each wall face exactly. Sunlit and shaded faces get the measured ratio.
- **Grain:** an optional AI-made material texture (brick, clapboard, vinyl, concrete, stone, metal; Stable
  Diffusion 1.5 swatches in `paint/swatches/`) only changes brightness. `--grain houses` (default) uses it on
  houses and keeps offices plain, `--grain all` on every building, `--grain none` nowhere.
- **Geometry:** Roofer buildings keep their mesh. Other flat-roofed eavesdrip meshes, whose roof edges are spiky,
  are rebuilt as clean blocks cut to the roofprint (LoD 1.3). Pitched non-Roofer roofs keep their mesh.

## Run it

~~~bash
pip install -r requirements.txt -r paint/requirements.txt
# orthos for the tile plus a 60 m halo (about 2 GB of downloads per year for one 1.5 km tile)
python paint/fetch_orthos.py orthos/19TCG270920 327000 4692000 328500 4693500 --epsg 6348
python paint/run_paint.py result_dir painted/19TCG270920 327000 4692000 328500 4693500 \
    --epsg 6348 --orthos orthos/19TCG270920 --workers 4
~~~

`run_paint.py --fetch DIR` downloads the orthos first. `--from-pkl` with a file saved by `--keep` re-runs only
the exports. The SLPK step runs the loaders.gl converter with `npx` (Node 18 or newer); set
`TILE_CONVERTER` to a locally installed `tile-converter` command instead, or pass `--slpk no`.

## Outputs

| File | Opens in | Notes |
|---|---|---|
| `3dtiles/tileset.json` + `tiles/*.b3dm` | CesiumJS, ArcGIS Pro 3.x (Add Data) | 3D Tiles 1.0, one b3dm per 250 m cell, textured, unlit, per-building attributes |
| `3dtiles/index.html` | a browser | CesiumJS viewer for the folder; serve it over http (`python -m http.server`) |
| `<name>.3tz` | ArcGIS Pro 3.x, Cesium tools | the same tiles as one archive file |
| `<name>.slpk` | ArcGIS Pro, ArcGIS Online / Enterprise | I3S 3D object scene layer package made by @loaders.gl/tile-converter, from a copy of the tiles with one mesh and one texture atlas per cell (the converter takes at most 1,000 meshes) |
| `multipatch/<name>_painted.shp` and `.gdb` | ArcGIS Pro, QGIS | MultiPatch per building, colors as attributes (WALL_HEX, ROOF_HEX, GLASS_HEX and their R, G, B); no textures |
| `arcgis_glb/*.glb` + `placement.shp` | Blender, other glTF tools | textured models per cell in projected metres around the tile centre (y up); the point gives that centre |
| `strips/*.jpg` | image viewer | the facade strip drawn for each building |
| `report.json`, `paint.log` | | counts, lean per year, geoid used, timings |

Building attributes in the tiles: `parent_id` (the eavesdrip PARENT_ID), `type` (house or office), `geometry`
(mesh or blocks), `source`, `floors`, `eave_m`, `height_m`, `wall_rgb`, `roof_rgb`, `material`.

ArcGIS Pro reads 3D Tiles 1.0 with b3dm content (local `tileset.json` or `.3tz` through Add Data), but not
i3dm, pnts, implicit tiling or multiple contents, so the export keeps to plain 1.0 b3dm
([Esri: work with 3D tiles layers](https://pro.arcgis.com/en/pro-app/3.6/help/mapping/layer-properties/work-with-3d-tiles-layers.htm)).

## Heights

The b3dm positions are earth-centred (3D Tiles), so heights are ellipsoidal: NAVD88 height plus the geoid height
N. `georef.py` asks PROJ for the NAVD88 to ellipsoid shift with network grids enabled; where the grid cannot be
fetched it falls back to N = -28.5 m (eastern Massachusetts; pass `--geoid-n` for elsewhere) and says so in
`report.json`. The CesiumJS viewer lifts the buildings by -N so they sit on its plain ellipsoid globe. The
MultiPatch and GLB outputs keep NAVD88 metres.

Check this first in ArcGIS Pro: Esri's page says a 3D tiles layer with no vertical coordinate system has its
z-values treated as gravity related, and a WGS84 scene draws Terrain 3D on the EGM96 geoid. If the buildings sit
about 28 m below the ground there, set the layer's elevation offset to the negative of N (+28.5 m here), or use
the SLPK, which declares its heights as ellipsoidal.

## Whole-tile test (19TCG270920, Cambridge, 1.5 km)

Run on Dec 17 2026 from a fresh eavesdrip run of the tile (1,479 buildings out of hybrid_finish.py), with the
2019, 2021, 2023 and 2025 orthos, on a 4-core cloud machine:

- 1,476 buildings colored (3 have their centre outside the tile): 1,165 houses and 311 offices; 1,305 keep their
  mesh and 171 flat non-Roofer roofs were rebuilt as blocks. 360,221 triangles in 36 cells of 250 m.
- Coloring took about 2 minutes with 4 workers, the exports about 40 seconds (most of it the SLPK).
- Sizes: 3D Tiles 57 MB, `.3tz` 57 MB, SLPK 84 MB, MultiPatch shapefile and `.gdb` 44 MB, GLBs 51 MB.
- The sunlit wall direction came out south in all four years, with sunlit walls 2 to 17% brighter than shaded ones.

Two things to know from the run:

- hybrid_gis.py stopped the whole tile twice on a single building: an open tier solid from `flatten()` that is
  not inside the `try` (BID 5b66c0e6049c7ae1fd99), and the strict "roof scores inconsistent with current survey"
  check on a Roofer building (8e07bd009e4e82f0a0e7; a third, a02de3b26d61ef42a11e, hit "stale geometry"). For
  the test these three were written as their V7 model through a wrapper outside the repository; the branch does
  not change hybrid_gis.py.
- Office towers come out pale with a busy window grid where the walls are eavesdrip meshes rather than blocks.

## Checks done

- On the whole tile, the 3D Tiles folder and the `.3tz` pass the open 3d-tiles-validator with 0 errors and 0
  warnings (36 infos: textures that are not powers of two). The 36 GLB files pass the Khronos glTF validator with
  0 errors and 0 warnings.
- The SLPK opens as an I3S 3DObject layer in WGS84 with ellipsoidal heights and the building attributes as fields.
- The `.gdb` reads back with GDAL as a 3D TIN layer (how GDAL reports a MultiPatch feature class).
- Preview pictures were rendered from the GLBs over the 2023 ortho with a small CPU renderer.
- Not yet opened in ArcGIS Pro or a real browser: Pro display of the tiles, `.3tz`, SLPK and the `.gdb` is
  untested.
