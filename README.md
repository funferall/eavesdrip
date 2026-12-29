# Eavesdrip

3-D buildings for Massachusetts from public LiDAR. Eavesdrip turns USGS 3DEP point clouds into closed
building solids with smoothed roofs and fixes the worst buildings with free rules. It then paints walls and
roofs from MassGIS aerial photos and places everything at true height (NAVD88 / GEOID18). It delivers
Cesium 3D Tiles, an ArcGIS scene layer package (SLPK), a file geodatabase and CityJSON.

![Kendall Square, Cambridge: eavesdrip buildings painted from MassGIS orthos, on the streamed 2025 imagery](docs/img/kendall.jpg)

*Cambridge, all 24 LiDAR tiles: 36,598 buildings, 99.5% with wall colour measured from the photos.*

## How it works

```mermaid
flowchart LR
    L[USGS 3DEP LiDAR<br>LAZ tiles] --> B
    subgraph city/
    B[1. Build<br>run_city.py] --> S[2. Spot fixes<br>spotfix_city.py] --> M[3. Merge<br>merge_city.py] --> P[4. Paint and place<br>paint_city.py]
    end
    R[MassGIS roofprints<br>and parcels] --> S
    O[MassGIS 15 cm orthos<br>2019–2025] --> S
    O --> P
    G[GEOID18 grid] --> P
    P --> D[3D Tiles · SLPK · GDB<br>CityJSON · GeoPackage]
```

Each step works tile by tile (1.5 km USGS tiles), skips tiles that are already done, and can be
restarted after a crash.

### 1. Build solids from the LiDAR

`city/run_city.py` runs the reconstruction on every tile. A tile's neighbours are loaded too, so
buildings that cross a tile edge come out whole. Building returns (class 6) are traced into outlines.
Roofer and eavesdrip's own fitter build the roofs, and the roofs are smoothed into planes where the
LiDAR allows (`--flat`). No roofprints or parcels are used here, only the points.

![Roof regularization in the Northampton pilot: a noisy triangle mesh becomes a few clean planes](docs/Northampton-Roof-Details.png)

### 2. Fix the worst buildings (free, no API)

`city/spotfix_city.py` scores every building against the LiDAR and flags four kinds of problem. It
rebuilds each flagged building and keeps the fix only when the measurements say it is better.

![Three spot fixes: a tall building rebuilt as flat tiers, row houses split apart, a missed building added](docs/img/spot-fixes.jpg)

| Problem | Fix | Kept when |
|---|---|---|
| Roof far from the LiDAR (towers, flat blocks) | rebuild as flat height tiers | roof error falls by 20% and 0.25 m; never on sloped roofs |
| Sloped roof more than 0.5 m off the LiDAR | fit a shed, gable, hip, mansard or gambrel to each wing | same rule as flat tiers: roof error falls by 20% and 0.25 m |
| Row houses merged into one solid | split at MassGIS roofprint lines | every piece at least 15 m², roof error not worse |
| Building the run missed | build it from its roofprint and the LiDAR | it stands 2.5 m tall on 70% of the roofprint, it is not trees in the 2025 near-infrared, and the fit is within 1 m |

The missed roofprints the rules turn down go to a `qa_missed` layer for a person to check in GIS:
about 6 per tile in Cambridge. Earlier runs paid AI agents to make these calls. On Cambridge the rules
agreed with them on 90% of 662 buildings, at no cost and in about 2 minutes per tile, so the agents are
gone. `city/spotfix_review.py` rebuilds the comparison page; the method is in
[the spot-fix skill](.claude/skills/building-spotfix/SKILL.md).

### 3. Merge

`city/merge_city.py` applies the accepted fixes. It writes `owners/<tile>/final.city.json` (CityJSON 2.0)
and one city-wide GeoPackage, `final/cambridge_buildings.gpkg`. Every building there carries its fix,
roof error and height, and the `qa_missed` layer sits alongside.

### 4. Paint and place

`city/paint_city.py` measures wall and roof colours from four years of MassGIS 15 cm orthos (2019–2025).
It sets heights with the GEOID18 grid and fits each foundation to the ground model. Then it writes the
delivery files for each tile. The ground is a light mesh, and the viewers drape the MassGIS 2025 imagery
service on it, streamed at full resolution.

![A residential block: painted walls and roofs on the streamed 2025 imagery](docs/img/houses.jpg)

![The whole Cambridge run in the city viewer](docs/img/cambridge.jpg)

## Set up (Windows)

1. Create the conda environment: `conda env create -f environment.yml`, then `conda activate eavesdrip`.
2. Install [Roofer 1.0](https://github.com/3DBAG/roofer/releases) and point `ROOFER_EXE` at `roofer.exe`.
3. Install Node 20 or later, then run `npm install --prefix texture`.
4. Download the GEOID18 grid [us_noaa_g2018u0.tif](https://cdn.proj.org/us_noaa_g2018u0.tif) into the repository folder.
5. Put the LAZ tiles in `lidar/<area>/`. Put the MassGIS structures (roofprints) and the L3 parcels for the
   town in `massgis/`. The orthos are downloaded automatically.

Check the setup with `python -m unittest discover -v`.

## Run a city

Run the steps one after another; on a 16 GB machine they run out of memory if they overlap.

```powershell
$env:ROOFER_EXE = "C:\...\roofer-1.0.0\bin\roofer.exe"
python city/run_city.py --policy regular --flat --workers 1 --jobs 2   # 1. build      ~15-25 min a tile
python city/spotfix_city.py                                            # 2. spot fixes  ~2 min a tile
python city/merge_city.py                                              # 3. merge
python city/paint_city.py --workers 2                                  # 4. paint       ~5 min a tile
python -m http.server 8000 --directory runs/city --bind 127.0.0.1
```

Then open http://127.0.0.1:8000/paint/viewer.html. Results are in `runs/city/`:

| Path | What |
|---|---|
| `paint/<tile>/delivery/` | 3D Tiles (`tileset.json`, ground `ground.json`), SLPK, file geodatabase, a viewer for the tile |
| `owners/<tile>/final.city.json` | CityJSON 2.0 solids with spot fixes applied |
| `final/cambridge_buildings.gpkg` | footprints, heights, roof error and fix of every building; `qa_missed` layer |
| `spotfix/<tile>/ledger.csv` | every spot-fix decision with its measurements |

## Publish one URL for QGIS, ArcGIS Pro and Cesium

```
python city/publish_state.py runs/state --url https://BUCKET.s3.amazonaws.com/3d   # every finished tile under runs/city
python city/publish_state.py runs/state --root runs/z18 --root runs/z19   # combine runs and UTM zones
```

This writes one streamable set, which works like a VRT. A client reads the small top `tileset.json`, then
opens a block or tile's own file only when the user zooms toward it. Each tile switches from a coarse
overview to the full detail meshes by distance. Cambridge (24 tiles, 36,598 buildings) is 0.8 GB and takes
about 4 minutes.

| File | Use it in |
|---|---|
| `tileset.json` | 3D buildings: QGIS (Layer → Add Layer → Cesium 3D Tiles, from a URL); ArcGIS Pro 3.2+ (Add Data From Path, layer type 3D Object, in a local or global scene); Cesium |
| `buildings.lyrx` | With `--url`: an ArcGIS Pro layer file for `tileset.json` with the 3D Object type already set (arcpy 3.2 cannot add a tileset any other way) |
| `footprints.fgb` | Footprints with heights; QGIS and GDAL stream it from the URL (`/vsicurl/https://…/footprints.fgb`) |
| `footprints.gpkg` | The same footprints, to download (ArcGIS Pro, QGIS) |
| `ground/tileset.json` | Ground mesh for Cesium, to drape the 2025 imagery on |
| `index.html` | Cesium viewer of the whole set |

Put it on S3 with the `aws s3 sync` commands in the script's docstring. The bucket needs CORS (GET from
any origin) for web viewers.

| QGIS 4.4 3D view, streaming from the URL | Cesium (`index.html`) | ArcGIS Pro 3.2 local scene, with footprints |
|---|---|---|
| ![QGIS](docs/img/stream-qgis.jpg) | ![Cesium](docs/img/stream-cesium.jpg) | ![ArcGIS Pro](docs/img/stream-arcgis.jpg) |

## Before running the whole state

Cambridge is 24 tiles; Massachusetts is about 12,000. Some things are still wired for the Cambridge run:

* **UTM zone 19 (EPSG:6348)** is hard-coded in `paint_city.py` and `merge_city.py`. Western Massachusetts is
  zone 18 (EPSG:6347) and needs its own run.
* `run_city.py` reads `lidar/cambridge_nowalls` and only the `MA_CentralEastern_2021` tile names.
* `spotfix_city.py` reads the Cambridge roofprint and parcel files.
* Time: about 25–40 minutes a tile on one 16 GB machine, so split the state across machines by LiDAR project.

## More detail

| Document | Covers |
|---|---|
| [CITY.md](CITY.md) | The Cambridge run: settings, timings, memory, lessons |
| [texture/README.md](texture/README.md) | Painting, placement, 3D Tiles, SLPK and ArcGIS Pro delivery |
| [REGULAR.md](REGULAR.md) · [FLAT.md](FLAT.md) | The roof policy and the planar `--flat` option |
| [SLOPES.md](SLOPES.md) | Fitted sloped roofs as a spot fix, and how they were tested |
| [CAMBRIDGE_WALLS.md](CAMBRIDGE_WALLS.md) | Removing wall returns from class 6 before a run |
| [REFERENCE.md](REFERENCE.md) | Single-tile and batch commands, the reconstruction method, output fields |
| [START.md](START.md), [PILOT5.md](PILOT5.md)–[PILOT7.md](PILOT7.md), [VALIDATION.md](VALIDATION.md) | Earlier pilots and their results |

USGS 3DEP and MassGIS data are public. These are experimental models, not official MassGIS or USGS products.

The sloped-roof fitter is adapted from [Open Cambridge](https://github.com/burhanazeem/open-cambridge) (MIT);
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
