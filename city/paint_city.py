"""Paint and place every finished Cambridge owner: measured facades, GEOID18 heights, DEM-fitted foundations.

For every owner with DONE (after merge_city.py, so spot fixes are included):

1. bridge   owners/<tile>/final.city.json (or distribution/parents.city.json) -> paint/<tile>/result/,
            the hybrid_finish.py layout texture/ reads: buildings/parents.shp (triangle-fan multipatch),
            buildings/plans.shp, buildings/survey.wkt (EPSG:6348+5703) and grids/dem.tif. Spot-fix pieces get
            their own footprint (union of their triangles) and PLAN_M2. The DEM is this owner's DEM mosaicked
            with its finished neighbours' (same 0.5 m grid), so buildings overhanging the tile edge can be fitted.
2. orthos   MassGIS 15 cm orthos, one GeoTIFF per year, cut from the native EPSG:6348 JP2 tiles on their own
            pixel grid (no resampling, no reprojection). Downloads are kept in paint/_downloads for neighbours.
3. texture  python -m texture ... --geoid-grid us_noaa_g2018u0.tif --epoch 2010.0 --gdb --slpk --ground
4. check    python -m texture.check

Then paint/index.json and paint/viewer.html show every painted owner together in Cesium.

usage: python city/paint_city.py [--only TILE ...] [--workers 2] [--years 2025 2023 2021 2019]
Serve with: python -m http.server 8000 --directory runs/city --bind 127.0.0.1, open /paint/viewer.html
"""

import argparse, json, os, shutil, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path

import numpy as np
import shapefile
import shapely as sh
from osgeo import gdal, ogr
from pyproj import CRS

E = Path(__file__).resolve().parents[1]  # repository root
CITY = E / "runs" / "city"
GEOID = E / "us_noaa_g2018u0.tif"
PY = sys.executable
gdal.UseExceptions()
ogr.UseExceptions()

# MassGIS publishes its statewide 15 cm orthos as 1.5 km USNG tiles, one zip per tile and year
# (fetch scheme from paint/fetch_orthos.py on the paint-3d-tiles branch). All are EPSG:6348.
S3 = "https://s3.us-east-1.amazonaws.com/download.massgis.digital.mass.gov/images"
YEARS = {"2019": "coq2019_15cm_jp2/", "2021": "coq2021_15cm_jp2/", "2023": "coq2023_15cm_jp2/",
         "2025": "coq2025_jp2/oq25_"}
TILE, RES, HALO, ZONE = 1500.0, 0.15, 60.0, 19
ROWS = "ABCDEFGHJKLMNPQRSTUV"
COLS = ["ABCDEFGH", "JKLMNPQR", "STUVWXYZ"]
SHORT = {"SPOTFIX_PIECE": "SF_PIECE", "SPOTFIX_MAE_BEFORE": "SF_MAE_B", "SPOTFIX_MAE_AFTER": "SF_MAE_A"}


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(CITY / "paint.log", "a") as f:
        f.write(line + "\n")


def usng_tile(e, n, zone=ZONE):
    """USNG name of the 1.5 km tile whose south-west corner is (e, n), UTM zone 19 band T."""
    col = COLS[(zone - 1) % 3][int(e // 100000) - 1]
    row = ROWS[(int(n // 100000) + (5 if zone % 2 == 0 else 0)) % 20]
    return f"{zone}T{col}{row}{int(e % 100000) // 100:03d}{int(n % 100000) // 100:03d}"


def clean_env():
    """Roofer's Geoflow\\bin ships older geotiff/proj DLLs that break rasterio; texture/ never needs it."""
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join(p for p in env["PATH"].split(os.pathsep) if "geoflow" not in p.lower())
    return env


# ---------------------------------------------------------------- 1. bridge


def solids(cj):
    """PARENT_ID -> (attributes, (n, 3, 3) outward triangles) from an eavesdrip CityJSON."""
    V = np.asarray(cj["vertices"], np.float64) * cj["transform"]["scale"] + cj["transform"]["translate"]
    out = {}
    for key, o in cj["CityObjects"].items():
        tris = []
        for g in o["geometry"]:
            if g["type"] != "Solid":
                raise ValueError(f"{key}: expected Solid geometry, got {g['type']}")
            for shell in g["boundaries"]:
                for face in shell:
                    if len(face) != 1 or len(face[0]) != 3:
                        raise ValueError(f"{key}: expected triangles without holes")
                    tris.append(face[0])
        t = V[np.asarray(tris)]
        vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6
        if vol < 0:  # inward shells (e.g. a spot-fix OBJ) -> outward
            t = t[:, ::-1]
        out[o["attributes"].get("PARENT_ID") or key] = (o["attributes"], t)
    return out


def footprint(t):
    """Union of the triangles' plan projections, for pieces that have no eavesdrip plan."""
    xy = t[:, :, :2]
    area = np.abs(np.cross(xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0])) / 2
    polys = sh.polygons(xy[area > 1e-6])
    g = sh.make_valid(sh.union_all(polys, grid_size=1e-4))
    parts = [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 0.01]
    return sh.MultiPolygon(parts) if len(parts) > 1 else parts[0]


def field_spec(rows):
    spec = {}
    for at in rows:
        for k, v in at.items():
            if v is None:
                spec.setdefault(k, None)
            elif isinstance(v, bool) or isinstance(v, str):
                spec[k] = "C"
            elif isinstance(v, int) and spec.get(k) in (None, "N"):
                spec[k] = "N"
            elif isinstance(v, (int, float)) and spec.get(k) != "C":
                spec[k] = "F"
    return [(k, t or "C") for k, t in spec.items()]


def write_layer(path, fields, records, shapes, prj):
    w = shapefile.Writer(str(path), shapeType=shapefile.MULTIPATCH if shapes[0][0] == "mp" else shapefile.POLYGON)
    for k, t in fields:
        name = SHORT.get(k, k)[:10]
        if t == "C":
            w.field(name, "C", size=254)
        elif t == "N":
            w.field(name, "N", size=18, decimal=0)
        else:
            w.field(name, "F", size=19, decimal=8)
    for at, (kind, geom) in zip(records, shapes):
        w.record(*[at.get(k) if t != "C" or at.get(k) is None else str(at.get(k))[:254] for k, t in fields])
        if kind == "mp":
            w.multipatch([tri.tolist() for tri in geom], partTypes=[shapefile.TRIANGLE_FAN] * len(geom))
        else:
            w.shape(geom.__geo_interface__)
    w.close()
    path.with_suffix(".prj").write_text(prj)


def dem_mosaic(owner, owners, dst, box):
    """This owner's DEM plus the finished owners' DEMs that touch box, on the shared 0.5 m grid."""
    dems = []
    for o in sorted(owners.iterdir()):
        d = o / "grids" / "dem.tif"
        if not d.exists() or not (o / "DONE").exists():
            continue
        x0, y0, x1, y1 = json.loads((o / "grids" / "grid.json").read_text())["bounds"]
        if x0 < box[2] and x1 > box[0] and y0 < box[3] and y1 > box[1]:
            dems.append(str(d))
    vrt = str(dst.with_suffix(".vrt"))
    gdal.BuildVRT(vrt, dems)
    # Clip on the 0.5 m grid of the owner's DEM; no resampling.
    gdal.Translate(str(dst), vrt, projWin=[np.floor(box[0] / 0.5) * 0.5, np.ceil(box[3] / 0.5) * 0.5,
                                           np.ceil(box[2] / 0.5) * 0.5, np.floor(box[1] / 0.5) * 0.5],
                   creationOptions=["TILED=YES", "COMPRESS=DEFLATE"])
    Path(vrt).unlink()
    return len(dems)


def bridge(O, owners, R):
    src = O / "final.city.json"
    if not src.exists():
        src = O / "distribution" / "parents.city.json"
    cj = json.loads(src.read_text())
    S = solids(cj)
    plans = {}
    pds = ogr.Open(str(O / "distribution" / "plans.gpkg"))
    for f in pds.GetLayerByName("buildings"):
        plans[f.GetField("PARENT_ID")] = sh.from_wkb(bytes(f.GetGeometryRef().ExportToIsoWkb()))
    pds = None
    records, meshes, prints = [], [], []
    own_plan = 0
    for pid, (at, t) in S.items():
        # texture/ keys footprints by BID; split pieces inherit their parent's BID, so use the piece's own id
        # (eavesdrip parents already have BID == PARENT_ID; a piece's parent is its id without "-pN").
        at = dict(at, PARENT_ID=pid, BID=pid)
        p = plans.get(pid) if not at.get("SPOTFIX") else None
        if p is None or not p.is_valid or p.area <= 0:
            p = footprint(t)
            at["PLAN_M2"] = round(p.area, 4)
            own_plan += 1
        records.append(at)
        meshes.append(("mp", t))
        prints.append(("pg", sh.orient_polygons(p)))
    fields = field_spec(records)
    B, G = R / "buildings", R / "grids"
    B.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    prj = CRS.from_epsg(6348).to_wkt()
    write_layer(B / "parents.shp", fields, records, meshes, prj)
    write_layer(B / "plans.shp", fields, records, prints, prj)
    (B / "survey.wkt").write_text(CRS("EPSG:6348+5703").to_wkt())
    allv = np.concatenate([t.reshape(-1, 3) for _, t in meshes])
    box = [*(allv[:, :2].min(0) - 10), *(allv[:, :2].max(0) + 10)]
    n = dem_mosaic(O, owners, G / "dem.tif", box)
    return dict(source=src.name, buildings=len(records), own_footprints=own_plan, dems=n,
                box=[round(float(b), 2) for b in box])


# ---------------------------------------------------------------- 2. orthos


def fetch(year, tile, dl):
    d = dl / year / tile
    j = sorted(d.glob("*.jp2"))
    if j:
        return j[0]
    if (d / "MISSING").exists():
        return None
    d.mkdir(parents=True, exist_ok=True)
    z = d / "t.zip"
    try:
        urllib.request.urlretrieve(f"{S3}/{YEARS[year]}{tile}.zip", z)
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            (d / "MISSING").write_text(str(e.code))
            return None
        raise
    with zipfile.ZipFile(z) as f:
        for m in f.namelist():
            if m.lower().endswith(".jp2"):
                (d / Path(m).name).write_bytes(f.read(m))
    z.unlink()
    j = sorted(d.glob("*.jp2"))
    return j[0] if j else None


def orthos(box, years, dl, out):
    b = [box[0] - HALO, box[1] - HALO, box[2] + HALO, box[3] + HALO]
    b = [np.floor(b[0] / RES) * RES, np.floor(b[1] / RES) * RES, np.ceil(b[2] / RES) * RES, np.ceil(b[3] / RES) * RES]
    tiles = [usng_tile(e, n) for e in np.arange(np.floor(b[0] / TILE) * TILE, b[2], TILE)
             for n in np.arange(np.floor(b[1] / TILE) * TILE, b[3], TILE)]
    h6348 = CRS.from_epsg(6348)
    paths = []
    for y in years:
        dst = out / f"{y}.tif"
        srcs = [s for s in (fetch(y, t, dl) for t in tiles) if s]
        if len(srcs) < len(tiles):
            log(f"  {y}: {len(srcs)}/{len(tiles)} ortho tiles available, skipped")
            continue
        for s in srcs:
            ds = gdal.Open(str(s))
            gt = ds.GetGeoTransform()
            if not CRS(ds.GetProjection()).equals(h6348, ignore_axis_order=True) or (gt[1], gt[5]) != (RES, -RES) \
                    or abs(gt[0] / RES - round(gt[0] / RES)) > 1e-6 or abs(gt[3] / RES - round(gt[3] / RES)) > 1e-6:
                raise ValueError(f"{s}: expected EPSG:6348 on the 15 cm grid, got {gt}")
            ds = None
        if not dst.exists():
            vrt = str(dst.with_suffix(".vrt"))
            gdal.BuildVRT(vrt, [str(s) for s in srcs], bandList=[1, 2, 3])
            gdal.Translate(str(dst), vrt, projWin=[b[0], b[3], b[2], b[1]], outputType=gdal.GDT_Byte,
                           creationOptions=["TILED=YES", "COMPRESS=DEFLATE", "PHOTOMETRIC=RGB"])
            Path(vrt).unlink()
        paths.append(dst)
    return paths, tiles


# ---------------------------------------------------------------- 3-4. texture + check, viewer


def viewer(P):
    done = []
    for d in sorted(P.iterdir()):
        r = d / "delivery" / "run.json"
        if (d / "DONE").exists() and r.exists():
            run = json.loads(r.read_text())
            if run["ground"] and not (d / "delivery" / "ground.json").exists():
                sys.path.insert(0, str(E))  # deliveries painted before ground.json
                from texture.preview import ground_tileset
                ground_tileset(d / "delivery")
            done.append(dict(tile=d.name[-11:], path=f"{d.name}/delivery", buildings=run["buildings"],
                             measured=run["measured"], ground=run["ground"],
                             ground_tileset=(d / "delivery" / "ground.json").exists(), contact=run.get("contact")))
    (P / "index.json").write_text(json.dumps(done, indent=1))
    shutil.copyfile(E / "city" / "paint_viewer.html", P / "viewer.html")
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=E / "runs" / "city")
    ap.add_argument("--owners", type=Path, help="folder of owner folders (default ROOT/owners)")
    ap.add_argument("--only", nargs="+", help="just these owners (suffix match)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--years", nargs="+", default=["2025", "2023", "2021", "2019"],
                    help="first year supplies roof imagery and ground; all years measure walls")
    ap.add_argument("--redo", action="store_true", help="repaint owners that are already DONE")
    a = ap.parse_args()
    global CITY
    CITY = a.root.resolve()
    owners = (a.owners or CITY / "owners").resolve()
    P = CITY / "paint"
    dl = P / "_downloads"
    dl.mkdir(parents=True, exist_ok=True)
    if not GEOID.exists():
        sys.exit(f"missing {GEOID}: download https://cdn.proj.org/us_noaa_g2018u0.tif")
    todo = [o for o in sorted(owners.iterdir()) if (o / "DONE").exists()
            and (not a.only or any(o.name.endswith(x) for x in a.only))]
    log(f"{len(todo)} owners to paint, years {a.years}")
    env = clean_env()
    failed = []
    for n, O in enumerate(todo, 1):
        W = P / O.name
        if (W / "DONE").exists() and not a.redo:
            continue
        if W.exists():
            shutil.rmtree(W, ignore_errors=True)
        W.mkdir(parents=True)
        t0 = time.time()
        try:
            info = bridge(O, owners, W / "result")
            ims, tiles = orthos(info["box"], a.years, dl, W)
            if not ims or ims[0].stem != a.years[0]:
                raise RuntimeError(f"primary ortho {a.years[0]} unavailable")
            info.update(orthos=[p.stem for p in ims], ortho_tiles=tiles, bridge_s=round(time.time() - t0, 1))
            cmd = [PY, "-m", "texture", W / "result", *ims, "--out", W / "delivery", "--geoid-grid", GEOID,
                   "--epoch", "2010.0", "--cell", "200", "--workers", a.workers, "--gdb", "--slpk", "--ground"]
            with open(W / "texture.log", "w") as f:
                subprocess.run([str(c) for c in cmd], cwd=E, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
            with open(W / "check.log", "w") as f:
                subprocess.run([PY, "-m", "texture.check", str(W / "result"), str(W / "delivery")], cwd=E, env=env,
                               stdout=f, stderr=subprocess.STDOUT, check=True)
            for p in ims:
                p.unlink()  # big; rebuilt from _downloads if needed
            run = json.loads((W / "delivery" / "run.json").read_text())
            info.update(seconds=round(time.time() - t0, 1), contact=run.get("contact"), measured=run["measured"])
            (W / "paint.json").write_text(json.dumps(info, indent=1))
            (W / "DONE").write_text("ok")
            c = (run.get("contact") or {}).get("solid", {})
            log(f"{O.name[-11:]} painted in {(time.time() - t0) / 60:.1f} min ({n}/{len(todo)}): "
                f"{run['buildings']} buildings, {run['measured']} measured walls, "
                f"fit {c.get('fitted')} / review {sum((c.get('review') or {}).values())}")
        except Exception as e:  # keep going; the log says where to look
            failed.append(O.name)
            log(f"{O.name[-11:]} FAILED: {e} (see {W})")
        viewer(P)
    done = viewer(P)
    log(f"PAINT DONE: {len(done)} owners painted, {len(failed)} failed {[f[-11:] for f in failed]}")


if __name__ == "__main__":
    main()
