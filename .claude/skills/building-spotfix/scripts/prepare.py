"""Create a spot-fix workspace from a finished eavesdrip run.

usage (one run):  python prepare.py WORKSPACE --run RUN_DIR --roofprints SHP --parcels TAXPAR_SHP [--assess DBF]
usage (city):     python prepare.py WORKSPACE --owner OWNER_DIR --mosaic OWNERS_ROOT --roofprints ... --parcels ...

RUN_DIR layout: distribution/{parents.city.json,buildings.gpkg}, result/grids/{dem,dsm,roof_agl.tif,grid.json}.
OWNER_DIR layout (runs/city/run_city.py): distribution/{parents.city.json,plans.gpkg}, grids/{...}.
With --mosaic, LiDAR grids are read from every owner under OWNERS_ROOT for the owner
bounds plus 200 m, so buildings crossing a tile edge keep their data, and the
neighbours' plans are loaded so roofprints they cover are not reported as missed.
Writes WORKSPACE/config.json and WORKSPACE/cache/base.pkl.
"""

import argparse, json, pickle, time
from pathlib import Path

import numpy as np
import shapely as sh
from osgeo import gdal, ogr
from pyproj import Transformer

from common import Grid, read_tif

PAD = 200.0


def read_layer(path, layer=None, fields=(), bbox=None):
    ds = ogr.Open(str(path))
    lyr = ds.GetLayerByName(layer) if layer else ds.GetLayer(0)
    if bbox is not None:
        lyr.SetSpatialFilterRect(*bbox)
    out = []
    for f in lyr:
        g = f.GetGeometryRef()
        geom = sh.from_wkb(bytes(g.ExportToIsoWkb())) if g is not None else None
        out.append((geom, {k: f.GetField(k) for k in fields}))
    return out


def load_solids(path):
    cj = json.loads(Path(path).read_text())
    s, t = np.array(cj["transform"]["scale"]), np.array(cj["transform"]["translate"])
    allV = np.asarray(cj["vertices"], dtype=np.float64) * s + t
    meshes = {}
    for bid, o in cj["CityObjects"].items():
        faces = []
        for geom in o.get("geometry", []):
            for shell in geom["boundaries"]:
                for surf in shell:
                    ring = surf[0]
                    for k in range(1, len(ring) - 1):  # fan; eavesdrip writes triangles
                        faces.append((ring[0], ring[k], ring[k + 1]))
        if faces:
            F = np.asarray(faces)
            used, inv = np.unique(F, return_inverse=True)
            meshes[bid] = (allV[used], inv.reshape(F.shape))
    return meshes


def load_plans(path, layer="buildings", bbox=None):
    plans, attrs = {}, {}
    ds = ogr.Open(str(path))
    lyr = ds.GetLayerByName(layer)
    if bbox is not None:
        lyr.SetSpatialFilterRect(*bbox)
    names = [lyr.GetLayerDefn().GetFieldDefn(i).GetName() for i in range(lyr.GetLayerDefn().GetFieldCount())]
    for f in lyr:
        bid = f.GetField("PARENT_ID")
        plans[bid] = sh.make_valid(sh.from_wkb(bytes(f.GetGeometryRef().ExportToIsoWkb())))
        attrs[bid] = {k: f.GetField(k) for k in names}
    return plans, attrs


def mosaic(files, bounds, cell=0.5):
    """Read a window from the union of north-up rasters into a Grid (nan outside)."""
    vrt = gdal.BuildVRT("", [str(f) for f in files], srcNodata=-9999, VRTNodata=-9999)
    ds = gdal.Translate("", vrt, format="MEM", projWin=[bounds[0], bounds[3], bounds[2], bounds[1]],
                        xRes=cell, yRes=cell, noData=-9999)
    a = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
    a[a == -9999] = np.nan
    gt = ds.GetGeoTransform()
    return Grid(a, gt[0], gt[3], gt[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ws", type=Path)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--owner", type=Path)
    ap.add_argument("--mosaic", type=Path, help="root folder holding owner folders, for grids and neighbour plans")
    ap.add_argument("--roofprints", type=Path, required=True)
    ap.add_argument("--parcels", type=Path, required=True)
    ap.add_argument("--assess", type=Path)
    ap.add_argument("--ref-epsg", type=int, default=26986)
    a = ap.parse_args()
    if bool(a.run) == bool(a.owner):
        ap.error("give --run or --owner")
    t0 = time.time()
    if a.run:
        src = a.run.resolve()
        gdir, cj_path, plan_path = src / "result/grids", src / "distribution/parents.city.json", src / "distribution/buildings.gpkg"
    else:
        src = a.owner.resolve()
        gdir, cj_path, plan_path = src / "grids", src / "distribution/parents.city.json", src / "distribution/plans.gpkg"
    grid = json.loads((gdir / "grid.json").read_text())
    epsg = grid["horizontal_epsg"]
    bounds = grid["bounds"]
    wide = [bounds[0] - PAD, bounds[1] - PAD, bounds[2] + PAD, bounds[3] + PAD]
    ws = a.ws.resolve()
    (ws / "cache").mkdir(parents=True, exist_ok=True)

    meshes = load_solids(cj_path)
    plans, attrs = load_plans(plan_path)
    other_plans = []
    owners_used = [src.name]
    if a.mosaic:
        for od in sorted(a.mosaic.resolve().iterdir()):
            if od == src or not (od / "grids/grid.json").exists():
                continue
            ob = json.loads((od / "grids/grid.json").read_text())["bounds"]
            if ob[0] > wide[2] or ob[2] < wide[0] or ob[1] > wide[3] or ob[3] < wide[1]:
                continue
            p, _ = load_plans(od / "distribution/plans.gpkg", bbox=wide)
            other_plans += list(p.values())
            owners_used.append(od.name)

    tr = Transformer.from_crs(a.ref_epsg, epsg, always_xy=True)
    inv = Transformer.from_crs(epsg, a.ref_epsg, always_xy=True)
    bx, by = inv.transform([wide[0], wide[2], wide[0], wide[2]], [wide[1], wide[1], wide[3], wide[3]])
    rbox = (min(bx), min(by), max(bx), max(by))

    def project(g):
        return sh.transform(g, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))

    rps = []
    for g, at in read_layer(a.roofprints, fields=("STRUCT_ID", "SOURCEDATE"), bbox=rbox):
        if g is not None:
            rps.append(dict(id=at["STRUCT_ID"], year=str(at["SOURCEDATE"])[:4], geom=sh.make_valid(project(g))))
    assess = {}
    if a.assess:
        ads = ogr.Open(str(a.assess))
        for f in ads.GetLayer(0):
            assess.setdefault(f.GetField("LOC_ID"), []).append(
                dict(addr=f.GetField("SITE_ADDR"), year=f.GetField("YEAR_BUILT"), stories=f.GetField("STORIES")))
    parcels = []
    for g, at in read_layer(a.parcels, fields=("LOC_ID", "POLY_TYPE"), bbox=rbox):
        if g is None:
            continue
        rows = assess.get(at["LOC_ID"], [])
        addrs = sorted({r["addr"].split(" #")[0] for r in rows if r["addr"]})
        yrs = [r["year"] for r in rows if r["year"]]
        st = [float(r["stories"]) for r in rows if r["stories"] and str(r["stories"]).replace(".", "").isdigit()]
        parcels.append(dict(id=at["LOC_ID"], geom=sh.make_valid(project(g)), addr="; ".join(addrs[:3]),
                            year=min(yrs) if yrs else None, stories=max(st) if st else None))
    # Town = area covered by the town's parcels (plus streets between them).
    town = sh.union_all([p["geom"] for p in parcels]).buffer(25).buffer(-20) if parcels else sh.Polygon()

    if a.mosaic:
        files = {k: [od / "grids" / f"{k}.tif" for od in sorted(a.mosaic.resolve().iterdir())
                     if (od / "grids" / f"{k}.tif").exists()] for k in ("dem", "dsm", "roof_agl")}
        dem, dsm, agl = (mosaic(files[k], wide) for k in ("dem", "dsm", "roof_agl"))
    else:
        dem, dsm, agl = (read_tif(gdir / f"{k}.tif") for k in ("dem", "dsm", "roof_agl"))
        for g in (dem, dsm, agl):
            g.a = g.a.astype(np.float32)
    top = Grid((agl.a + dem.a).astype(np.float32), agl.x0, agl.y0, agl.cell)

    with open(ws / "cache/base.pkl", "wb") as f:
        pickle.dump(dict(meshes=meshes, plans=plans, attrs=attrs, roofprints=rps, parcels=parcels,
                         other_plans=other_plans, town=town, dem=dem, top=top, dsm=dsm,
                         bounds=bounds, epsg=epsg), f, protocol=5)
    cfg = dict(run=str(src), owners_in_grids=owners_used, roofprints=str(a.roofprints.resolve()),
               parcels=str(a.parcels.resolve()), epsg=epsg, vertical_epsg=grid["vertical_epsg"], owner_bounds=bounds,
               imagery="https://tiles.arcgis.com/tiles/hGdibHYSPO59RG1h/arcgis/rest/services/Massachusetts_Aerial_Imagery_2025/MapServer/tile/{z}/{y}/{x}",
               imagery_name="MassGIS spring 2025 aerial imagery, 15 cm",
               roofprint_note="MassGIS 2-D structures; check SOURCEDATE: they can be years older than the LiDAR")
    (ws / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"{len(meshes)} solids, {len(plans)} plans (+{len(other_plans)} neighbour plans from "
          f"{len(owners_used) - 1} owners), {len(rps)} roofprints, {len(parcels)} parcels "
          f"in {time.time() - t0:.0f} s -> {ws}")


if __name__ == "__main__":
    main()
