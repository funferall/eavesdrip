"""Bundle painted tiles into one streamable set: one URL for QGIS, ArcGIS Pro and Cesium.

usage: python city/publish_state.py OUT [--root runs/city ...] [--url BASE] [--block-deg 0.25] [--copy]

Reads every finished paint/<tile>/delivery under each --root (several runs, e.g. one per UTM zone,
combine into one set) and writes

  OUT/tileset.json                  the one URL to add: buildings for the whole set (3D Tiles 1.1)
  OUT/blocks/<id>/tileset.json      one per --block-deg square, listing its tiles
  OUT/tiles/<tile>/tileset.json     paint_city's own tileset and GLBs (overview and detail levels)
  OUT/ground/tileset.json           the same tree for the ground mesh (drape imagery on it in Cesium)
  OUT/footprints.fgb                footprints with heights, FlatGeobuf with a spatial index: streams
                                    over HTTP in QGIS and GDAL (/vsicurl/), so it needs no download
  OUT/footprints.gpkg               the same as a GeoPackage, for download (ArcGIS Pro, QGIS)
  OUT/index.html                    Cesium viewer of the whole set
  OUT/buildings.lyrx                with --url: ArcGIS Pro layer file for tileset.json (3D object type)
  OUT/manifest.json                 tiles, buildings, bytes

The tree works like a VRT: a client reads the small top file, then each block file and each tile's
own tileset.json only when the user zooms toward them, and each tile switches from its overview to
its detail meshes by distance (geometricError). 3D Tiles are earth-centred, so UTM zones 18 and 19
sit side by side in one set. Footprints use EPSG:6491 (NAD83(2011) / Massachusetts Mainland, metres),
the same datum as the UTM input, so no datum shift; heights are NAVD88 metres (GEOID18).

Building GLBs are copied and then given palette textures (texture/palette.mjs) where pack.mjs used
plain or per-vertex colours, which QGIS would draw black (it ignores COLOR_0 and
KHR_materials_unlit); ground GLBs are hard-linked when OUT is on
the same drive (no extra space), else copied.
Publish to S3 (CORS must allow GET from any origin for web viewers):
  aws s3 sync OUT s3://BUCKET/PREFIX --exclude "*" --include "*.glb" --content-type model/gltf-binary
  aws s3 sync OUT s3://BUCKET/PREFIX --exclude "*" --include "*.json" --content-type application/json
  aws s3 sync OUT s3://BUCKET/PREFIX --exclude "*.glb" --exclude "*.json"
"""

import argparse, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
from osgeo import ogr, osr
from pyproj import Transformer

E = Path(__file__).resolve().parents[1]
ogr.UseExceptions()
osr.UseExceptions()
ECEF2LL = Transformer.from_crs(4978, 4979, always_xy=True)
FOOT_EPSG = 6491
# Geometric errors (metres) above the tiles. A client refines a node once its error covers about
# maxScreenSpaceError pixels, i.e. within roughly 50 x the error at 16 px on a 1000 px screen:
ROOT_ERROR = 20000    # blocks load from about 1000 km: the top file is all a client reads at first
BLOCK_ERROR = 1500    # a block's tile list from ~75 km
FIELDS = [("BID", ogr.OFTString), ("TILE", ogr.OFTString), ("SOURCE", ogr.OFTString), ("STATUS", ogr.OFTString),
          ("SPOTFIX", ogr.OFTString), ("PLAN_M2", ogr.OFTReal), ("BASE_Z_M", ogr.OFTReal), ("ROOF_Z_M", ogr.OFTReal),
          ("HEIGHT_M", ogr.OFTReal), ("MEAN_H_M", ogr.OFTReal), ("VOL_M3", ogr.OFTReal), ("ROOF_MAE", ogr.OFTReal),
          ("FIT_STATE", ogr.OFTString)]


def region(ts):
    """3D Tiles region [west, south, east, north (rad), min h, max h] around a tileset's root box."""
    r = ts["root"]
    T = np.array(r.get("transform", np.eye(4).ravel()), float).reshape(4, 4).T  # column-major
    b = np.array(r["boundingVolume"]["box"], float)
    c, h = b[:3], b[3:].reshape(3, 3)
    corners = np.array([c + sx * h[0] + sy * h[1] + sz * h[2]
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    w = (T @ np.c_[corners, np.ones(8)].T).T[:, :3]
    lon, lat, hgt = ECEF2LL.transform(w[:, 0], w[:, 1], w[:, 2])
    return [math.radians(min(lon)), math.radians(min(lat)), math.radians(max(lon)), math.radians(max(lat)),
            float(min(hgt)), float(max(hgt))]


def union(regs):
    a = np.array(regs)
    return [a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].max(), a[:, 4].min(), a[:, 5].max()]


def place(src, dst, copy):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if not copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def tree(out, sub, tiles, block_deg, top_error):
    """Write OUT/<sub>tileset.json and OUT/<sub>blocks/*/tileset.json over tiles = [(name, region, error)]."""
    blocks = {}
    for name, reg, err in tiles:
        lon, lat = math.degrees((reg[0] + reg[2]) / 2), math.degrees((reg[1] + reg[3]) / 2)
        bl, bo = math.floor(lat / block_deg) * block_deg, math.floor(lon / block_deg) * block_deg
        key = f"{'n' if bl >= 0 else 's'}{abs(bl):05.2f}_{'e' if bo >= 0 else 'w'}{abs(bo):06.2f}"
        blocks.setdefault(key, []).append((name, reg, err))
    kids = []
    for key, members in sorted(blocks.items()):
        reg = union([m[1] for m in members])
        bt = dict(asset=dict(version="1.1"), geometricError=BLOCK_ERROR,
                  root=dict(boundingVolume=dict(region=reg), geometricError=BLOCK_ERROR, refine="ADD",
                            children=[dict(boundingVolume=dict(region=r), geometricError=e,
                                           content=dict(uri=f"../../tiles/{n}/tileset.json"))
                                      for n, r, e in sorted(members)]))
        (out / sub / "blocks" / key).mkdir(parents=True, exist_ok=True)
        (out / sub / "blocks" / key / "tileset.json").write_text(json.dumps(bt))
        kids.append(dict(boundingVolume=dict(region=reg), geometricError=BLOCK_ERROR,
                         content=dict(uri=f"blocks/{key}/tileset.json")))
    top = dict(asset=dict(version="1.1", generator="eavesdrip city/publish_state.py"), geometricError=top_error,
               root=dict(boundingVolume=dict(region=union([k["boundingVolume"]["region"] for k in kids])),
                         geometricError=top_error, refine="ADD", children=kids))
    (out / sub / "tileset.json").write_text(json.dumps(top))
    return len(kids)


def get(f, name):
    i = f.GetFieldIndex(name)  # tiles without spot fixes have no SPOTFIX columns
    return f.GetField(i) if i >= 0 else None


def footprints(out, tiles):
    """footprints.gpkg and footprints.fgb: plan polygons with heights from the painted geodatabase."""
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(FOOT_EPSG)
    dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    gp = out / "footprints.gpkg"
    gp.unlink(missing_ok=True)
    ds = ogr.GetDriverByName("GPKG").CreateDataSource(str(gp))
    lyr = ds.CreateLayer("footprints", dst, ogr.wkbMultiPolygon)
    for n, t in FIELDS:
        lyr.CreateField(ogr.FieldDefn(n, t))
    n = 0
    ds.StartTransaction()
    for name, d in tiles:
        g = ogr.Open(str(d / "buildings.gdb"))
        roof, fit = {}, {}
        for f in g.GetLayerByName("Buildings"):
            if f.GetGeometryRef() is not None:
                roof[f["PARENT_ID"]] = f.GetGeometryRef().GetEnvelope3D()[5]
        if g.GetLayerByName("Buildings_Fitted"):
            for f in g.GetLayerByName("Buildings_Fitted"):
                fit[f["PARENT_ID"]] = f["FIT_STATE"]
        p = ogr.Open(str(d.parent / "result" / "buildings" / "plans.shp"))
        cts = {}
        for f in p.GetLayer():
            epsg = int(get(f, "H_EPSG") or 6348)  # the shapefile's .prj is compound (horizontal + NAVD88)
            if epsg not in cts:
                src = osr.SpatialReference()
                src.ImportFromEPSG(epsg)
                src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                cts[epsg] = osr.CoordinateTransformation(src, dst)
            ct = cts[epsg]
            o = ogr.Feature(lyr.GetLayerDefn())
            pid = get(f, "PARENT_ID")
            base, top = get(f, "BASE_Z_M"), roof.get(pid)
            vals = dict(BID=pid, TILE=name, SOURCE=get(f, "SOURCE"), STATUS=get(f, "STATUS"), SPOTFIX=get(f, "SPOTFIX"),
                        PLAN_M2=get(f, "PLAN_M2"), BASE_Z_M=base, ROOF_Z_M=top,
                        HEIGHT_M=(top - base) if top is not None and base is not None else None,
                        MEAN_H_M=get(f, "MEAN_H_M"), VOL_M3=get(f, "VOL_M3"), ROOF_MAE=get(f, "ROOF_MAE"),
                        FIT_STATE=fit.get(pid))
            for k, v in vals.items():
                if v is not None:
                    o.SetField(k, round(v, 3) if isinstance(v, float) else v)
            geom = f.GetGeometryRef().Clone()
            geom.Transform(ct)
            o.SetGeometry(ogr.ForceToMultiPolygon(geom))
            lyr.CreateFeature(o)
            n += 1
    ds.CommitTransaction()
    ds = None
    fgb = out / "footprints.fgb"
    fgb.unlink(missing_ok=True)
    src = ogr.Open(str(gp))
    ogr.GetDriverByName("FlatGeobuf").CopyDataSource(src, str(fgb), ["SPATIAL_INDEX=YES"])
    return n


def viewer(out, start):
    lon, lat = (start[0] + start[2]) / 2, (start[1] + start[3]) / 2
    src = (E / "city" / "state_viewer.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(src.replace("/*START*/[0,0]", json.dumps([round(math.degrees(lon), 5),
                                                                            round(math.degrees(lat), 5)])),
                                    encoding="utf-8")


def pro_layer(out, url):
    """ArcGIS Pro layer file for the buildings. Pro asks for a layer type (integrated mesh or 3D object)
    when a tileset is added by hand, and arcpy 3.2 cannot add one at all; this file carries the type."""
    doc = {"type": "CIMLayerDocument", "version": "3.2.0", "build": 49743,
           "layers": ["CIMPATH=tiles3d/buildings.json"],
           "layerDefinitions": [{"type": "CIMTiles3DLayer", "name": "3-D buildings", "visibility": True,
                                 "uRI": "CIMPATH=tiles3d/buildings.json", "layerType": "Operational",
                                 "tiles3DLayerType": "Object3D",
                                 "dataConnection": {"type": "CIMTiles3DDataConnection",
                                                    "uRI": url.rstrip("/") + "/tileset.json"}}]}
    (out / "buildings.lyrx").write_text(json.dumps(doc, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, action="append", help="run root(s) holding paint/ (default runs/city)")
    ap.add_argument("--block-deg", type=float, default=0.25, help="block size in degrees (~20-28 km in MA)")
    ap.add_argument("--copy", action="store_true", help="copy ground GLBs instead of hard-linking them")
    ap.add_argument("--no-footprints", action="store_true")
    ap.add_argument("--url", help="public base URL of OUT (e.g. https://BUCKET.s3.amazonaws.com/3d); writes "
                                  "buildings.lyrx for ArcGIS Pro")
    a = ap.parse_args()
    out = a.out.resolve()
    roots = [r.resolve() for r in (a.root or [E / "runs" / "city"])]
    t0 = time.time()
    found = {}
    for r in roots:
        for d in sorted((r / "paint").glob("*/delivery")):
            if (d / "tileset.json").exists() and (d.parent / "DONE").exists():
                name = d.parent.name.split("_")[-1]  # e.g. 19TCG324693: unique across projects and zones
                if name in found:
                    sys.exit(f"tile {name} is in two roots: {found[name]} and {d}")
                found[name] = d
    if not found:
        sys.exit("no painted tiles found")
    for sub in ("tiles", "blocks", "ground"):
        shutil.rmtree(out / sub, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    build, ground, nbytes, nbuild = [], [], 0, 0
    for name, d in sorted(found.items()):
        ts = json.loads((d / "tileset.json").read_text())
        for f in d.iterdir():
            if f.suffix == ".glb" and f.name != "ground.glb" or f.name == "tileset.json":
                place(f, out / "tiles" / name / f.name, True)  # copied: palette.mjs rewrites them
        subprocess.run(["node", E / "texture" / "palette.mjs", out / "tiles" / name], check=True,
                       capture_output=True)
        nbytes += sum(f.stat().st_size for f in (out / "tiles" / name).iterdir())
        build.append((name, region(ts), ts["root"]["geometricError"]))
        if (d / "ground.json").exists():
            gs = json.loads((d / "ground.json").read_text())
            place(d / "ground.json", out / "ground" / "tiles" / name / "tileset.json", a.copy)
            for f in (d / "ground").glob("*.glb"):
                place(f, out / "ground" / "tiles" / name / "ground" / f.name, a.copy)
            # The tile's own top error (1000) only exists so Cesium draws a lone ground tileset; inside the
            # tree the ground should load with the buildings, not before them.
            ground.append((name, region(gs), ts["root"]["geometricError"]))
        run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
        nbuild += run.get("buildings", 0) or 0
    nb = tree(out, Path("."), build, a.block_deg, ROOT_ERROR)
    if ground:
        tree(out, Path("ground"), ground, a.block_deg, ROOT_ERROR)
    nfoot = 0 if a.no_footprints else footprints(out, sorted(found.items()))
    viewer(out, union([b[1] for b in build]))
    if a.url:
        pro_layer(out, a.url)
    man = dict(tiles=len(build), blocks=nb, buildings=nfoot or nbuild, footprint_epsg=FOOT_EPSG,
               vertical="NAVD88 (GEOID18) metres in footprints; ellipsoidal in 3D Tiles",
               building_bytes=nbytes, roots=[str(r) for r in roots], built=time.strftime("%Y-%m-%d %H:%M"))
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"{len(build)} tiles in {nb} blocks, {man['buildings']} buildings, {nbytes / 1e9:.2f} GB of meshes "
          f"-> {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
