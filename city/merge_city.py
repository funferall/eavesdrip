"""Apply accepted spot fixes and write the final Cambridge model.

For every finished owner: owners/<tile>/final.city.json = eavesdrip parents with each
accepted fix applied (replaced solids, split pieces as separate buildings, added
missed buildings), and one city-wide GeoPackage final/cambridge_buildings.gpkg with
footprints, heights and the fix status of every building. Rejected or unreviewed
buildings keep eavesdrip's geometry. A second layer, qa_missed, holds the MassGIS
roofprints the rules declined to add (rule_policy.py), for a person to check in GIS.

usage: python merge_city.py
"""

import csv, json, sys
from pathlib import Path

import numpy as np
import shapely as sh
from osgeo import ogr, osr

E = Path(__file__).resolve().parents[1]  # repository root
sys.path.insert(0, str(E / ".claude/skills/building-spotfix/scripts"))
from common import read_obj, volume  # noqa: E402

CITY = E / "runs" / "city"
ogr.UseExceptions()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=CITY, help="trial root holding spotfix/ (default runs/city)")
    ap.add_argument("--owners", type=Path, help="folder of owner folders (default ROOT/owners)")
    ap.add_argument("--only", nargs="+", help="just these owners (suffix match)")
    a = ap.parse_args()
    root = a.root.resolve()
    owners = (a.owners or root / "owners").resolve()
    out = root / "final"
    out.mkdir(exist_ok=True)
    gp = out / "cambridge_buildings.gpkg"
    if gp.exists():
        gp.unlink()
    drv = ogr.GetDriverByName("GPKG")
    ds = drv.CreateDataSource(str(gp))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(6348)
    lyr = ds.CreateLayer("buildings", srs, ogr.wkbMultiPolygon)
    fields = [("BID", ogr.OFTString), ("OWNER_TILE", ogr.OFTString), ("SOURCE", ogr.OFTString),
              ("FIX", ogr.OFTString), ("FIX_BY", ogr.OFTString), ("PIECE", ogr.OFTString), ("MAE_BEFORE", ogr.OFTReal),
              ("MAE_AFTER", ogr.OFTReal), ("ROOF_MAE", ogr.OFTReal), ("MAX_Z_M", ogr.OFTReal), ("VOL_M3", ogr.OFTReal)]
    for n, t in fields:
        lyr.CreateField(ogr.FieldDefn(n, t))
    stats = dict(owners=0, buildings=0, replaced=0, split_pieces=0, added=0, rejected=0)
    ds.StartTransaction()
    for O in sorted(owners.iterdir()):
        if not (O / "DONE").exists() or (a.only and not any(O.name.endswith(x) for x in a.only)):
            continue
        stats["owners"] += 1
        W = root / "spotfix" / O.name
        led = {}
        if (W / "ledger.csv").exists():
            for r in csv.DictReader((W / "ledger.csv").open(encoding="utf-8")):
                led[r["key"]] = r
        cj = json.loads((O / "distribution" / "parents.city.json").read_text())
        scale = np.array(cj["transform"]["scale"])
        trans = np.array(cj["transform"]["translate"])
        verts = cj["vertices"]
        plans = {}
        pds = ogr.Open(str(O / "distribution" / "plans.gpkg"))
        for f in pds.GetLayerByName("buildings"):
            plans[f.GetField("PARENT_ID")] = (sh.from_wkb(bytes(f.GetGeometryRef().ExportToIsoWkb())),
                                              f.GetField("ROOF_MAE"), f.GetField("SOURCE"))
        objs = cj["CityObjects"]

        def add_solid(key, V, F, attrs):
            base = len(verts)
            q = np.rint((V - trans) / scale).astype(np.int64)
            verts.extend(q.tolist())
            objs[key] = {"type": "Building", "attributes": attrs,
                         "geometry": [{"type": "Solid", "lod": "2",
                                       "boundaries": [[[[int(base + a), int(base + b), int(base + c)]] for a, b, c in F]]}]}

        def feature(key, geom, src, fix, by, piece, mb, ma, mae, zmax, vol):
            f = ogr.Feature(lyr.GetLayerDefn())
            for n, v in [("BID", key), ("OWNER_TILE", O.name[-11:]), ("SOURCE", src), ("FIX", fix), ("FIX_BY", by),
                         ("PIECE", piece), ("MAE_BEFORE", mb), ("MAE_AFTER", ma), ("ROOF_MAE", mae),
                         ("MAX_Z_M", zmax), ("VOL_M3", vol)]:
                if v not in (None, ""):
                    f.SetField(n, float(v) if n in ("MAE_BEFORE", "MAE_AFTER", "ROOF_MAE", "MAX_Z_M", "VOL_M3") else str(v))
            g = sh.make_valid(geom)
            if g.geom_type == "Polygon":
                g = sh.MultiPolygon([g])
            elif g.geom_type != "MultiPolygon":
                g = sh.MultiPolygon([p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"])
            f.SetGeometry(ogr.CreateGeometryFromWkb(sh.to_wkb(g)))
            lyr.CreateFeature(f)

        for key, r in led.items():
            if r["decision"] != "accept":
                stats["rejected"] += 1
                continue
            fd = W / "fixes" / key / r["fix"]
            regs = json.loads((fd / "regions.json").read_text())
            pieces = sorted(fd.glob("after_*.obj"), key=lambda p: int(p.stem.split("_")[1]))
            old = objs.pop(key, None)
            oattrs = dict(old["attributes"]) if old else {"SOURCE": "SPOTFIX_ROOFPRINT"}
            if old:
                stats["replaced"] += 1
            else:
                stats["added"] += 1
            outl = [sh.from_wkt(g["wkt"]) for g in regs if "tier " not in g.get("label", "")]
            for i, p in enumerate(pieces):
                V, F = read_obj(p)
                k = key if len(pieces) == 1 else f"{key}-p{i}"
                label = regs[i]["label"] if r["method"] == "split" and i < len(regs) else ""
                at = dict(oattrs, PARENT_ID=k, SPOTFIX=r["fix"], SPOTFIX_BY=r.get("by", ""), SPOTFIX_PIECE=label,
                          SPOTFIX_MAE_BEFORE=r["mae_before_m"], SPOTFIX_MAE_AFTER=r["mae_after_m"],
                          VOL_M3=round(volume(V, F), 3))
                add_solid(k, V, F, at)
                if len(pieces) > 1:
                    stats["split_pieces"] += 1
                if r["method"] == "split" and i < len(outl):
                    geom = outl[i]
                elif len(pieces) == 1 and outl:
                    geom = outl[0]
                else:
                    geom = sh.MultiPoint(V[:, :2]).convex_hull
                feature(k, geom, oattrs.get("SOURCE"), r["fix"], r.get("by", ""), label,
                        r["mae_before_m"], r["mae_after_m"], None, V[:, 2].max(), volume(V, F))
        for key, o in objs.items():
            if o["attributes"].get("SPOTFIX") or key not in plans:
                continue
            g, mae, src = plans[key]
            stats["buildings"] += 1
            feature(key, g, src, "", "", "", None, None, mae, None, o["attributes"].get("VOL_M3"))
        cj["vertices"] = verts
        cj["metadata"] = dict(cj.get("metadata", {}), title=f"eavesdrip + spot fixes, {O.name}")
        (O / "final.city.json").write_text(json.dumps(cj, separators=(",", ":")))
    ds.CommitTransaction()
    qa = ds.CreateLayer("qa_missed", srs, ogr.wkbMultiPolygon)
    for n, t in [("KEY", ogr.OFTString), ("OWNER_TILE", ogr.OFTString), ("ADDRESS", ogr.OFTString),
                 ("REASON", ogr.OFTString), ("VEG_FRAC", ogr.OFTReal), ("TALL_FRAC", ogr.OFTReal),
                 ("AREA_M2", ogr.OFTReal), ("FIT_MAE_M", ogr.OFTReal)]:
        qa.CreateField(ogr.FieldDefn(n, t))
    ds.StartTransaction()
    for O in sorted(owners.iterdir()):
        p = root / "spotfix" / O.name / "qa_missed.geojson"
        if not (O / "DONE").exists() or not p.exists() or (a.only and not any(O.name.endswith(x) for x in a.only)):
            continue
        for ft in json.loads(p.read_text())["features"]:
            q, pr = ogr.Feature(qa.GetLayerDefn()), ft["properties"]
            for n, k in [("KEY", "key"), ("ADDRESS", "address"), ("REASON", "reason"), ("VEG_FRAC", "veg_frac"),
                         ("TALL_FRAC", "tall_frac"), ("AREA_M2", "area_m2"), ("FIT_MAE_M", "mae_after_m")]:
                if pr.get(k) not in (None, ""):
                    q.SetField(n, pr[k] if n in ("KEY", "ADDRESS", "REASON") else float(pr[k]))
            q.SetField("OWNER_TILE", O.name[-11:])
            g = ogr.CreateGeometryFromJson(json.dumps(ft["geometry"]))
            q.SetGeometry(ogr.ForceToMultiPolygon(g))
            qa.CreateFeature(q)
    ds.CommitTransaction()
    stats["qa_missed"] = qa.GetFeatureCount()
    stats["unchanged_buildings"] = stats.pop("buildings")
    stats["features_in_gpkg"] = lyr.GetFeatureCount()
    ds = None
    (out / "merge_summary.json").write_text(json.dumps(stats, indent=1))
    print(stats)


if __name__ == "__main__":
    main()
