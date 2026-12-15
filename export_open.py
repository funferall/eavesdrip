"""Publish audited hybrid solids as two alternative CityJSON views and a GeoPackage."""

import argparse, csv, hashlib, json, shutil, sqlite3, subprocess, tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import shapefile
from pyproj import CRS
from fast import unique_rows
from reassemble import join, decode, quantize
from partition import validate
from verify import topology
from roofer_hybrid import vertical_component


def dump(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), ensure_ascii=False)


def models(src, name, parents, h):
    # Keep the exact 1e-7 m lattice used by reassemble.join. Python integers
    # avoid 32-bit overflow for large tiles. Translate before serialization.
    parts = name == "pieces"
    vertices = {}
    objects = {}
    links = defaultdict(list)
    with shapefile.Reader(str(src / (name + ".shp"))) as reader:
        for feature in reader.iterShapeRecords():
            a = feature.record.as_dict()
            parent = a["PARENT_ID"]
            key = a["PIECE_ID"] if parts else parent
            if key in objects or (parts and key in parents):
                raise ValueError("duplicate ID " + key)
            if parts:
                if (
                    parent not in parents
                    or a["GROUP_KEY"] != parents[parent]["GROUP_KEY"]
                ):
                    raise ValueError("unknown parent")
                links[parent].append(key)
            else:
                parents[key] = a
            xyz, _ = decode(feature.shape)
            v, _, idx, _ = unique_rows(quantize(xyz))
            lookup = np.array(
                [vertices.setdefault(tuple(row), len(vertices)) for row in v.tolist()]
            )
            faces = lookup[idx].reshape(-1, 1, 3)
            ob = dict(
                type="BuildingPart" if parts else "Building",
                attributes=a,
                geometry=[dict(type="Solid", lod="2", boundaries=[faces.tolist()])],
            )
            if parts:
                ob["parents"] = [parent]
            objects[key] = ob
    if parts:
        for parent, a in parents.items():
            if len(links[parent]) != a["N_PIECES"]:
                raise ValueError("incomplete group " + parent)
            objects[parent] = dict(
                type="Building", children=links[parent], attributes=a
            )
    v = np.array(list(vertices), dtype=np.int64)
    origin = (v.min(0) // 10000000) * 10000000
    return dict(
        type="CityJSON",
        version="2.0",
        transform=dict(scale=[1e-7] * 3, translate=(origin // 10000000).tolist()),
        metadata=dict(
            referenceSystem=f"https://www.opengis.net/def/crs/EPSG/0/{h}",
            geographicalExtent=(np.r_[v.min(0), v.max(0)] / 1e7).tolist(),
        ),
        CityObjects=objects,
        vertices=(v - origin).tolist(),
    )


def check_model(path, parents, parts, roof_csv=None):
    doc = json.loads(path.read_bytes())
    t = doc["transform"]
    xyz = np.array(doc["vertices"]) * t["scale"] + t["translate"]
    obs = doc["CityObjects"]
    maxerror = 0.0
    triangles = solids = roofs = 0
    used = set()
    for parent, attrs in parents.items():
        group = obs[parent]
        if group["type"] != "Building" or group["attributes"] != attrs:
            raise ValueError("bad parent")
        keys = group["children"] if parts else [parent]
        meshes = []
        for key in keys:
            ob = obs[key]
            a = ob["attributes"]
            if (
                key in used
                or a["PARENT_ID"] != parent
                or a["GROUP_KEY"] != attrs["GROUP_KEY"]
            ):
                raise ValueError("wrong links")
            if parts and (
                ob["parents"] != [parent]
                or a["PIECE_ID"] != key
                or (a["HOST_ID"] and a["HOST_ID"] not in keys)
            ):
                raise ValueError("bad host")
            used.add(key)
            (geo,) = ob["geometry"]
            (shell,) = geo["boundaries"]
            f = np.array(shell, dtype="i8")[:, 0, :]
            if f.min() < 0 or f.max() >= len(xyz):
                raise ValueError("invalid vertex")
            idx, inv = np.unique(f.ravel(), return_inverse=True)
            v = xyz[idx]
            f = inv.reshape(-1, 3)
            issue = topology(f, len(v))
            if issue:
                raise ValueError(issue)
            error = abs(validate(v, f) - a["VOL_M3"])
            if error > max(0.0001, 1e-8 * a["VOL_M3"]):
                raise ValueError("volume mismatch " + key)
            maxerror = max(maxerror, error)
            meshes.append((v, f))
            solids += 1
            triangles += len(f)
            if roof_csv is not None:
                A, B, C = v[f].transpose(1, 0, 2)
                up = vertical_component(A, B, C) > 1e-9
                for tri in v[f[up]]:
                    ring = " ,".join(
                        " ".join(f"{x:.7f}" for x in pt) for pt in tri[[0, 1, 2, 0]]
                    )
                    roof_csv.writerow([parent, "POLYGON Z ((" + ring + "))"])
                roofs += int(up.sum())
        v, f, digest, _ = join(meshes)
        if digest != attrs["SHELL_HASH"]:
            raise ValueError("shell changed " + parent)
    if used | set(parents) != set(obs):
        raise ValueError("extra objects")
    return dict(
        solids=solids,
        triangles=triangles,
        max_volume_difference_m3=maxerror,
        matched_parent_hashes=len(parents),
        roof_triangles_written=roofs,
    )


def gpkg(src, out, roofs, h, n, npieces, nroof):
    target = out / "buildings.gpkg"

    def ogr(file, layer, *opts):
        subprocess.run(
            [
                "ogr2ogr",
                "-f",
                "GPKG",
                *(["-update"] if target.exists() else []),
                str(target),
                str(file),
                "-nln",
                layer,
                *opts,
            ],
            check=True,
        )

    ogr(src / "plans.shp", "buildings", "-nlt", "PROMOTE_TO_MULTI")
    ogr(
        src / "pieces.dbf",
        "components",
        "-nlt",
        "NONE",
        "-select",
        "PARENT_ID,GROUP_KEY,PIECE_ID,HOST_ID,KIND,VOL_M3,SOURCE,STATUS",
    )
    ogr(
        roofs,
        "roof_triangles",
        "-oo",
        "GEOM_POSSIBLE_NAMES=wkt",
        "-oo",
        "KEEP_GEOM_COLUMNS=NO",
        "-nlt",
        "POLYGONZ",
        "-a_srs",
        f"EPSG:{h}",
    )
    with sqlite3.connect(target) as db:
        db.execute("CREATE UNIQUE INDEX parent_key ON buildings(PARENT_ID)")
        db.execute("CREATE UNIQUE INDEX component_key ON components(PIECE_ID)")
        for table in ["components", "roof_triangles"]:
            db.execute(f"CREATE INDEX {table}_parent ON {table}(PARENT_ID)")
            if db.execute(
                f"SELECT count(*) FROM {table} t LEFT JOIN buildings b USING(PARENT_ID) WHERE b.PARENT_ID IS NULL"
            ).fetchone()[0]:
                raise ValueError("orphan in GeoPackage")
        for table, count in [
            ("buildings", n),
            ("components", npieces),
            ("roof_triangles", nroof),
        ]:
            if db.execute("SELECT count(*) FROM " + table).fetchone()[0] != count:
                raise ValueError("missing " + table)
        if db.execute(
            "SELECT srs_id,z FROM gpkg_geometry_columns WHERE table_name='roof_triangles'"
        ).fetchone() != (h, 1):
            raise ValueError("roof CRS or Z lost")
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("integrity")
    db.close()


def run(src, out):
    crs = CRS((src / "survey.wkt").read_text())
    horizontal, vertical = crs.sub_crs_list
    h = horizontal.to_epsg()
    z = vertical.to_epsg()
    if not h or not z or any(a.unit_conversion_factor != 1 for a in crs.axis_info):
        raise ValueError("need metric references")
    for layer in ("parents", "pieces", "plans"):
        if not horizontal.equals(
            CRS((src / (layer + ".prj")).read_text()), ignore_axis_order=True
        ):
            raise ValueError("CRS mismatch")
    audit = json.loads((src / "audit.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    parents = {}
    report = dict(horizontal_epsg=h, vertical_epsg=z, vertical_name=vertical.name)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        roofs = Path(tmp) / "roof.csv"
        with roofs.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["PARENT_ID", "wkt"])
            for layer in ("parents", "pieces"):
                path = out / (layer + ".city.json")
                path.write_text(dump(models(src, layer, parents, h)), encoding="utf8")
                report[layer] = check_model(
                    path, parents, layer == "pieces", w if layer == "parents" else None
                )
                if any(
                    report[layer][k] != audit[layer][k] for k in ["solids", "triangles"]
                ):
                    raise ValueError("audit counts")
                print(layer, report[layer], flush=True)
        if any((a["H_EPSG"], a["V_EPSG"]) != (h, z) for a in parents.values()):
            raise ValueError("stale CRS attributes")
        gpkg(
            src,
            out,
            roofs,
            h,
            len(parents),
            report["pieces"]["solids"],
            report["parents"]["roof_triangles_written"],
        )
    for name in ["quality.csv", "survey.wkt", "audit.json"]:
        shutil.copyfile(src / name, out / name)
    report["sha256"] = {}
    for path in sorted(out.iterdir()):
        with path.open("rb") as f:
            report["sha256"][path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    (out / "validation.json").write_text(json.dumps(report, indent=2))
    print("Validated", len(parents), "assemblies")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path, help="Final hybrid buildings directory")
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
