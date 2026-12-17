"""Cross-check a finished delivery independently of glTF validation.

Run python -m texture.check RESULT DELIVERY. The multipatch writer separately
checks the GDB schema and IDs during creation.
"""

import gzip
import json
import struct
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import shapefile


def require(test, message):
    if not test:
        raise ValueError(message)


def glb(path):
    with path.open("rb") as f:
        magic, version, size, length, kind = struct.unpack("<4sIIII", f.read(20))
        require(
            (magic, version, size, kind)
            == (b"glTF", 2, path.stat().st_size, 0x4E4F534A),
            str(path),
        )
        return json.loads(f.read(length))


def verify(result, out):
    with shapefile.Reader(str(result / "buildings" / "parents.shp")) as r:
        parents = Counter(rec.PARENT_ID for rec in r.iterRecords())
    report = json.loads((out / "facades.json").read_text())
    require(
        parents == Counter(report.keys()), "Parent IDs differ from the facade report"
    )
    ts = json.loads((out / "tileset.json").read_text())
    root = ts["root"]
    require(
        ts["asset"]["version"] == "1.1" and root["refine"] == "REPLACE",
        "Unexpected 3D Tiles profile",
    )
    transform = np.array(root["transform"]).reshape(4, 4).T
    require(
        abs(np.linalg.det(transform[:3, :3]) - 1) < 1e-8
        and 6.3e6 < np.linalg.norm(transform[:3, 3]) < 6.5e6,
        "Unexpected ENU frame",
    )
    found = Counter()
    uris = set()
    totals = Counter()

    def visit(node, ancestor=None):
        box = np.asarray(node["boundingVolume"]["box"])
        half = box[3:].reshape(3, 3).diagonal()
        lo, hi = box[:3] - half, box[:3] + half
        if ancestor:
            low, high, error = ancestor
            require(
                (lo >= low - 1e-5).all() and (hi <= high + 1e-5).all(),
                "Child outside parent bounds",
            )
            require(node["geometricError"] <= error, "Error increases toward leaves")
        children = node.get("children", [])
        for child in children:
            visit(child, (lo, hi, node["geometricError"]))
        if "content" not in node:
            require(bool(children), "Empty leaf")
            return
        uri = node["content"]["uri"]
        require(uri not in uris and Path(uri).name == uri, "Repeated or invalid URI")
        uris.add(uri)
        doc = glb(out / uri)
        totals["overview" if children else "detail"] += 1
        if not children:
            require(node["geometricError"] == 0, "Nonzero detail error")
            for item in doc["nodes"]:
                uid = item["extras"]["parent_id"]
                require(report[uid]["tile"] == uri, "Parent assigned to wrong cell")
                found[uid] += 1
        for mesh in doc["meshes"]:
            for prim in mesh["primitives"]:
                a = doc["accessors"][prim["attributes"]["POSITION"]]
                x, z, y = a["min"]
                X, Z, Y = a["max"]
                require(
                    (lo <= [x, -Y, z]).all() and (hi >= [X, -y, Z]).all(),
                    f"Mesh outside box in {uri}",
                )
                if not children:
                    totals["detail_triangles"] += (
                        doc["accessors"][prim["indices"]]["count"] // 3
                    )

    visit(root)
    require(found == parents, "Lost or repeated parents")
    totals["buildings"] = sum(found.values())
    if (out / "validation.json").exists():
        checks = json.loads((out / "validation.json").read_text())
        require(
            set(checks) == {p.name for p in out.glob("*.glb")},
            "Missing validator results",
        )
        for rec in checks.values():
            for k in ("source", "compressed"):
                if k in rec:
                    totals["errors"] += rec[k]["numErrors"]
                    totals["warnings"] += rec[k]["numWarnings"]
        require(totals["errors"] == 0, "glTF errors")
    if (out / "buildings.slpk").exists():
        with ZipFile(out / "buildings.slpk") as z:
            layer = json.loads(gzip.decompress(z.read("3dSceneLayer.json.gz")))
            require(
                layer["layerType"] == "3DObject"
                and layer["spatialReference"]["wkid"] == 4326
                and layer["heightModelInfo"]["heightModel"] == "ellipsoidal",
                "Unexpected I3S reference",
            )
            require(z.testzip() is None, "SLPK CRC mismatch")
            totals["slpk_textures"] = sum(
                name.endswith("textures/0.jpg") for name in z.namelist()
            )
            require(totals["slpk_textures"] == len(uris), "Missing textured I3S nodes")
    return dict(totals)


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
