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


def check_scene(archive, layer, totals):
    """Inspect the uncompressed position/normal/UV profile emitted by this exporter."""
    import io

    from PIL import Image

    nodes = {}
    for name in archive.namelist():
        if not (name.startswith("nodepages/") and name.endswith(".json.gz")):
            continue
        for node in json.loads(gzip.decompress(archive.read(name)))["nodes"]:
            require(node["index"] not in nodes, "Duplicate scene node")
            nodes[node["index"]] = node
    pending = [layer["nodePages"]["rootIndex"]]
    seen, resources = set(), set()
    counts = Counter()
    while pending:
        i = pending.pop()
        require(i in nodes and i not in seen, "Bad I3S node reference")
        seen.add(i)
        node = nodes[i]
        children = node.get("children", [])
        for child in children:
            require(
                child in nodes and nodes[child]["parentIndex"] == i,
                "Inconsistent scene hierarchy",
            )
        pending.extend(children)
        if "mesh" not in node:
            require(bool(children), "Empty I3S leaf")
            continue
        g = node["mesh"]["geometry"]
        resource = g["resource"]
        require(resource not in resources, "Duplicate scene geometry")
        resources.add(resource)
        prefix = f"nodes/{resource}/"
        data = gzip.decompress(archive.read(prefix + "geometries/0.bin.gz"))
        n, features = struct.unpack_from("<II", data)
        require(
            n == g["vertexCount"]
            and n > 0
            and not n % 3
            and features == g["featureCount"] == 1
            and len(data) == 8 + 32 * n + 16,
            "Unexpected I3S geometry layout",
        )
        values = np.frombuffer(data, "<f4", n * 8, 8)
        require(np.isfinite(values).all(), "Nonfinite geometry")
        normals = values[3 * n : 6 * n].reshape(-1, 3)
        require(
            np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-4), "Bad normals"
        )
        uv = values[6 * n :]
        require(uv.min() >= 0 and uv.max() <= 1, "UV outside texture atlas")
        require(
            struct.unpack_from("<II", data, len(data) - 8) == (0, n // 3 - 1),
            "Invalid I3S face range",
        )
        texture = node["mesh"]["material"]["resource"]
        with Image.open(
            io.BytesIO(archive.read(f"nodes/{texture}/textures/0.jpg"))
        ) as image:
            require(image.format == "JPEG", "Unexpected texture format")
            image.load()
        kind = "overview" if children else "detail"
        counts[kind] += 1
        totals[f"slpk_{kind}_triangles"] += n // 3
    require(len(seen) == len(nodes), "Unreachable scene nodes")
    for kind in ("detail", "overview"):
        require(counts[kind] == totals[kind], f"I3S {kind} count mismatch")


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

    if (out / "run.json").exists():
        run = json.loads((out / "run.json").read_text())
        if run.get("contact") is not None:
            from .contact import summarize

            doc = json.loads((out / "contact.json").read_text())
            contacts = doc["buildings"]
            require(parents == Counter(contacts.keys()), "Missing foundation checks")
            require(doc["tolerance_m"] == 0.005, "Unexpected contact tolerance")
            for kind in ("solid", "detail", "overview"):
                records = [item[kind] for item in contacts.values()]
                for rec in records:
                    if rec["status"] == "fitted":
                        require(
                            0 <= rec["after_max_m"] <= doc["tolerance_m"]
                            and 0 <= rec["before_max_m"] <= doc["max_shift_m"],
                            "Foundation outside fit tolerance",
                        )
                    else:
                        require(
                            rec["status"] == "review"
                            and rec["reason"]
                            and rec["after_max_m"] == rec.get("before_max_m"),
                            "Invalid foundation review record",
                        )
                summary = summarize(records)
                require(
                    summary == doc["summary"][kind] == run["contact"][kind],
                    "Inconsistent foundation totals",
                )
                totals[kind + "_fitted"] = summary["fitted"]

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
            check_scene(z, layer, totals)
            totals["slpk_textures"] = sum(
                name.endswith("textures/0.jpg") for name in z.namelist()
            )
            require(totals["slpk_textures"] == len(uris), "Missing textured I3S nodes")
    return dict(totals)


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
