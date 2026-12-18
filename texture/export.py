"""3D Tiles 1.1 in a common ENU frame, plus the original survey solids in OpenFileGDB."""

import json
import subprocess
from collections import defaultdict

import numpy as np

from .geodesy import Frame as Frame
from .geometry import prism
from .gltfw import GLB, weld


def box(limits):
    low, high = limits
    return ((low + high) / 2).tolist() + np.diag((high - low) / 2).ravel().tolist()


def bounds(g):
    # Convert glTF +Y up (x, z, -y) back to the tile's +Z up.
    positions = [a for a in g.acc if "min" in a]
    lo = np.min([a["min"] for a in positions], axis=0)
    hi = np.max([a["max"] for a in positions], axis=0)
    return np.array([[lo[0], -hi[2], lo[1]], [hi[0], -lo[2], hi[1]]]) + np.array(
        [[-0.1], [0.1]]
    )


def union(boxes):
    return np.array(
        [np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0)]
    )


def overview(scene, buildings, records):
    """Merge the flat proxies into one draw call per overview."""
    pts, colors = [], []
    for b in buildings:
        uid = b["pid"]
        rec = records[uid]
        height = max(0.1, rec["eave_m"])
        roof, wall = prism(scene.FP[uid].simplify(0.45), b["zb"], b["zb"] + height)
        if scene.terrain is not None:
            from .contact import fit

            wall, scene.contacts[uid]["overview"] = fit(
                wall, scene.terrain, scene.limit, bottom=b["zb"]
            )
        for t, key in [(roof, "roof_rgb"), (wall, "wall_rgb")]:
            pts.append(t.reshape(-1, 3))
            colors.append(np.broadcast_to(np.array(rec[key]) / 255, (3 * len(t), 3)))
    enu = scene.frame.enu(np.concatenate(pts))
    p, c, i = weld(enu[:, [0, 2, 1]] * [1, 1, -1], np.concatenate(colors))
    g = GLB()
    g.mesh([dict(pos=p, col=c, idx=i, mat=g.material())], name="Overview")
    return g


def tiles(scene, out, cell):
    # Each group has at most four fine children. Mesh bounds, not grid lines,
    # determine culling, including buildings crossing a cell or tile edge.
    groups = defaultdict(lambda: defaultdict(list))
    for b in scene.B:
        i, j = np.floor((b["center"] - [scene.T.c, scene.T.f]) / cell).astype(int)
        groups[i // 2, j // 2][i, j].append(b)
    records, parents, regions = {}, [], []
    for (x, y), cells in sorted(groups.items()):
        children, limits, members = [], [], []
        for (i, j), buildings in sorted(cells.items()):
            g = GLB()
            uri = f"detail_{i}_{j}.glb"
            for b in buildings:
                records[b["pid"]] = dict(scene.add(g, b), tile=uri)
            members.extend(buildings)
            g.write(out / uri)
            limits.append(bounds(g))
            children.append(
                dict(
                    boundingVolume=dict(box=box(limits[-1])),
                    geometricError=0,
                    content=dict(uri=uri),
                )
            )
        coarse = overview(scene, members, records)
        uri = f"overview_{x}_{y}.glb"
        coarse.write(out / uri)
        region = union(limits + [bounds(coarse)])
        regions.append(region)
        error = max(
            3.0,
            max(
                float(b["roof"][:, :, 2].max() - b["zb"] - records[b["pid"]]["eave_m"])
                for b in members
            ),
        )
        parents.append(
            dict(
                boundingVolume=dict(box=box(region)),
                geometricError=error,
                content=dict(uri=uri),
                children=children,
            )
        )
    root_error = max(cell, max(p["geometricError"] for p in parents))
    root = dict(
        transform=scene.frame.transform(),
        boundingVolume=dict(box=box(union(regions))),
        refine="REPLACE",
        geometricError=root_error,
        children=parents,
    )
    doc = dict(asset=dict(version="1.1"), geometricError=root_error, root=root)
    (out / "tileset.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
    (out / "facades.json").write_text(json.dumps(records, indent=2, allow_nan=False))
    return records


def multipatch(parents, out, crs, records, layer="Buildings"):
    """Preserve the closed triangles. Do not turn a visualization shell into a survey solid."""
    db = out / "buildings.gdb"
    # TINZ maps to a polygon layer on GDAL 3.10. GeometryCollectionZ selects
    # esriGeometryMultiPatch for the sets of TINs decoded from type 31.
    subprocess.run(
        [
            "ogr2ogr",
            "-f",
            "OpenFileGDB",
            *(["-update"] if db.exists() else []),
            db,
            parents,
            "-nlt",
            "GEOMETRYCOLLECTIONZ",
            "-nln",
            layer,
            "-a_srs",
            crs.to_wkt(),
            "-lco",
            "XYSCALE=100000",
            "-lco",
            "ZSCALE=100000",
        ],
        check=True,
    )

    def sql(query):
        return subprocess.check_output(["ogrinfo", db, "-sql", query], text=True)

    definition = sql(f"GetLayerDefinition {layer}")
    if "esriGeometryMultiPatch" not in definition or "<HasZ>true" not in definition:
        raise ValueError("GDAL did not create a Z-enabled multipatch class")
    rows = sql(f"SELECT PARENT_ID FROM {layer} WHERE SHAPE IS NOT NULL")
    ids = [
        x.split(" = ", 1)[1]
        for x in rows.splitlines()
        if x.strip().startswith("PARENT_ID (String) = ")
    ]
    if sorted(ids) != sorted(records):
        raise ValueError("Multipatch read-back failed")


def fitted_layer(out, crs, fitted, records):
    """Use a separate layer so survey volumes, hashes and grades remain authoritative."""
    import tempfile
    from pathlib import Path

    from fast import Writer, put_mesh
    from partition import volume

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / "Fitted.shp"
        with Writer(str(path), shapeType=31) as w:
            w.field("PARENT_ID", "C", 35)
            w.field("FIT_STATE", "C", 12)
            w.field("REASON", "C", 60)
            for field in ("BEFORE_M", "AFTER_M", "VOL_M3"):
                w.field(field, "N", 22, 7)
            for uid, triangles in fitted.items():
                r = records[uid]["solid"]
                v = triangles.reshape(-1, 3)
                f = np.arange(len(v)).reshape(-1, 3)
                put_mesh(w, v, f)
                w.record(
                    uid,
                    r["status"],
                    r.get("reason", ""),
                    r.get("before_max_m"),
                    r.get("after_max_m"),
                    volume(v, f),
                )
        multipatch(path, out, crs, fitted, layer="Buildings_Fitted")
