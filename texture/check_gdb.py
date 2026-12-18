"""Optional per-triangle read-back using GDAL Python bindings, NumPy and SciPy."""

import argparse
import json
from pathlib import Path

import numpy as np
from osgeo import ogr
from scipy.spatial import cKDTree


def triangles(g):
    if g.GetGeometryName() in ("TRIANGLE", "POLYGON"):
        ring = g.GetGeometryRef(0).GetPoints()
        if len(ring) != 4 or g.GetGeometryCount() != 1 or ring[0] != ring[-1]:
            raise ValueError("Expected a single closed triangular ring")
        yield ring[:3]
    elif g.GetGeometryCount():
        for i in range(g.GetGeometryCount()):
            yield from triangles(g.GetGeometryRef(i))
    else:
        raise ValueError("Missing or unexpected triangle geometry")


def compare(src, db):
    """Match oriented triangles per parent. Allow a different first vertex."""
    ogr.UseExceptions()
    shp = ogr.Open(str(src))
    gdb = ogr.Open(str(db))
    a = shp.GetLayer(0)
    b = gdb.GetLayerByName("Buildings")
    index = {row.GetField("PARENT_ID"): row.GetFID() for row in b}
    if not len(index) == len(a) == len(b):
        raise ValueError("Missing or repeated IDs")
    worst = 0.0
    total = 0
    for row in a:
        uid = row.GetField("PARENT_ID")
        feature = b.GetFeature(index.pop(uid))
        original = np.array(list(triangles(row.GetGeometryRef())))
        stored = np.array(list(triangles(feature.GetGeometryRef())))
        if len(original) != len(stored) or not len(original):
            raise ValueError(f"Triangle count mismatch for {uid}")
        tree = cKDTree(stored.reshape(-1, 9))
        queries = [
            tree.query(np.roll(original, i, axis=1).reshape(-1, 9), p=np.inf)
            for i in range(3)
        ]
        distances, ids = map(np.stack, zip(*queries))
        best = distances.argmin(axis=0)
        chosen = ids[best, np.arange(len(original))]
        delta = float(distances.min(axis=0).max())
        if delta > 1e-5 or len(np.unique(chosen)) != len(original):
            raise ValueError(
                f"Expected one-to-one oriented triangles within 0.00001 m for {uid}, got max error {delta}"
            )
        worst = max(worst, delta)
        total += len(stored)
    return dict(buildings=len(a), triangles=total, max_axis_error_m=worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parents", type=Path)
    parser.add_argument("gdb", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.parents, args.gdb), indent=2))
