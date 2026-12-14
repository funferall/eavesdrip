"""Export one fixed area of staged class 2/6 observations in stable order for Roofer."""

import build
import argparse, json
from pathlib import Path
import numpy as np
import laspy
from pyproj import CRS
import shapely as sh
from tiles import Mosaic


def export(cache, bounds, out):
    if out.exists():
        raise FileExistsError(out)
    db = [json.loads(f.read_text()) for f in sorted(cache.glob("*/info.json"))]
    if len({m["crs"] for m in db}) != 1:
        raise ValueError("one acquisition CRS required")
    m = Mosaic(cache, db, bounds)
    if not m.cover.buffer(0.001).covers(sh.box(*bounds)):
        raise ValueError("missing input coverage")
    x, y, X, Y = bounds
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.offsets = np.array([np.floor(x), np.floor(y), 0.0])
    header.scales = np.full(3, 0.001)
    header.add_crs(CRS.from_wkt(db[0]["crs"]))
    count = 0
    with laspy.open(out, mode="w", header=header) as dst:
        for low in np.arange(y, Y, 16.0):
            high = min(low + 16, Y)
            q = m.query([x, low, X, high])
            q = q[((q[:, 3] == 2) | (q[:, 3] == 6)) & ((q[:, 1] < high) | (high == Y))]
            if not len(q):
                continue
            q = q[np.lexsort((q[:, 3], q[:, 2], q[:, 0], q[:, 1]))]
            pts = laspy.ScaleAwarePointRecord.zeros(len(q), header=header)
            pts.x, pts.y, pts.z = q[:, :3].T
            pts.classification = q[:, 3].astype("uint8")
            pts.return_number[:] = 1
            pts.number_of_returns[:] = 1
            dst.write_points(pts)
            count += len(q)
    print(count, "working points")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("bounds", nargs=4, type=float)
    a = p.parse_args()
    export(a.cache, a.bounds, a.out)
