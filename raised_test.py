"""Conditional repeatability of raised volumes after removing one quarter of the roof cells."""

import build, json, csv, argparse
from pathlib import Path
from collections import Counter
import shapefile
import shapely as sh
import numpy as np
from shapely.affinity import translate
from roofs import reconstruct, fit
from partition import partition
from tiles import Mosaic


def check(folder, cache, out):
    db = [json.loads(f.read_text()) for f in Path(cache).glob("*/info.json")]
    epsg = build.CRS.from_wkt((folder / "parents.prj").read_text()).to_epsg()
    if not db or any(r["epsg"] != epsg for r in db):
        raise ValueError("check cache and horizontal CRS")
    groups = {}
    with shapefile.Reader(str(folder / "piece_plans.shp")) as reader:
        for a in reader.iterShapeRecords():
            r = a.record
            groups.setdefault(r.PARENT_ID, []).append(
                (r, sh.geometry.shape(a.shape.__geo_interface__))
            )
    steps = {}
    with shapefile.Reader(str(folder / "joins.shp")) as reader:
        for a in reader.iterShapeRecords():
            if a.record.KIND == "STEP":
                steps[a.record.PARENT_ID] = np.array(a.shape.points)
    rows = []
    with shapefile.Reader(str(folder / "parents.shp")) as src:
        for a in src.iterShapeRecords():
            uid = a.record.PARENT_ID
            parts = groups[uid]
            original = [(r, g) for r, g in parts if r.KIND == "RAISED"]
            if not original:
                continue
            p = sh.union_all([g for r, g in parts if r.KIND != "RAISED"])
            xy = np.array(a.shape.points)
            z = np.array(a.shape.z)
            origin = np.floor(xy.min(0))
            # Duplicate XY on the walls, select the lower endpoint at each plan node.
            unique, inv = np.unique(xy, axis=0, return_inverse=True)
            basez = np.full(len(unique), np.inf)
            np.minimum.at(basez, inv.ravel(), z)
            grade = fit(np.c_[unique - origin, basez])
            roof = Mosaic(cache, db, p.bounds).query(p.bounds)
            roof = roof[(roof[:, 3] == 6) & sh.contains_xy(p, *roof[:, :2].T)]
            block = np.floor(roof[:, :2] / 0.8).astype("int64")
            mask = (block[:, 0] + 2 * block[:, 1]) % 4 == 0
            roof = roof[~mask].copy()
            roof[:, :2] -= origin
            roof = roof[np.lexsort((roof[:, 2], roof[:, 1], roof[:, 0]))]
            status = "NOT_REPEATED"
            pred = []
            try:
                poly = translate(p, *(-origin))
                v, f, n, stats = reconstruct(poly, roof, shared_grade=(grade, 0, 0))
                pieces, _ = partition(
                    v, f, n, roof[:, :3], steps[uid] - origin if uid in steps else None
                )
                pred = [
                    translate(r["plan"], *origin)
                    for r in pieces
                    if r["kind"] == "RAISED"
                ]
            except (
                ValueError,
                RuntimeError,
                sh.errors.GEOSException,
                np.linalg.LinAlgError,
            ):
                status = "REFIT_FAILED"
            # One-to-one matches by maximum plan intersection over union.
            seen = set()
            joined = {}
            for iou, i, j in sorted(
                [
                    (s.intersection(g).area / s.union(g).area, i, j)
                    for i, (_, s) in enumerate(original)
                    for j, g in enumerate(pred)
                ],
                reverse=True,
            ):
                if i in joined or j in seen:
                    continue
                joined[i] = iou
                seen.add(j)
            for i, (r, g) in enumerate(original):
                iou = joined.get(i, 0.0)
                rows.append(
                    dict(
                        PIECE_ID=r.PIECE_ID,
                        PARENT_ID=uid,
                        TEST="REPEATED" if iou >= 0.50 else status,
                        IOU=iou,
                        REMOVED=mask.mean(),
                        PLAN_M2=g.area,
                    )
                )
    build.csvfile(out, rows)
    print(Counter(r["TEST"] for r in rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    check(a.folder, a.cache, a.out)
