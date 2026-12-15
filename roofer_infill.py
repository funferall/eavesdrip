"""Experimental proxy points for large internal gaps. Keep this LAS separate from observations."""

import build
import argparse, json
from pathlib import Path
import laspy, numpy as np, shapely as sh
from scipy.spatial import cKDTree
from roofer_trial import outlines, hidden
from roofer_score import surface, v7
from tiles import Mosaic
from canopy import predict


def infill(root, cache, eaves, source, out, masked, legacy=False):
    for path in (out, out.with_suffix(".csv")):
        if path.exists():
            raise FileExistsError(path)
    plans = outlines(root)
    masks = None
    if masked:
        disks = np.array(list(json.loads((root / "holes.json").read_text()).values()))
        masks = cKDTree(disks[:, :2])
    meta = [json.loads(p.read_text()) for p in cache.glob("*/info.json")]
    if len({r["epsg"] for r in meta}) != 1:
        raise ValueError("one CRS required")
    boxes = np.array([r["bounds"] for r in meta])
    m = Mosaic(cache, meta, np.r_[boxes[:, :2].min(0), boxes[:, 2:].max(0)])
    generated = []
    stats = []
    with (eaves / "volumes.jsonl").open() as fp:
        for obj in map(json.loads, fp):
            uid = obj["PARENT_ID"]
            if "failure" in obj:
                continue
            p = plans[uid]
            cloud = m.query(p.bounds)
            points = cloud[cloud[:, 3] == 6, :3]
            if not legacy:
                points = points[sh.contains_xy(p, *points[:, :2].T)]
            if masked:
                points = points[~hidden(points[:, :2], masks, disks)]
            if len(points) < 30:
                continue
            inside = p.buffer(-0.65)
            if inside.is_empty:
                continue
            x, y, X, Y = inside.bounds
            # Deterministic grid. No mask location is used for selecting cells.
            xy = np.stack(
                np.meshgrid(
                    np.arange(np.ceil(x * 3), X * 3) / 3,
                    np.arange(np.ceil(y * 3), Y * 3) / 3,
                ),
                axis=-1,
            ).reshape(-1, 2)
            xy = xy[sh.contains_xy(inside, *xy.T)]
            limit = 3.25 if legacy else 5.0
            dist = cKDTree(points[:, :2]).query(xy, distance_upper_bound=limit)[0]
            xy = xy[(dist > 0.70) & (dist < limit)]
            if not len(xy):
                continue
            z = surface(*v7(obj), xy)
            flags = {}
            if not legacy:
                z, method = predict(
                    points,
                    xy,
                    z,
                    cloud[cloud[:, 3] == 5, :3],
                    cloud[cloud[:, 3] == 2, :3],
                )
                flags = {
                    k: int((method == k).sum())
                    for k in ("canopy", "plane", "v7", "skip")
                }
            take = np.isfinite(z)
            if not take.any():
                continue
            generated.append(np.c_[xy[take], z[take]])
            stats.append(dict(PARENT_ID=uid, synthetic=int(take.sum()), **flags))
    if not generated:
        print("No eligible gaps. Omit the proxy LAS from both native runs.")
        return
    xyz = np.vstack(generated)
    with laspy.open(source) as src:
        # Create a clean header rather than inheriting a spatial index.
        header = laspy.LasHeader(point_format=6, version="1.4")
        header.offsets = src.header.offsets
        header.scales = src.header.scales
        header.add_crs(src.header.parse_crs())
    data = laspy.LasData(header)
    data.x, data.y, data.z = xyz.T
    data.classification[:] = 6
    data.synthetic[:] = 1
    data.return_number[:] = 1
    data.number_of_returns[:] = 1
    data.write(out)
    build.csvfile(out.with_suffix(".csv"), stats)
    print(len(xyz), "synthetic points across", len(stats), "parents")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "cache", "eaves", "source", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--masked", action="store_true")
    p.add_argument("--legacy", action="store_true", help="Use V7-only infill")
    infill(**vars(p.parse_args()))
