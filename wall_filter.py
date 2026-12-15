"""Reclassify near-vertical building returns (walls) so roof engines ignore them.

For every class 6 return, fit a local plane to its k nearest class 6 neighbours (PCA).
If the surface tilt exceeds --max-tilt degrees the point is moved to --wall-class
(default 64, user-definable in LAS 1.4; "64" always means "was class 6, wall").
Everything else in the file (points, order, scales, offsets, VLRs, EVLRs) is unchanged.

usage: python wall_filter.py IN_DIR OUT_DIR [--max-tilt 80] [--k 16] [--wall-class 64]
"""
import argparse, json, time
from pathlib import Path
import numpy as np, laspy
from scipy.spatial import cKDTree


def tilt_deg(xyz, k):
    tree = cKDTree(xyz)
    tilt = np.empty(len(xyz), np.float32)
    for s in range(0, len(xyz), 500_000):
        p = xyz[s:s + 500_000]
        _, idx = tree.query(p, k=k, workers=-1)
        nb = xyz[idx] - xyz[idx].mean(1, keepdims=True)
        w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb) / k)
        tilt[s:s + len(p)] = np.degrees(np.arccos(np.clip(np.abs(v[:, 2, 0]), 0, 1)))
    return tilt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--max-tilt", type=float, default=80.0)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--wall-class", type=int, default=64)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    report = {"max_tilt_deg": a.max_tilt, "k": a.k, "wall_class": a.wall_class, "tiles": {}}
    for f in sorted(src.glob("*.la[sz]")):
        out = dst / f.name
        if out.exists():
            raise FileExistsError(out)
        t0 = time.time()
        las = laspy.read(f)
        if las.header.point_format.id < 6 and a.wall_class > 31:
            raise ValueError(f"{f.name}: point format {las.header.point_format.id} cannot store class {a.wall_class}")
        cls = np.asarray(las.classification).copy()
        m = np.flatnonzero(cls == 6)
        xyz = np.column_stack([np.asarray(las.x)[m], np.asarray(las.y)[m], np.asarray(las.z)[m]])
        xyz -= xyz.min(0)
        wall = tilt_deg(xyz, a.k) > a.max_tilt
        cls[m[wall]] = a.wall_class
        las.classification = cls
        tmp = out.with_suffix(".partial" + out.suffix)
        las.write(tmp)
        with laspy.open(tmp) as chk:   # header read-back
            if chk.header.point_count != las.header.point_count:
                raise ValueError("point count changed")
        tmp.rename(out)
        report["tiles"][f.stem] = {"class6": int(len(m)), "walls": int(wall.sum()),
                                   "wall_pct": round(100 * wall.mean(), 2), "seconds": round(time.time() - t0, 1)}
        print(f.stem, report["tiles"][f.stem], flush=True)
    (dst / "wall_filter.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
