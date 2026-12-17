"""Cut one merged eavesdrip solid into separate buildings.

usage: python fix_split.py WORKSPACE KEY [--name split] [--by roofprints|parcels]
          [--drop-outside 1.0] [--min-overlap 0.5]

Each part of the plan goes to the nearest roofprint (or parcel). With roofprints,
plan areas farther than --drop-outside m from every roofprint are removed (tree
lobes, fragments); use 0 to keep everything. The roof surface inside each piece
is eavesdrip's own; only vertical cuts are added.
Output: WORKSPACE/fixes/KEY/NAME/after_*.obj, regions.json, metrics.json.
"""

import argparse, json, shutil
from pathlib import Path

import numpy as np
import shapely as sh

from common import (base, from_manifold, jdump, manifold_ok, polygonize, prism, score, to_manifold,
                    volume, write_obj, ws_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ws", type=Path)
    ap.add_argument("key")
    ap.add_argument("--name", default="split")
    ap.add_argument("--by", choices=["roofprints", "parcels"], default="roofprints")
    ap.add_argument("--drop-outside", type=float, default=1.0)
    ap.add_argument("--min-overlap", type=float, default=0.5,
                    help="roofprints: share of the roofprint inside the plan; parcels: share of plan area x 0.1")
    a = ap.parse_args()
    ws = ws_path(a.ws)
    B = base(ws)
    plan = B["plans"][a.key]
    V, F = B["meshes"][a.key]
    if a.by == "roofprints":
        srcs = [r for r in B["roofprints"] if r["geom"].intersects(plan)
                and r["geom"].intersection(plan).area >= a.min_overlap * r["geom"].area and r["geom"].area >= 15]
        labels = [f"roofprint {r['id']}" for r in srcs]
    else:
        srcs = [p for p in B["parcels"] if p["geom"].intersection(plan).area >= max(15.0, 0.1 * a.min_overlap * plan.area)]
        labels = [f"parcel {p['id']} {p['addr']}" for p in srcs]
    if len(srcs) < 2:
        raise SystemExit(f"only {len(srcs)} {a.by} qualify; nothing to split")
    # Address of each piece from the parcel holding most of its source shape.
    for i, s in enumerate(srcs):
        best = max(B["parcels"], key=lambda p: p["geom"].intersection(s["geom"]).area)
        if best["geom"].intersection(s["geom"]).area > 0 and best["addr"]:
            labels[i] += f" | {best['addr']}"

    cell = 0.25
    xmin, ymin, xmax, ymax = plan.bounds
    xs = np.arange(np.floor(xmin), np.ceil(xmax), cell) + cell / 2
    ys = (np.arange(np.ceil(ymax), np.floor(ymin), -cell) - cell / 2)
    X, Y = np.meshgrid(xs, ys)
    inside = sh.contains_xy(plan.buffer(0.3), X, Y)
    pts = sh.points(X[inside], Y[inside])
    D = np.stack([sh.distance(s["geom"], pts) for s in srcs])
    lab = np.full(X.shape, -1)
    near = D.argmin(0)
    if a.by == "roofprints" and a.drop_outside > 0:
        near = np.where(D.min(0) > a.drop_outside, -1, near)
    lab[inside] = near
    x0, y0 = xs[0] - cell / 2, ys[0] + cell / 2
    regions, taken = [], sh.Polygon()
    for i in range(len(srcs)):
        g = polygonize(lab == i, x0, y0, cell, simplify=0.25).intersection(plan).difference(taken)
        g = sh.make_valid(g)
        parts = [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area >= 4]
        if not parts:
            continue
        g = sh.MultiPolygon(parts) if len(parts) > 1 else parts[0]
        taken = taken.union(g)
        regions.append((labels[i], g))
    dropped = plan.difference(taken).area

    c = plan.centroid
    origin = np.array([np.floor(c.x), np.floor(c.y), np.floor(V[:, 2].min())])
    M = to_manifold(V, F, origin)
    if not manifold_ok(M):
        raise SystemExit(f"source solid is not manifold: {M.status()}")
    out = ws / "fixes" / a.key / a.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    z0, z1 = V[:, 2].min() - 1, V[:, 2].max() + 1
    pieces, regs, ok = [], [], True
    for label, g in regions:
        cut = M ^ prism(g, z0, z1, origin)
        ok &= manifold_ok(cut)
        if cut.is_empty():
            continue
        Vp, Fp = from_manifold(cut, origin)
        k = len(pieces)
        write_obj(out / f"after_{k}.obj", Vp, Fp)
        pieces.append((Vp, Fp))
        regs.append(dict(label=label, area_m2=round(g.area, 1), volume_m3=round(volume(Vp, Fp), 1),
                         wkt=g.wkt, **score([(Vp, Fp)], g, B["top"])))
    jdump(out / "regions.json", regs)
    before = score([(V, F)], plan, B["top"], B["dem"])
    after = score(pieces, plan, B["top"], B["dem"])
    m = dict(key=a.key, fix=a.name, method="split", by=a.by, drop_outside=a.drop_outside,
             pieces=len(pieces), manifold=bool(ok), volume_before_m3=round(volume(V, F), 1),
             volume_after_m3=round(sum(volume(*p) for p in pieces), 1), dropped_m2=round(dropped, 1),
             before=before, after=after)
    jdump(out / "metrics.json", m)
    for i, r in enumerate(regs):
        print(f"  piece {i}: {r['area_m2']} m2, mae {r.get('mae_m')} m  {r['label'][:90]}")
    print(f"{len(pieces)} pieces, manifold={ok}, dropped {dropped:.1f} m2, volume {m['volume_before_m3']} -> "
          f"{m['volume_after_m3']} m3, MAE {before.get('mae_m')} -> {after.get('mae_m')} m\n-> {out}")


if __name__ == "__main__":
    main()
