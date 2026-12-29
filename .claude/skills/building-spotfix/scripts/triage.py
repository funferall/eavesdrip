"""Score every building and list spot-fix candidates.

usage: python triage.py WORKSPACE [--limit 40]

Writes WORKSPACE/scores.csv (every building), WORKSPACE/candidates.csv (flagged
buildings and missed roofprints, worst first) and prints the top of the list.
Error = model top vs LiDAR class 6 top on 0.5 m cells inside the plan.
Column `queue`: rule = rebuilt and judged by rule_policy.py, auto = clean split (auto_split.py),
none = recorded only (missed roofprint with a sloped top, outside the data, demolished...).
Only buildings mostly inside the town (its parcels) are flagged.
"""

import argparse, csv
from pathlib import Path

import numpy as np
import shapely as sh

from common import base, roof_shape, score, ws_path

# A fitted sloped roof can beat a merely mediocre one, so sloped roofs are tried from here
# (flat tiers from 1 m). rule_policy.py still wants a clear gain before it keeps one.
SLOPED_MAE = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ws", type=Path)
    ap.add_argument("--limit", type=int, default=40)
    a = ap.parse_args()
    ws = ws_path(a.ws)
    B = base(ws)
    plans, attrs, meshes = B["plans"], B["attrs"], B["meshes"]
    rps, parcels = B["roofprints"], B["parcels"]
    town = B.get("town")
    if town is not None and not town.is_empty:
        sh.prepare(town)
    rp_tree = sh.STRtree([r["geom"] for r in rps])
    pa_tree = sh.STRtree([p["geom"] for p in parcels])
    plan_ids = [b for b in plans if b in meshes]
    xmin, ymin, xmax, ymax = B["bounds"]
    owner = sh.box(xmin, ymin, xmax, ymax)

    def majority_parcel(g):
        best, area = None, 0.0
        for i in pa_tree.query(g, predicate="intersects"):
            ar = parcels[i]["geom"].intersection(g).area
            if ar > area:
                best, area = i, ar
        return best, area

    rows = []
    for bid in plan_ids:
        p = plans[bid]
        in_town = p.intersection(town).area / p.area if town is not None and not town.is_empty else 1.0
        s = score([meshes[bid]], p, B["top"], B["dem"])
        shape = roof_shape(p, B["top"], B["dem"])
        hits = [rps[i] for i in rp_tree.query(p, predicate="intersects")]
        inside = [r for r in hits if r["geom"].intersection(p).area >= 0.5 * r["geom"].area and r["geom"].area >= 15]
        pas = [parcels[i] for i in pa_tree.query(p, predicate="intersects")]
        big = [q for q in pas if q["geom"].intersection(p).area >= max(15.0, 0.08 * p.area)]
        addr = "; ".join(sorted({q["addr"] for q in big if q["addr"]}))[:120]
        stories = max([q["stories"] for q in big if q["stories"]] or [0])
        outside = p.difference(sh.union_all([r["geom"] for r in hits]).buffer(1.0)).area if hits else p.area
        r = dict(key=bid, kind="building", source=attrs[bid].get("SOURCE"), plan_m2=round(p.area, 1),
                 in_town=round(in_town, 2), n_roofprints=len(inside), n_parcels=len(big),
                 outside_roofprints_m2=round(outside, 1), stories=stories, address=addr,
                 x=round(p.centroid.x, 1), y=round(p.centroid.y, 1), **s, **shape)
        issues, fix, queue = [], "", "none"
        mae = s.get("mae_m", 0.0)
        h = s.get("roof_agl_max_m", 0.0)
        if in_town >= 0.5:
            if mae >= 1.0:
                issues.append("tall_bad_roof" if h >= 18 and mae >= 1.2 else "bad_roof")
                if shape["grid_cover"] < 0.95:
                    issues.append("outside_lidar")
                    fix = "none(outside lidar)"
                elif shape["sloped_frac"] > 0.35:
                    issues.append("sloped")
                    fix, queue = "slopes", "rule"
                else:
                    fix, queue = "tiers", "rule"
            if len(inside) >= 2 and len(big) >= 2:
                issues.append("merged")
                maj = [majority_parcel(rp["geom"]) for rp in inside]
                distinct = len({m[0] for m in maj if m[0] is not None})
                strong = all(m[0] is not None and m[1] >= 0.6 * rp["geom"].area for m, rp in zip(maj, inside))
                if (not fix and strong and distinct == len(inside) and outside <= 0.15 * p.area and mae < 0.8):
                    fix, queue = "auto_split", "auto"
                elif not fix:
                    fix, queue = "split", "rule"
            if not fix and mae >= SLOPED_MAE and shape["sloped_frac"] > 0.35 and shape["grid_cover"] >= 0.95:
                issues.append("sloped_roof")
                fix, queue = "slopes", "rule"
            if outside > max(25.0, 0.15 * p.area) and hits:
                issues.append("outside_roofprints")
            if p.area < 40 and not hits:
                issues.append("tiny_no_roofprint")
        r["issues"] = "|".join(issues)
        r["suggested_fix"] = fix
        r["queue"] = queue
        r["severity"] = round(mae * np.sqrt(p.area) + (10 * (len(inside) - 1) if "merged" in issues else 0), 1)
        rows.append(r)

    # Roofprints in this owner tile that no plan (own or neighbours') covers.
    cov = sh.union_all([plans[b] for b in plan_ids] + list(B.get("other_plans", [])))
    dem, dsm, top = B["dem"], B["dsm"], B["top"]
    for rp in rps:
        g = rp["geom"]
        if g.area < 30 or not owner.contains(g.centroid):
            continue
        covered = g.intersection(cov).area / g.area
        if covered >= 0.2:
            continue
        r0, r1, c0, c1 = dsm.window(g.bounds)
        X, Y = dsm.centres(r0, r1, c0, c1)
        m = sh.contains_xy(g, X, Y)
        if m.sum() < 8:
            continue
        agl = (dsm.a[r0:r1, c0:c1] - dem.a[r0:r1, c0:c1])[m]
        if not np.isfinite(agl).any():
            continue
        tall = float(np.nanmean(agl > 2.5))
        six = float(np.isfinite(top.a[r0:r1, c0:c1][m]).mean())
        shape = roof_shape(g, dsm, dem)
        queue = "none"
        if tall < 0.5:
            why, fix = "missed_no_height(demolished?)", "none"
        else:
            why = "missed_tall_not_class6" if six < 0.3 else "missed_with_class6"
            if shape["sloped_frac"] > 0.35:
                fix = "none(sloped: check by hand)"  # tree crowns fit sloped roofs well
                why += "|sloped"
            else:
                fix, queue = "extrude", "rule"
        pas = [parcels[i] for i in pa_tree.query(g, predicate="intersects")]
        addr = "; ".join(sorted({q["addr"] for q in pas if q["addr"] and q["geom"].intersection(g).area > 0.3 * g.area}))[:120]
        rows.append(dict(key="RP" + str(rp["id"]), kind="missed_roofprint", source="", plan_m2=round(g.area, 1),
                         in_town=1.0, n_roofprints=1, n_parcels=len(pas), address=addr, x=round(g.centroid.x, 1),
                         y=round(g.centroid.y, 1), issues=why, suggested_fix=fix, queue=queue,
                         lidar_cover=round(six, 3), tall_frac=round(tall, 3),
                         roof_agl_max_m=round(float(np.nanquantile(agl, 0.9)), 2), **shape,
                         severity=round(float(np.sqrt(g.area) * 3 * tall), 1)))

    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with (ws / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(r for r in rows if r["kind"] == "building")
    cand = sorted((r for r in rows if r["issues"]), key=lambda r: -r["severity"])
    with (ws / "candidates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(cand)
    b = [r for r in rows if r["kind"] == "building"]
    maes = np.array([r.get("mae_m", np.nan) for r in b], float)
    q = {k: sum(r["queue"] == k for r in cand) for k in ("rule", "auto", "none")}
    print(f"{len(b)} buildings ({sum(r['in_town'] >= 0.5 for r in b)} in town), median MAE {np.nanmedian(maes):.2f} m, "
          f"{np.sum(maes > 1)} over 1 m; {len(cand)} candidates: {q['rule']} rule, {q['auto']} auto, {q['none']} none")
    for r in cand[: a.limit]:
        print(f"{r['key']:<24} {r['issues']:<36} fix={r['suggested_fix']:<12} q={r['queue']:<5} mae={r.get('mae_m', '')!s:<6} "
              f"h={r.get('roof_agl_max_m', '')!s:<6} m2={r['plan_m2']:<8} rp={r['n_roofprints']} "
              f"par={r['n_parcels']} {r['address'][:40]}")


if __name__ == "__main__":
    main()
