"""Compare two exported pilots, including unchanged roofs. Distances in metres."""

import csv, json, argparse
from pathlib import Path
from collections import Counter
import numpy as np
from roof_lines import key
from fast import unique_rows


def lengths(v, t):
    """Visible within-piece triangle pairs by dihedral angle. Use horizontal length."""
    if len(t) < 2:
        return np.zeros(4)
    a, b, c = v[t].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1)[:, None]
    edges = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    order = np.lexsort(edges.T)
    i = np.flatnonzero((np.diff(edges[order], axis=0) == 0).all(1))
    l, r = order[i] % len(t), order[i + 1] % len(t)
    angle = np.degrees(np.arccos(np.clip((n[l] * n[r]).sum(1), -1, 1)))
    edge = edges[order[i]]
    length = np.linalg.norm(v[edge[:, 1], :2] - v[edge[:, 0], :2], axis=1)
    return np.array(
        [
            length.sum(),
            length[angle <= 0.5].sum(),
            length[(angle > 2) & (angle < 25)].sum(),
            length[angle >= 25].sum(),
        ]
    )


def retained_lines(old, new):
    """Repeat detections from the same roof_lines.py extractor, at identical XY."""
    import shapefile

    def read(folder):
        result = {}
        with shapefile.Reader(str(folder / "roof_lines.shp")) as records:
            for entry in records.iterShapeRecords():
                attr = entry.record
                xy = tuple(
                    sorted(tuple(round(c, 6) for c in p) for p in entry.shape.points)
                )
                result[attr.PIECE_ID, xy] = (
                    attr.KIND,
                    attr.FOLD_DEG,
                    float(np.linalg.norm(np.subtract(*xy))),
                )
        return result

    a, b = read(old), read(new)
    result = {}
    for kind in ("RIDGE", "VALLEY"):
        prior = {
            k: w
            for k, (label, angle, w) in a.items()
            if label == kind and angle >= 25 and w >= 0.35
        }
        retained = sum(w for k, w in prior.items() if k in b and b[k][0] == kind)
        result[kind] = dict(
            count=len(prior), old_m=sum(prior.values()), same_xy_kind_m=retained
        )
    return result


def run(old, new):
    with (new / "smooth_qa.csv").open() as stream:
        qa = list(csv.DictReader(stream))
    by_id = {r["PIECE_ID"]: r for r in qa}
    if len(by_id) != len(qa):
        raise ValueError("duplicate QA")
    totals = np.zeros((2, 4))
    changed = set()
    seen = set()
    delta, step = 0.0, 0.0
    moved = 0
    with (old / "volumes.jsonl").open() as x, (new / "volumes.jsonl").open() as y:
        for a, b in zip(map(json.loads, x), map(json.loads, y), strict=True):
            if a["GROUP_KEY"] != b["GROUP_KEY"] or a["STATUS"] != b["STATUS"]:
                raise ValueError("parent mismatch or order")
            delta = max(delta, abs(a["TOTAL_M3"] - b["TOTAL_M3"]))
            pieces = a["pieces"]
            hidden = set()
            pts = np.vstack([p["xyz"] for p in pieces])
            _, _, inv, n = unique_rows(pts)
            locked = n[inv] > 1
            offset = 0
            for p in pieces:
                if p["attributes"]["KIND"] == "RAISED":
                    k = p["attributes"]["ROOF_N"]
                    hidden.update(
                        map(key, np.array(p["xyz"])[np.array(p["faces"][k : 2 * k])])
                    )
            for p, q in zip(pieces, b["pieces"], strict=True):
                attr = p["attributes"]
                uid = attr["PIECE_ID"]
                if (
                    uid in seen
                    or p["faces"] != q["faces"]
                    or any(
                        attr[k] != q["attributes"][k]
                        for k in ("PIECE_ID", "PARENT_ID", "HOST_ID", "KIND", "ROOF_N")
                    )
                ):
                    raise ValueError("piece mismatch")
                seen.add(uid)
                u, v = np.array(p["xyz"]), np.array(q["xyz"])
                if not np.array_equal(u[:, :2], v[:, :2]):
                    raise ValueError("XY")
                moved_z = u[:, 2] != v[:, 2]
                t = np.array(p["faces"][: attr["ROOF_N"]])
                fixed = locked[offset : offset + len(u)].copy()
                offset += len(u)
                fixed[~np.isin(np.arange(len(u)), t)] = True
                if np.any(moved_z & fixed):
                    raise ValueError("join or base")
                step = max(step, abs(attr["VOL_M3"] - q["attributes"]["VOL_M3"]))
                if moved_z.any():
                    if by_id[uid]["decision"] != "accepted":
                        raise ValueError("unreported change")
                    changed.add(a["PARENT_ID"])
                    moved += 1
                if hidden and attr["KIND"] != "RAISED":
                    t = t[[key(tri) not in hidden for tri in u[t]]]
                totals[0] += lengths(u, t)
                totals[1] += lengths(v, t)
    if seen != set(by_id):
        raise ValueError("incomplete QA")
    scored = [r for r in qa if r["decision"] == "accepted" and int(r["audit"])]
    pts = sum(int(r["audit"]) for r in scored)
    out = dict(
        pieces=len(qa),
        changed_parents=len(changed),
        changed_pieces=moved,
        max_parent_m3=delta,
        max_piece_m3=step,
        decisions=Counter(r["decision"] for r in qa),
        audit_points=pts,
        audit_pieces=len(scored),
        audit_worse=sum(float(r["audit_new"]) > float(r["audit_old"]) for r in scored),
    )
    for i, name in enumerate(("old", "new")):
        out[name] = dict(
            zip(("all_m", "flat_m", "bend_m", "steep_m"), totals[i].tolist())
        )
        out[name]["audit_mae_m"] = (
            sum(int(r["audit"]) * float(r["audit_" + name]) for r in scored) / pts
            if pts
            else None
        )
    if all((folder / "roof_lines.shp").exists() for folder in (old, new)):
        out["strong_lines"] = retained_lines(old, new)
    text = json.dumps(out, indent=2)
    print(text)
    (new / "smooth_summary.json").write_text(text + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "new"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
