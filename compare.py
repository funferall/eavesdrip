"""Compare owner splits and paired reconstruction errors on the same input."""

import argparse, csv, json, hashlib
from pathlib import Path
import numpy as np


def keyed(root, name):
    out = {}
    for f in sorted(root.rglob(name)):
        for r in csv.DictReader(f.open()):
            if name == "candidates.csv" and not r["volume_m3"]:
                continue
            key = (r["id"], r["edge"]) if name == "edges.csv" else r["id"]
            if key in out:
                raise ValueError("duplicate " + str(key))
            out[key] = r
    return out


def hashes(root, name):
    out = {}
    for f in root.rglob(name):
        for line in f.open("rb"):
            key = json.loads(line)["id"]
            if key in out:
                raise ValueError("duplicate " + key)
            out[key] = hashlib.sha256(line.strip()).hexdigest()
    return out


def compare(a, b):
    return dict(
        first=len(a),
        second=len(b),
        unmatched=len(a.keys() ^ b.keys()),
        different=sum(a[i] != b[i] for i in a.keys() & b.keys()),
    )


def summary(root, split=None, old=None):
    data = {}
    c = keyed(root, "candidates.csv")
    if split:
        for name in ["meshes.jsonl", "scenario_meshes.jsonl", "edges.csv"]:
            func = keyed if name.endswith("csv") else hashes
            a, b = func(root, name), func(split, name)
            data[name] = compare(a, b)
            if name == "meshes.jsonl":
                bounds = [
                    json.loads(f.read_text())["owner"]["bounds"]
                    for f in split.rglob("summary.json")
                ]

                def cross(r):
                    return any(
                        float(r["xmin"]) < x < float(r["xmax"])
                        or float(r["ymin"]) < y < float(r["ymax"])
                        for x, y, _, _ in bounds
                    )

                ids = [i for i in c if cross(c[i])]
                data["seams"] = dict(
                    n=len(ids), exact=sum(a[i] == b.get(i) for i in ids)
                )
    if old:
        first = keyed(old, "candidates.csv")
        a, b = [keyed(p, "withheld.csv") for p in [old, root]]
        assert a and set(a) == set(b)
        for k in a:
            assert all(
                a[k][col] == b[k][col] for col in ["cx", "cy", "radius_m", "n_hidden"]
            )
        for group in ["all", "hip4"]:
            ids = [k for k in a if group == "all" or first[k]["method"] == group]
            both = [k for k in ids if a[k]["result"] == b[k]["result"] == "ok"]
            x, y = [np.array([float(w[k]["mae_m"]) for k in both]) for w in (a, b)]
            data[group] = dict(
                n=len(ids),
                both=len(both),
                v1=np.percentile(x, [50, 90]).tolist(),
                v2=np.percentile(y, [50, 90]).tolist(),
                better=int((y < x - 0.00001).sum()),
                worse=int((y > x + 0.00001).sum()),
                coupled=sum(b[k]["coupled"] == "1" for k in both),
            )
    w = [r for r in keyed(root, "buildings.csv").values() if r["status"] == "SCENARIO"]
    if w:
        data["walls"] = {
            col: np.percentile([float(r[col]) for r in w], [10, 50, 90]).tolist()
            for col in ["edge_frac", "delta_pct"]
        }
        data["walls"].update(
            repeated=sum(int(r["src_edges"]) > 0 for r in w),
            used=sum(int(r["used"]) for r in w),
            full=sum(float(r["edge_frac"]) > 0.99999 for r in w),
            repeated_edges=sum(int(r["src_edges"]) for r in w),
        )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--old", type=Path)
    args = parser.parse_args()
    print(json.dumps(summary(args.folder, args.split, args.old), indent=2))
