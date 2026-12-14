"""Measure the two meshes by the same local coplanarity rule, independent of plane proposals."""

from pathlib import Path
import argparse, csv, json
import numpy as np


def aligned(piece):
    v = np.array(piece["xyz"])
    t = np.array(piece["faces"][: piece["attributes"]["ROOF_N"]])
    a, b, c = v[t].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    area = normal[:, 2] / 2
    normal = normal / np.linalg.norm(normal, axis=1)[:, None]
    edges = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    keys = edges[:, 0] * len(v) + edges[:, 1]
    order = keys.argsort()
    adjacent = np.flatnonzero(np.diff(keys[order]) == 0)
    left, right = order[adjacent] % len(t), order[adjacent + 1] % len(t)
    near = (normal[left] * normal[right]).sum(1) > np.cos(np.radians(0.5))
    return float(area[np.unique(np.r_[left[near], right[near]])].sum() / area.sum())


def run(old, new):
    with (new / "arrangement_qa.csv").open() as f:
        rows = {
            r["PARENT_ID"]: r
            for r in csv.DictReader(f)
            if r.get("decision") == "accepted"
        }
    for folder, field in [(old, "prior_fraction"), (new, "final_fraction")]:
        seen = set()
        with (folder / "volumes.jsonl").open() as stream:
            for o in map(json.loads, stream):
                key = o["PARENT_ID"]
                if key not in rows:
                    continue
                if key in seen:
                    raise ValueError("Duplicate parent")
                seen.add(key)
                (host,) = [i for i in o["pieces"] if i["attributes"]["KIND"] == "CORE"]
                rows[key][field] = aligned(host)
        if seen != set(rows):
            raise ValueError("Missing comparison parent")
    with (new / "coplanarity.csv").open("x", newline="") as f:
        w = csv.DictWriter(
            f,
            ["PARENT_ID", "strategy", "prior_fraction", "final_fraction"],
            extrasaction="ignore",
        )
        w.writeheader()
        w.writerows(rows.values())
    if rows:
        print(
            "Mean fraction by host",
            *[
                np.mean([r[field] for r in rows.values()])
                for field in ["prior_fraction", "final_fraction"]
            ]
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["old", "new"]:
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
