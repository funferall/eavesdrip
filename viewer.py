"""Write a standalone inspection viewer for selected solids and the original LAS returns."""

from pathlib import Path
import argparse, csv, json
import numpy as np
from tiles import Mosaic
from roofs import predict


def make(out, cache, d, howmany=18):
    summary = json.loads((d / "summary.json").read_text())
    inventory = [json.loads(f.read_text()) for f in Path(cache).glob("*/info.json")]
    m = Mosaic(
        cache,
        inventory,
        np.array(summary["owner"]["bounds"])
        + np.array([-1, -1, 1, 1]) * summary["halo_m"],
    )
    b = {
        a["id"]: a
        for a in csv.DictReader((d / "candidates.csv").open())
        if a.get("volume_m3")
    }
    tests = (
        {a["id"]: a for a in csv.DictReader((d / "withheld.csv").open())}
        if (d / "withheld.csv").exists()
        else {}
    )
    edges = (
        {a["id"]: a for a in csv.DictReader((d / "edge_test.csv").open())}
        if (d / "edge_test.csv").exists()
        else {}
    )
    ids = []

    def pick(cond, key, n=1):
        opts = [i for i, r in b.items() if i not in ids and cond(r)]
        ids.extend(sorted(opts, key=lambda i: key(b[i]))[:n])

    by_size = lambda r: -float(r["area_m2"])
    folder = d / "facades"
    wall = {}
    if (folder / "buildings.csv").exists():
        wall = {
            r["id"]: r
            for r in csv.DictReader((folder / "buildings.csv").open())
            if r["status"] == "SCENARIO"
        }
        # Start on the wall case study when this is the Northampton tile.
        example = "9be742cf5b6b625a5e8a"
        if example in wall and example in b:
            ids.append(example)
        pick(
            lambda r: r["id"] in wall
            and float(wall[r["id"]]["src_edges"]) > 0
            and float(r["area_m2"]) < 600,
            lambda r: -float(wall[r["id"]]["edge_frac"]),
            4,
        )
        pick(lambda r: r["id"] in wall, lambda r: -float(wall[r["id"]]["edge_frac"]), 1)
    pick(
        lambda r: tests.get(r["id"], {}).get("coupled") == "1"
        and tests[r["id"]]["result"] == "ok",
        lambda r: -int(tests[r["id"]]["n_hidden"]),
        2,
    )
    for kind in [
        "faceted",
        "patches",
        "adaptive",
        "gable",
        "hip4",
        "cross_gable",
        "plane",
        "mixed_TIN",
    ]:
        pick(
            lambda r: r["method"] == kind
            and float(r["area_m2"]) < 550
            and float(r["fit_p90_m"]) < 0.35,
            by_size,
        )
    pick(lambda r: float(r["area_m2"]) < 450, lambda r: -float(r["infill_m2"]), 2)
    pick(lambda r: float(r["area_m2"]) > 75, lambda r: -float(r["edgeveg"]), 2)
    pick(
        lambda r: float(r["area_m2"]) < 700,
        lambda r: -float(tests.get(r["id"], {}).get("mae_m") or 0),
        1,
    )
    pick(lambda r: float(r["area_m2"]) < 1700, by_size)
    pick(
        lambda r: 100 < float(r["area_m2"]) < 750,
        lambda r: abs(float(r["fit_p90_m"]) - 0.4),
        max(0, howmany - len(ids)),
    )
    ids = ids[:howmany]
    info = {}
    for line in (d / "meshes.jsonl").open():
        a = json.loads(line)
        if a["id"] not in ids:
            continue
        i = a["id"]
        r = b[i]
        V = np.array(a["xyz"])
        f = np.array(a["faces"])
        nt = a["roof_faces"]
        low = V.min(0)
        high = V.max(0)
        center = (low + high) / 2
        q = m.query((*low[:2] - 2, *high[:2] + 2))
        q = q[q[:, 3] != 2]
        if len(q) > 10000:
            q = q[np.random.default_rng(10).choice(len(q), 10000, replace=False)]
        inside = np.isfinite(predict(V, f, nt, q))
        q = q[inside | (q[:, 3] == 5)]
        a.update(
            xyz=np.round(V - center, 3).tolist(),
            pts=np.round(q - np.r_[center, 0], 2).tolist(),
            meta=r,
            test=tests.get(i),
            edge=edges.get(i),
            center=center.tolist(),
        )
        info[i] = a
    if (d / "masked.jsonl").exists():
        for line in (d / "masked.jsonl").open():
            obj = json.loads(line)
            if obj["id"] in info:
                target = info[obj["id"]]
                for key in ["xyz", "hidden"]:
                    obj[key] = (np.array(obj[key]) - target["center"]).round(3).tolist()
                target["masked"] = obj
    if wall:
        for line in (folder / "scenario_meshes.jsonl").open():
            obj = json.loads(line)
            i = obj["id"]
            if i not in info:
                continue
            obj["xyz"] = (np.array(obj["xyz"]) - info[i]["center"]).round(4).tolist()
            obj["stats"] = wall[i]
            obj["points"] = []
            info[i]["alt"] = obj
        used = {
            (r["id"], r["edge"]): r
            for r in csv.DictReader((folder / "edges.csv").open())
            if r["used"] == "1"
        }
        for line in (folder / "profiles.jsonl").open():
            obj = json.loads(line)
            i = obj["id"]
            k = (i, str(obj["edge"]))
            if i not in info or k not in used:
                continue
            r = used[k]
            t, dist, z, cl, source = np.array(obj["samples"]).T
            xy = (
                obj["center"] + t[:, None] * obj["axis"] + dist[:, None] * obj["normal"]
            )
            keep = abs(dist - float(r["inset_m"]) - float(r["slope"]) * t) <= 0.115
            pts = np.c_[xy, z][keep] - info[i]["center"]
            if not info[i]["alt"]["points"] or r["split"] == "sources":
                info[i]["alt"]["axis"] = obj["axis"]
            info[i]["alt"]["points"].extend(pts.round(3).tolist())
    if not info:
        raise ValueError("No meshes to display")
    template = (
        Path(__file__).with_name("viewer_template.html").read_text(encoding="utf8")
    )
    payload = dict(
        crs=summary["owner"]["epsg"],
        tile=summary["tile"],
        count=len(b),
        data=[info[i] for i in ids],
    )
    Path(out).write_text(
        template.replace(
            "/*PAYLOAD*/",
            json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c"),
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", default="Inspector.html")
    parser.add_argument("--count", type=int, default=18)
    a = parser.parse_args()
    make(a.out, a.cache, a.folder, a.count)
