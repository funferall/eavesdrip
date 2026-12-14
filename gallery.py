"""Build a synchronized standalone before/after viewer from two outputs."""

import argparse, csv, json
import numpy as np
from pathlib import Path
from tiles import Mosaic
import shapely as sh
import shapefile


def load_csv(root, name):
    return {
        r["id"]: r
        for f in sorted(root.rglob(name + ".csv"))
        for r in csv.DictReader(f.open())
        if r["id"]
    }


def meshes(root, name, ids):
    result = {}
    for f in sorted(root.rglob(name + ".jsonl")):
        for obj in map(json.loads, f.open()):
            key = obj.get("parent", obj["id"])
            if key in ids:
                result.setdefault(key, []).append(obj)
    return result


def make(root, old, cache, out):
    owners = [json.loads(f.read_text()) for f in root.rglob("summary.json")]
    tables = load_csv(root, "candidates")
    base = load_csv(old, "candidates")
    steps = load_csv(root, "steps")
    hold = load_csv(root, "step_holdout")
    tests = load_csv(root, "withheld")
    db = [json.loads(f.read_text()) for f in Path(cache).glob("*/info.json")]

    def eligible(i):
        return (
            i in base
            and base[i].get("volume_m3")
            and float(tables[i].get("area_m2") or 0) < 1600
        )

    choices = [
        i
        for i in tables
        if eligible(i) and tables[i].get("method") in ("faceted", "adaptive", "patches")
    ]
    splits = [i for i in steps if steps[i]["status"] == "PARTS" and eligible(i)]
    ids = []

    def pick(options, key, count):
        ids.extend(sorted([i for i in options if i not in ids], key=key)[:count])

    for i in [
        "13bd285947aada180656",
        "1a34fb7a4a1767b7df22",
        "8cabdb5ffc9cc22fc4a4",
        "4f0e882abc8eebd26d99",
        "385c0cab12e31aac97cc",
    ]:
        if i in splits or i in choices:
            ids.append(i)
    for k in ["faceted", "adaptive", "patches"]:
        pick(
            [i for i in choices if tables[i]["method"] == k and i not in splits],
            lambda i: float(tables[i]["roof_nt"]) / float(tables[i]["previous_nt"]),
            4,
        )
    pick(splits, lambda i: float(steps[i]["after_m"]), 5)
    pick(
        [i for i in splits if hold.get(i, {}).get("status") == "NO_LINE"],
        lambda i: -float(steps[i]["length_m"]),
        2,
    )
    if not ids:
        raise ValueError("No joint examples")
    new = meshes(root, "meshes", ids)
    prior = meshes(old, "meshes", ids)
    parts = meshes(root, "part_meshes", ids)
    outlines = {}
    for f in root.rglob("outlines.shp"):
        with shapefile.Reader(str(f)) as reader:
            for rec in reader.iterShapeRecords():
                uid = rec.record.BID
                if uid in ids:
                    outlines[uid] = sh.geometry.shape(rec.shape.__geo_interface__)
    examples = []
    for i in ids:
        contact = i in parts
        left = new[i] if contact else prior[i]
        right = parts[i] if contact else new[i]
        V = np.array(left[0]["xyz"])
        center = (V.min(0) + V.max(0)) / 2

        def model(a):
            return dict(
                v=(np.array(a["xyz"]) - center).round(4).tolist(),
                f=a["faces"],
                n=a["roof_faces"],
            )

        q = Mosaic(cache, db, outlines[i].bounds).query(outlines[i].bounds)
        q = q[(q[:, 3] == 6) & sh.contains_xy(outlines[i], q[:, 0], q[:, 1]), :3]
        if len(q) > 8000:
            q = q[np.random.default_rng(9).choice(len(q), 8000, replace=False)]
        examples.append(
            dict(
                id=i,
                center=center.round(2).tolist(),
                left=list(map(model, left)),
                right=list(map(model, right)),
                pts=(q - center).round(3).tolist(),
                method=tables[i]["method"],
                volume=float(tables[i]["volume_m3"]),
                prev=float(base[i]["volume_m3"]),
                step=steps[i] if contact else None,
                hold=hold.get(i),
                test=tests.get(i),
            )
        )
    temp = Path(__file__).with_name("gallery.html").read_text(encoding="utf8")
    Path(out).write_text(
        temp.replace(
            "/*EXAMPLES*/",
            json.dumps(examples, separators=(",", ":")).replace("<", "\\u003c"),
        ).replace("/*EPSG*/", str(owners[0]["owner"]["epsg"])),
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default="Geometry.html")
    args = p.parse_args()
    make(args.folder, args.old, args.cache, args.out)
