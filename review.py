"""Compare original and regularized pieces with the same camera, in place."""

from pathlib import Path
import csv, json, argparse
import numpy as np
from roofs import fit
from tiles import Mosaic
import shapely as sh
from partition import graph_plan


def generate(old, new, cache, out):
    def read(name):
        with (new / name).open() as f:
            return [r for r in csv.DictReader(f) if r.get("decision") == "accepted"]

    def priority(r):
        if r["form"] == "GABLE":
            return 0
        if r["PARENT_ID"] == "a16d3dce09dcb70e45f7":
            return 1
        if float(r["pitch_deg"]) > 15:
            return 2
        return 3

    rows = (
        sorted(read("features_qa.csv"), key=priority)
        + sorted(
            read("roof_qa.csv"),
            key=lambda i: float(i["flat_before"]) - float(i["flat_after"]),
        )[:8]
    )
    if not rows:
        raise ValueError("No accepted candidates in this owner")
    ids = {r["PARENT_ID"] for r in rows}

    def get(root):
        with (root / "volumes.jsonl").open() as f:
            return {
                o["PARENT_ID"]: o for o in map(json.loads, f) if o["PARENT_ID"] in ids
            }

    prior, current = get(old), get(new)
    epsg = int(next(iter(current.values()))["GROUP_KEY"].split("_")[0][1:])
    db = [json.loads(p.read_text()) for p in Path(cache).glob("*/info.json")]
    examples = []
    for r in rows:
        key = r["PARENT_ID"]
        pid = r.get("PIECE_ID")

        def target(o):
            return next(
                t
                for t in o["pieces"]
                if pid is None or t["attributes"]["PIECE_ID"] == pid
            )

        a, b = prior[key], current[key]
        part = target(b)
        xyz = np.array(part["xyz"])
        n = part["attributes"]["ROOF_N"]
        ix = np.array(part["faces"])
        foot = graph_plan(xyz, ix[:n])
        center = (xyz.max(0) + xyz.min(0)) / 2
        if pid:
            c = fit(xyz[len(xyz) // 2 :] - center)
            yaw = np.arctan2(c[0], c[1]) - 0.48
            span = np.linalg.norm(np.ptp(xyz[:, :2], axis=0))
            span = max(4.7, span * 1.33)
        else:
            side = np.diff(
                np.array(foot.minimum_rotated_rectangle.exterior.coords), axis=0
            )
            dx, dy = side[np.argmax(np.linalg.norm(side, axis=1))]
            yaw = -np.arctan2(dy, dx) - 0.45
            span = 2 * np.linalg.norm(xyz - center, axis=1).max()

        def scene(o):
            def mesh(it):
                return dict(
                    v=np.round(np.array(it["xyz"]) - center, 5).tolist(),
                    f=it["faces"],
                    n=it["attributes"]["ROOF_N"],
                    hot=bool(pid and it["attributes"]["PIECE_ID"] == pid),
                )

            return [mesh(it) for it in o["pieces"]]

        pos = np.vstack([np.array(i["xyz"]) for i in b["pieces"]])
        extent = np.r_[pos[:, :2].min(0), pos[:, :2].max(0)]
        cloud = Mosaic(cache, [m for m in db if m["epsg"] == epsg], extent).query(
            extent
        )
        g = cloud[cloud[:, 3] == 6, :3]
        area = sh.union_all(
            [
                graph_plan(
                    np.array(i["xyz"]),
                    np.array(i["faces"])[: i["attributes"]["ROOF_N"]],
                )
                for i in a["pieces"]
                if i["attributes"]["KIND"] != "RAISED"
            ]
        )
        g = g[sh.contains_xy(area, *g[:, :2].T)]
        full = (pos.min(0) + pos.max(0)) / 2
        examples.append(
            dict(
                r=r,
                yaw=yaw,
                span=span,
                center=center.tolist(),
                full=(full - center).tolist(),
                width=2 * np.linalg.norm(pos - full, axis=1).max(),
                id=key,
                epsg=epsg,
                old=a["TOTAL_M3"],
                new=b["TOTAL_M3"],
                left=scene(a),
                right=scene(b),
                pts=np.round(g[:: max(1, len(g) // 8000)] - center, 3).tolist(),
            )
        )
    template = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    out.write_text(
        template.replace(
            "/*EXAMPLES*/", json.dumps(examples, separators=(",", ":"), allow_nan=False)
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "new", "cache", "out"):
        parser.add_argument(name, type=Path)
    generate(**vars(parser.parse_args()))
