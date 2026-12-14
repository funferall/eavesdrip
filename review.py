"""Compare original and regularized pieces with the same camera, in place."""

from pathlib import Path
import csv, json, argparse
import numpy as np
from roofs import fit
from tiles import Mosaic
import shapely as sh
from partition import graph_plan


def generate(old, new, cache, out, arrange=False, smooth=False):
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
    if arrange:
        options = read("arrangement_qa.csv")

        def gain(r):
            return float(r.get("crease_after") or 0) - float(
                r.get("crease_before") or 0
            )

        def improvement(r):
            return float(r["audit_old"]) - float(r["audit_new"])

        rows = []
        for group in [
            sorted(options, key=gain, reverse=True)[:6],
            [r for r in options if r["strategy"] == "full"][:4],
            sorted([r for r in options if int(r["caps"])], key=gain, reverse=True)[:5],
            sorted(options, key=improvement)[:3],
            sorted(options, key=improvement, reverse=True)[:6],
        ]:
            for row in group:
                if row not in rows:
                    rows.append(row)
    if smooth:
        arrange = True
        eligible = [
            r
            for r in read("smooth_qa.csv")
            if r["kind"] == "CORE"
            and int(r["audit"]) >= 25
            and 120 < float(r["edges_m"]) < 3000
        ]

        def reduction(r):
            return (float(r["bends_old"]) - float(r["bends_new"])) / float(r["edges_m"])

        eligible.sort(key=reduction, reverse=True)
        rows = []
        previous = sorted(
            read("arrangement_qa.csv"),
            key=lambda r: float(r.get("crease_after") or 0)
            - float(r.get("crease_before") or 0),
            reverse=True,
        )[:6]
        earlier = {
            "a16d3dce09dcb70e45f7",
            "4f0bc99dabee252aa304",
            *(r["PARENT_ID"] for r in previous),
        }
        raised = {
            r["PARENT_ID"] for r in read("smooth_qa.csv") if r["kind"] == "RAISED"
        }
        for group in [
            sorted(
                eligible,
                key=lambda r: (float(r["flat_new"]) - float(r["flat_old"]))
                / float(r["edges_m"]),
                reverse=True,
            )[:5],
            eligible[:6],
            [r for r in eligible if r["PARENT_ID"] in earlier],
            [r for r in eligible if r["PARENT_ID"] in raised][:5],
            eligible[len(eligible) // 2 : len(eligible) // 2 + 4],
            sorted(
                eligible,
                key=lambda r: float(r["audit_new"]) - float(r["audit_old"]),
                reverse=True,
            )[:3],
        ]:
            for r in group:
                if r not in rows:
                    rows.append(r)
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
        if arrange:
            from check_roofs import aligned

            r["prior_fraction"] = aligned(target(a))
            r["final_fraction"] = aligned(part)
        if smooth:
            r.update(
                strategy="smooth",
                old_n=target(a)["attributes"]["ROOF_N"],
                new_n=part["attributes"]["ROOF_N"],
                caps=sum(t["attributes"]["KIND"] == "RAISED" for t in b["pieces"]),
            )
        xyz = np.array(part["xyz"])
        n = part["attributes"]["ROOF_N"]
        ix = np.array(part["faces"])
        foot = graph_plan(xyz, ix[:n])
        center = (xyz.max(0) + xyz.min(0)) / 2
        if pid and not smooth:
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
            hidden = set()
            if arrange:
                from roof_lines import key as triangle_key, groups

                for obj in o["pieces"]:
                    attrs = obj["attributes"]
                    count = attrs["ROOF_N"]
                    if attrs["KIND"] == "RAISED":
                        hidden.update(
                            map(
                                triangle_key,
                                np.array(obj["xyz"])[
                                    np.array(obj["faces"][count : 2 * count])
                                ],
                            )
                        )

            def mesh(it):
                edges = []
                if arrange:
                    v = np.array(it["xyz"])
                    t = np.array(it["faces"][: it["attributes"]["ROOF_N"]])
                    if hidden and it["attributes"]["KIND"] != "RAISED":
                        t = t[[triangle_key(tri) not in hidden for tri in v[t]]]
                    if len(t) > 1:
                        _, lines = groups(v - center, t, min_area=1.0)
                        edges = [
                            (np.round(seg, 5).tolist(), kind)
                            for seg, kind, *rest in lines
                        ]
                return dict(
                    v=np.round(np.array(it["xyz"]) - center, 5).tolist(),
                    f=it["faces"],
                    lines=edges,
                    n=it["attributes"]["ROOF_N"],
                    hot=bool(
                        (pid and not smooth and it["attributes"]["PIECE_ID"] == pid)
                        or (arrange and it["attributes"]["KIND"] == "RAISED")
                    ),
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
    if arrange:
        template = (
            template.replace("Roof details in place", "Whole-roof plane fitting")
            .replace(" / &nbsp; 05", " / &nbsp; 06")
            .replace("Original  /  v4", "Prior roof  /  v5")
            .replace("Regularized  /  v5", "Joint fit  /  v6")
            .replace(
                "The orange roof is the selected projection.",
                "Orange highlights linked projections. The gallery includes both improved and worsened audit results.",
            )
            .replace(
                "The audit points were excluded from fitting and selecting the replacement.",
                "The survey informed the baseline and plane proposals. Audit points were reserved for scoring the later refits.",
            )
        )
    if smooth:
        template = (
            template.replace("Whole-roof plane fitting", "Smoother roof planes")
            .replace(" / &nbsp; 06", " / &nbsp; 07")
            .replace("Prior roof  /  v5", "Prior roof  /  v6")
            .replace("Joint fit  /  v6", "Smoothed  /  v7")
            .replace('id="folds" checked', 'id="folds"')
            .replace(
                "Use the wheel to zoom or the arrows to browse.",
                "Use the arrows to browse.",
            )
            .replace(
                "The gallery includes both improved and worsened audit results.",
                "The gallery includes large gains, typical reductions and cases with increased error. The statistics describe the main roof. Both views use flat shading.",
            )
        )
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
    parser.add_argument("--arrange", action="store_true")
    parser.add_argument("--smooth", action="store_true")
    generate(**vars(parser.parse_args()))
