"""Standalone interactive assembly viewer for selected architectural groups."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from reassemble import join


def export(folder, out, ids=None, count=24):
    records = list(csv.DictReader((folder / "parents.csv").open()))
    qa = folder / "raised_qa.csv"
    tests = {r["PIECE_ID"]: r for r in csv.DictReader(qa.open())} if qa.exists() else {}
    options = ids or []
    if not options:
        eligible = [r for r in records if 350 < float(r["TOTAL_M3"]) < 9000]
        for test, k in [
            (lambda r: r["caps"] != "0" and r["joins"] != "0", 5),
            (lambda r: int(r["joins"]) >= 1, 7),
            (lambda r: int(r["caps"]) >= 2, 7),
            (lambda r: int(r["caps"]) >= 1, 4),
            (lambda r: r["N_PIECES"] == "1", 1),
        ]:
            rr = sorted(
                [r for r in eligible if r["PARENT_ID"] not in options and test(r)],
                key=lambda r: (-int(r["N_PIECES"]), r["PARENT_ID"]),
            )
            options.extend(r["PARENT_ID"] for r in rr[:k])
        if not options:
            options = [r["PARENT_ID"] for r in records[:count]]
        options = options[:count]
    data = {}
    for g in map(json.loads, (folder / "volumes.jsonl").open()):
        uid = g["PARENT_ID"]
        if uid not in options:
            continue
        parts = sorted(
            g["pieces"],
            key=lambda p: ["CORE", "SECTION", "RAISED"].index(p["attributes"]["KIND"]),
        )
        vs = [np.asarray(p["xyz"]) for p in parts]
        V, F, digest, pairs = join(
            [(v, np.asarray(p["faces"])) for v, p in zip(vs, parts)]
        )
        assert g["SHELL_HASH"] == digest
        center = (V.max(0) + V.min(0)) / 2
        obj = dict(
            id=uid,
            key=g["GROUP_KEY"],
            total=g["TOTAL_M3"],
            location=center[:2].round(2).tolist(),
            pairs=pairs,
            digest=digest,
            parts=[],
        )
        size = np.linalg.norm(np.ptp(V, axis=0))
        displacement = {}
        for j, (p, v) in enumerate(zip(parts, vs)):
            r = p["attributes"]
            pid = r["PIECE_ID"]
            role = r["KIND"]
            xy = v[:, :2].mean(0) - center[:2]
            u = xy / max(np.linalg.norm(xy), 1)
            if role == "RAISED":
                d = displacement[r["HOST_ID"]] + np.r_[u * 0.035, 0.155] * size
            else:
                d = (
                    np.r_[u * (0.14 if j else 0.03), 0] * size
                    if len(parts) > 1
                    else np.zeros(3)
                )
            displacement[pid] = d
            obj["parts"].append(
                dict(
                    id=pid,
                    host=r["HOST_ID"],
                    role=role,
                    basis=r["EVIDENCE"],
                    n=r["ROOF_N"],
                    v=(v - center).round(5).tolist(),
                    f=p["faces"],
                    shift=d.round(4).tolist(),
                    vol=r["VOL_M3"],
                    test=tests.get(pid, {}).get("TEST", ""),
                )
            )
        data[uid] = obj
    template = Path(__file__).with_name("piece_viewer.html").read_text(encoding="utf8")
    Path(out).write_text(
        template.replace(
            "/*EXAMPLES*/",
            json.dumps([data[k] for k in options], separators=(",", ":")).replace(
                "<", "\\u003c"
            ),
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", required=True)
    p.add_argument("--ids", nargs="+")
    a = p.parse_args()
    export(a.folder, a.out, a.ids)
