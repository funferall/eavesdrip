"""Conservative alternative parent shells. Never overwrite the linked V7 dataset."""

import build
from pathlib import Path
import argparse, csv, json, shutil
from collections import Counter
import numpy as np
import shapefile
import shapely as sh
from fast import Writer, put_mesh, unique_rows
from roofer_score import cityseq, parse
from partition import validate
from reassemble import join
from ordered import run_jobs, volume_lines
from verify import topology, audit


def design(xy, origin):
    return np.c_[xy[:, :2] - origin, np.ones(len(xy))]


def grade(e, tri):
    a, b, c = e[tri].transpose(1, 0, 2)
    bottom = tri[np.cross(b - a, c - a)[:, 2] < -1.0e-9]
    pts = e[np.unique(bottom)]
    if len(pts) < 3:
        raise ValueError("no_grade")
    o = pts[:, :2].mean(0)
    A = design(pts, o)
    co, _, rank, _ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    if rank != 3 or max(abs(A @ co - pts[:, 2])) > 0.002:
        raise ValueError("nonplanar_grade")
    return co, o


def candidate(obj, v, e, tri, prior, s, row):
    if s["state"] != "ok":
        raise ValueError(s["state"])
    if s["r_low_coverage"] == "True":
        raise ValueError("low_coverage")
    if int(s["r_solids"]) != 1:
        raise ValueError("multipart")
    if int(s["joint"]) < 25 or int(s["r_missing"]) > 0.02 * int(s["n"]):
        raise ValueError("coverage")
    if (
        float(s["r_mae"]) > float(s["e_mae"])
        or float(s["r_p90"]) > float(s["e_p90"]) + 0.025
    ):
        raise ValueError("fit")
    f, nt, _, _, native = parse(obj, v)
    co, o = grade(e, tri)
    floor = set()
    for part in obj["CityObjects"].values():
        for g in part.get("geometry", []):
            if g["type"] != "Solid" or g["lod"] != "2.2":
                continue
            sem = g["semantics"]
            for rings, k in zip(g["boundaries"][0], sem["values"][0], strict=True):
                if sem["surfaces"][k]["type"] == "GroundSurface":
                    for ring in rings:
                        floor.update(ring)
    if not floor:
        raise ValueError("no_floor")
    if floor.intersection(f[:nt].ravel()):
        raise ValueError("roof_on_floor")
    ids = np.array(sorted(floor))
    z = design(v, o) @ co
    upper = np.setdiff1d(np.unique(f), ids)
    if np.min(v[upper, 2] - z[upper]) < 0.25:
        raise ValueError("grade_clearance")
    v = v.copy()
    v[ids, 2] = z[ids]
    pts, _, inv, _ = unique_rows(v[f.ravel()])
    F = inv.reshape(-1, 3)
    vol = validate(pts, F)
    problem = topology(F, len(pts))
    if problem:
        raise ValueError(problem)
    row.update(native_m3=native, adjusted_m3=vol, grade_delta_m3=vol - native)
    if abs(vol / prior - 1) > 0.05:
        raise ValueError("volume")
    return pts, F, vol


def signature(obj, vertices):
    """Match exported solid coordinates and face semantics, ignoring record order."""
    import hashlib

    def canonical(ring):
        xyz = [tuple(vertices[j]) for j in ring]
        i = min(range(len(xyz)), key=xyz.__getitem__)
        return tuple(xyz[i:] + xyz[:i])

    solids = []
    for child in obj["CityObjects"].values():
        for geo in child.get("geometry", []):
            if geo["type"] != "Solid" or geo["lod"] != "2.2":
                continue
            sem = geo["semantics"]
            faces = []
            for rings, k in zip(geo["boundaries"][0], sem["values"][0], strict=True):
                faces.append(
                    (
                        sem["surfaces"][k]["type"],
                        canonical(rings[0]),
                        sorted(map(canonical, rings[1:])),
                    )
                )
            solids.append(sorted(faces))
    return hashlib.sha256(
        json.dumps(sorted(solids), separators=(",", ":")).encode()
    ).hexdigest()


def _select(job):
    uid, line, s, native_item, ref_hash, repeat = job
    base = json.loads(line)
    v, f, *_ = join(
        [(np.array(t["xyz"]), np.array(t["faces"])) for t in base["pieces"]]
    )
    prior = base["TOTAL_M3"]
    row = dict(PARENT_ID=uid, GROUP_KEY=base["GROUP_KEY"], v7_m3=prior)
    try:
        if native_item is None:
            raise ValueError("missing")
        obj, r = native_item
        row["roof_hash"] = signature(obj, r)
        row["matches_repeat"] = None if not repeat else row["roof_hash"] == ref_hash
        if s["state"] == "ok" and row["matches_repeat"] is False:
            raise ValueError("repeat_changed")
        if s["state"] == "ok" and abs(float(s["e_volume"]) - prior) > 1e-5:
            raise ValueError("stale_baseline")
        v, f, vol = candidate(obj, r, v, f, prior, s, row)
        row.update(source="ROOFER_V7BASE", decision="accepted")
    except (
        ValueError,
        RuntimeError,
        np.linalg.LinAlgError,
        sh.errors.GEOSException,
    ) as exc:
        vol = prior
        row.update(source="V7", decision=str(exc))
    row["trial_m3"] = vol

    return row, v, f


def run(root, eaves, native, scores, out, repeat=None, workers=1):
    out.mkdir(parents=True, exist_ok=False)
    with (scores / "scores.csv").open() as f:
        qa = {r["PARENT_ID"]: r for r in csv.DictReader(f)}
    old = volume_lines(eaves)
    if set(qa) != set(old):
        raise ValueError("parent mismatch")
    native_data = {uid: (obj, v) for uid, attr, obj, v in cityseq(native)}
    reference = (
        {}
        if repeat is None
        else {k: signature(obj, v) for k, attr, obj, v in cityseq(repeat)}
    )
    rows = []
    with Writer(str(out / "trial.shp"), shapeType=shapefile.MULTIPATCH) as w:
        for k, n in [
            ("BID", 35),
            ("PARENT_ID", 35),
            ("GROUP_KEY", 50),
            ("SOURCE", 16),
            ("STATUS", 14),
            ("DECISION", 40),
        ]:
            w.field(k, "C", n)
        for k in ["VOL_M3", "V7_M3"]:
            w.field(k, "N", 22, 7)
        jobs = (
            (
                uid,
                line,
                qa[uid],
                native_data.pop(uid, None),
                reference.get(uid),
                repeat is not None,
            )
            for uid, line in old.items()
        )
        for row, v, f in run_jobs(_select, jobs, workers):
            rows.append(row)
            put_mesh(w, v, f)
            uid = row["PARENT_ID"]
            w.record(
                uid,
                uid,
                row["GROUP_KEY"],
                row["source"],
                "REVIEW",
                row["decision"],
                row["trial_m3"],
                row["v7_m3"],
            )
    shutil.copyfile(root / "roofs.prj", out / "trial.prj")
    build.csvfile(out / "decisions.csv", rows)
    result = dict(
        decisions=Counter(r["decision"] for r in rows),
        verified=audit(out, set(), count_override=len(old), layer="trial"),
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "eaves", "native", "scores", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument(
        "--repeat", type=Path, help="Require identical exported solids in a second run"
    )
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
