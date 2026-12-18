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


def vertical_component(a, b, c):
    """Treat subdivided walls as vertical despite 0.1 micrometre XY rounding."""
    n = np.cross(b - a, c - a)
    nz = n[:, 2].copy()
    xy_span = np.linalg.norm((b - a)[:, :2], axis=1) + np.linalg.norm(
        (c - a)[:, :2], axis=1
    )
    nz[abs(nz) <= 2e-7 * xy_span] = 0.0
    return nz


def grade(e, tri):
    a, b, c = e[tri].transpose(1, 0, 2)
    bottom = tri[vertical_component(a, b, c) < -1.0e-9]
    pts = e[np.unique(bottom)]
    if len(pts) < 3:
        raise ValueError("no_grade")
    o = pts[:, :2].mean(0)
    A = design(pts, o)
    co, _, rank, _ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    if rank != 3 or max(abs(A @ co - pts[:, 2])) > 0.002:
        raise ValueError("nonplanar_grade")
    return co, o


def fit_rule(s, policy):
    """Prefer architectural geometry within a bounded cost on real returns."""
    dm = float(s["r_mae"]) - float(s["e_mae"])
    dp = float(s["r_p90"]) - float(s["e_p90"])
    if not np.isfinite([dm, dp]).all():
        raise ValueError("fit")
    if policy == "regular":
        return regular_rule(s, dm, dp)
    if policy == "roofer-first" and s.get("loss_cells") in (None, ""):
        raise ValueError("rescore_required")
    if policy == "roofer-first" and int(s["loss_cells"]) >= 4:
        raise ValueError("local_loss")
    if dm <= 0 and dp <= 0.025:
        return "strict"
    if policy != "roofer-first":
        raise ValueError("fit")
    simple = int(s["r_tri"]) <= 0.65 * int(s["e_tri"]) or float(
        s["r_bend"]
    ) + 2 < 0.6 * float(s["e_bend"])
    mae_limit, tail_limit = (0.06, 0.15) if simple else (0.025, 0.065)
    bias_cost = abs(float(s["r_bias"])) - abs(float(s["e_bias"]))
    if (
        dm > mae_limit
        or dp > tail_limit
        or bias_cost > 0.05
        or not np.isfinite(bias_cost)
        or float(s["r_mae"]) > 0.45
    ):
        raise ValueError("fit")
    return "simpler" if simple else "near_tie"


# Regular policy: take Roofer's planar roof unless it is clearly wrong.
# Limits in metres against the class 6 returns used for scoring.
REGULAR = dict(
    mae_cost=0.30,  # Roofer may be this much worse than V7 on mean error
    tail_cost=0.90,  # ... and on 90th percentile error
    max_mae=2.00,  # and never worse than this overall (towers, tree cover)
    loss_m2=60.0,  # a misfit patch at least this big (1 m cells) is a lost feature
    loss_share=0.20,  # ... or this share of the roof area
)


def regular_rule(s, dm, dp):
    """Prefer Roofer's planar shell. Veto only large, clear losses of roof shape."""
    area = max(float(s["area_m2"]), 1.0)
    loss = int(s["loss_cells"] or 0)
    if loss >= max(REGULAR["loss_m2"], REGULAR["loss_share"] * area):
        raise ValueError("local_loss")
    if dm <= 0 and dp <= 0.025:
        return "strict"
    if (
        dm > REGULAR["mae_cost"]
        or dp > REGULAR["tail_cost"]
        or float(s["r_mae"]) > REGULAR["max_mae"]
    ):
        raise ValueError("fit")
    return "regular"


# --flat: a Roofer roof the regular gates reject still beats a smoothed V7 mesh
# when its own error stays inside these limits (metres, against class 6).
FLAT_ROOFER = dict(mae_cost=0.60, max_mae=1.50)


def relaxed_rule(s, exc):
    dm = float(s["r_mae"]) - float(s["e_mae"])
    if str(exc) not in ("fit", "local_loss") or not np.isfinite(dm):
        raise exc
    if dm > FLAT_ROOFER["mae_cost"] or float(s["r_mae"]) > FLAT_ROOFER["max_mae"]:
        raise exc
    return "relaxed_" + str(exc)


def candidate(obj, v, e, tri, prior, s, row, policy="strict", flat=False):
    if s["state"] != "ok":
        raise ValueError(s["state"])
    if s["r_low_coverage"] == "True":
        raise ValueError("low_coverage")
    if int(s["r_solids"]) != 1:
        raise ValueError("multipart")
    if int(s["joint"]) < 25 or int(s["r_missing"]) > 0.02 * int(s["n"]):
        raise ValueError("coverage")
    try:
        row["fit_rule"] = fit_rule(s, policy)
    except ValueError as exc:
        if not flat:
            raise
        row["fit_rule"] = relaxed_rule(s, exc)
    return rebase(obj, v, e, tri, prior, row)


def rebase(obj, v, e, tri, prior, row):
    f, nt, _, solids, native = parse(obj, v)
    if solids != 1:
        raise ValueError("multipart")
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


def equivalent(first, second, area, row):
    """Compare closed envelopes on the same grade, including local protrusions."""
    from roof_parts import _solid

    x, t, va = first
    y, u, vb = second
    # Sum the volumes gained AND lost. Equal net volume cannot hide drift.
    limit = min(0.25, 0.002 * area, 0.001 * va)
    if abs(va - vb) > limit:
        return False
    center = x.mean(0)
    a, b = _solid(x - center, t), _solid(y - center, u)
    gains = (a - b, b - a)
    from manifold3d import Error

    if any(g.status() != Error.NoError for g in gains):
        return False
    change = sum(abs(g.volume()) for g in gains)
    row["repeat_delta_m3"] = change
    return np.isfinite(change) and change <= limit


def _select(job):
    uid, line, s, native_item, other, repeat, policy, flat = job
    base = json.loads(line)
    v, f, *_ = join(
        [(np.array(t["xyz"]), np.array(t["faces"])) for t in base["pieces"]]
    )
    prior = base["TOTAL_M3"]
    row = dict(policy=policy, PARENT_ID=uid, GROUP_KEY=base["GROUP_KEY"], v7_m3=prior)
    try:
        if native_item is None:
            raise ValueError("missing")
        obj, r = native_item
        row["roof_hash"] = signature(obj, r)
        exact = other is not None and row["roof_hash"] == signature(other[1], other[2])
        row["matches_repeat"] = exact if repeat else None
        # A single native run has nothing to repeat against.
        row["repeat_check"] = "exact" if exact else ("unverified" if repeat else "single")
        if (
            s["state"] == "ok"
            and repeat
            and not exact
            and (other is None or policy == "strict")
        ):
            raise ValueError("repeat_changed")
        if s["state"] == "ok" and abs(float(s["e_volume"]) - prior) > 1e-5:
            raise ValueError("stale_baseline")
        first = candidate(obj, r, v, f, prior, s, row, policy, flat)
        if repeat and not exact:
            attr, obj2, v2 = other
            if attr.get("rf_extrusion_mode") != "standard" or attr.get(
                "rf_pointcloud_unusable"
            ):
                raise ValueError("repeat_changed")
            second = rebase(obj2, v2, v, f, prior, {})
            if not equivalent(first, second, float(s["area_m2"]), row):
                raise ValueError("repeat_changed")
            row["repeat_check"] = "bounded"
        v, f, vol = first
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


def run(root, eaves, native, scores, out, repeat=None, workers=1, policy="regular", flat=False):
    if flat and policy != "regular":
        raise ValueError("--flat needs --policy regular")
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
        else {k: (attr, obj, v) for k, attr, obj, v in cityseq(repeat)}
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
                reference.pop(uid, None),
                repeat is not None,
                policy,
                flat,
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
        "--repeat",
        type=Path,
        help="Optional second native run. Require identical or near-identical solids",
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--policy", choices=["strict", "roofer-first", "regular"], default="regular"
    )
    p.add_argument(
        "--flat",
        action="store_true",
        help="Planar fallback: also take Roofer roofs within FLAT_ROOFER limits",
    )
    run(**vars(p.parse_args()))
