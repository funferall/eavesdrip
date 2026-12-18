"""Screen repeat-tested hybrid shells and adjust their grade using masked terrain."""

import build
from pathlib import Path
import argparse, json, csv, tempfile
from types import SimpleNamespace
from ordered import run_jobs, volume_lines
from terrain import produce
from collections import Counter
import numpy as np
import shapefile
import shapely as sh
from pyproj import CRS
from fast import Writer, put_mesh, unique_rows
from partition import validate
from verify import audit, topology
from reassemble import join, rebuild
from roofer_trial import outlines
from roofer_score import surface
from roofer_hybrid import grade, design, vertical_component
from terrain import survey, aggregate, interpolate, pad, CELL, HALO, grid


def floor(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    ids = f[vertical_component(a, b, c) < -1e-9]
    tri = sh.polygons(v[ids, :2])
    try:
        p = sh.coverage_union_all(tri)
    except sh.errors.GEOSException:
        p = None
    if p is None or p.geom_type != "Polygon" or not p.is_valid:
        # Flat tiers can leave float slivers along shared wall lines.
        p = sh.union_all(tri, grid_size=1e-6)
    if p.geom_type != "Polygon" or not p.is_valid:
        raise ValueError("invalid ground projection")
    return p, np.unique(ids)


def edge_check(q, p):
    # Compare the outer envelope of class 6 by LAS point source on long edges.
    diff = []
    offsets = []
    for a, b in zip(np.array(p.exterior.coords)[:-1], np.array(p.exterior.coords)[1:]):
        length = np.linalg.norm(b - a)
        if length < 3:
            continue
        u = (b - a) / length
        v = np.array([u[1], -u[0]]) * (1 if p.exterior.is_ccw else -1)
        along, normal = ((q[:, :2] - a) @ np.array([u, v]).T).T
        for start in np.arange(0.25, length - 2.24, 3):
            ok = (
                (along >= start)
                & (along < min(start + 3, length - 0.25))
                & (normal >= -1.5)
                & (normal <= 0.75)
            )
            ids, n = np.unique(q[ok, 4], return_counts=True)
            ids = ids[(n >= 8) & (ids != 0)]
            if len(ids) < 2:
                continue
            distances = [np.partition(normal[ok & (q[:, 4] == s)], -2)[-2] for s in ids]
            diff.append(np.ptp(distances))
            offsets.append(np.median(distances))
    return dict(
        edge_bins=len(diff),
        edge_spread_m=float(np.median(diff)) if diff else None,
        edge_offset_m=float(np.median(offsets)) if diff else None,
    )


def terrain_delta(m, p, co, o, vol, cache=None):
    l, b, r, t = p.bounds
    box = pad((np.floor(l), np.floor(b), np.ceil(r), np.ceil(t)), HALO)
    if not m.cover.covers(sh.box(*box)):
        return dict(reason="edge_context")
    if cache is not None and sh.box(*cache[0]).covers(sh.box(*box)):
        extent, ground, surface = cache
        left, _, _, top = grid(extent)
        a, b, c, d = grid(box)
        roi = np.s_[top - d : top - b, a - left : c - left]
        g, roof = ground[roi].copy(), surface[roi]
    else:
        g, _, roof = aggregate(m, box)
    x = box[0] + (np.arange(g.shape[1]) + 0.5) * CELL
    y = box[3] - (np.arange(g.shape[0]) + 0.5) * CELL
    # Restrict both polygon predicates to the occupied window plus its mask.
    n = int(HALO / CELL) - 1
    roi = np.s_[n:-n, n:-n]
    xx, yy = x[None, n:-n], y[n:-n, None]
    inside = np.zeros(g.shape, bool)
    inside[roi] = sh.contains_xy(p, xx, yy)
    i, j = np.nonzero(inside)
    if len(i) < 25:
        return dict(reason="small")
    g[roi][sh.intersects_xy(p.buffer(0.5), xx, yy)] = np.nan
    dem, gap = interpolate(g, inside)
    z = dem[i, j]
    plan = design(np.c_[x[j], y[i]], o) @ co
    row = dict(roof_cells=float(np.isfinite(roof[i, j]).mean()))
    if not np.isfinite(z).all():
        return dict(row, reason="no_support")
    shift = z - plan
    delta = float(np.mean(shift))
    row.update(
        candidate_m=delta,
        max_gap_m=float(gap[i, j].max()),
        relief_m=float(np.std(shift)),
    )
    # A uniform Z correction preserves the shared grade slope and all roof coordinates.
    if row["max_gap_m"] > 12:
        reason = "deep_gap"
    elif row["relief_m"] > 0.30:
        reason = "uneven"
    elif abs(delta) > 0.25 or abs(delta * p.area) > 0.03 * vol:
        reason = "large_change"
    else:
        reason = "dem"
    return dict(row, reason=reason)


def move(parts, delta):
    result = []
    for key, host, kind, v, f in parts:
        w = v.copy()
        if delta and kind != "RAISED":
            a, b, c = v[f].transpose(1, 0, 2)
            normals = vertical_component(a, b, c)
            ids = np.unique(f[normals < -1e-9])
            if not len(ids) or np.intersect1d(ids, f[normals > 1e-9]).size:
                raise ValueError("ambiguous base")
            co, o = grade(v, f)
            other = np.setdiff1d(np.arange(len(v)), ids)
            if min(v[other, 2] - design(v[other], o) @ co - delta) < 0.20:
                raise ValueError("clearance")
            w[ids, 2] = np.round(w[ids, 2] + delta, 7)
        validate(w, f)
        result.append((key, host, kind, w, f))
    return result


def assemble(parts):
    v, f, digest, _ = join([(a, b) for _, _, _, a, b in parts])
    vol = validate(v, f)
    issue = topology(f, len(v))
    if issue:
        raise ValueError(issue)
    return v, f, digest, vol


def choose(base, rec, s, p, repeat, keep_parts, transfer_parts=False):
    parts = []
    for part in base["pieces"]:
        a = part["attributes"]
        parts.append(
            (
                a["PIECE_ID"],
                a["HOST_ID"],
                a["KIND"],
                np.array(part["xyz"]),
                np.array(part["faces"]),
            )
        )
    if rec.SOURCE == "V7":
        return parts, "V7", rec.DECISION
    if rec.SOURCE != "ROOFER_V7BASE" or repeat not in (
        "True",
        "exact",
        "bounded",
        "single",
    ):
        raise ValueError("Require repeated native reconstruction")
    if keep_parts and len(parts) > 1 and not transfer_parts:
        return parts, "V7", "retain_parts"
    v, _, i, _ = unique_rows(np.c_[s.points, s.z])
    # Match the 1e-7 m grid used when reassembling the exported pieces.
    v = np.rint(v * 1e7) / 1e7
    f = i.reshape(-1, 3)
    try:
        poly, _ = floor(v, f)
        if (
            poly.symmetric_difference(p).area > 0.01 * p.area
            or poly.hausdorff_distance(p) > 0.30
        ):
            return parts, "V7", "outline"
    except (ValueError, sh.errors.GEOSException):
        return parts, "V7", "projection"
    if keep_parts and len(parts) > 1:
        from roof_parts import transfer

        try:
            updated = transfer(parts, v, f)
            x, t, _, _ = assemble(updated)
            footprint, _ = floor(x, t)
            grade(x, t)
            if footprint.symmetric_difference(poly).area > 1.0e-4:
                raise ValueError("changed footprint")
            return updated, "ROOFER", "repartitioned"
        except (
            ValueError,
            RuntimeError,
            np.linalg.LinAlgError,
            sh.errors.GEOSException,
        ):
            return parts, "V7", "retain_parts"
    try:
        # A shell with downward faces above its floor (an overhang or canopy
        # underside) has no single grade plane; _feature would stop the tile.
        grade(v, f)
    except (ValueError, np.linalg.LinAlgError):
        return parts, "V7", "grade"
    return [("R" + rec.BID, "", "CORE", v, f)], "ROOFER", "accepted"


def flatten(m, parts, plan, v, f, co, o, decision, flat=False, target=None):
    """Replace a V7 parent by flat height tiers when they fit.

    Without flat only single-piece parents and the strict tier gate are tried.
    With flat (the planar fallback) a parent that fails it gets relaxed tiers
    or, failing those, one prism holding the V7 volume: it never keeps V7.
    """
    from tiers import build as tiers, prism

    q = m.query(pad(plan.bounds, 1))
    q = q[q[:, 3] == 6, :3]
    test = q[sh.contains_xy(plan.buffer(-0.2), *q[:, :2].T)]
    h = surface(v, f, test)
    ok = np.isfinite(h)
    key, host, _, _, _ = parts[0]
    stats = dict(tier_state="tiers_sparse")
    if ok.sum() >= 50:
        err = abs(h[ok] - test[ok, 2])
        base = dict(v7_mae=float(err.mean()), v7_p90=float(np.quantile(err, 0.9)))
        stats = dict(base)
        for relaxed in (False, True) if flat else (False,):
            try:
                x, t, more = tiers(
                    plan, q, co, o, base["v7_mae"], base["v7_p90"],
                    relaxed=relaxed, target_m3=target,
                )
            except (ValueError, RuntimeError, sh.errors.GEOSException) as exc:
                stats["tier_state"] = str(exc)
                continue
            # On the 1e-7 m export grid, like V7 and Roofer pieces, so the piece
            # volume equals the reassembled one (large prisms drift otherwise).
            new = [(key, host, "CORE", np.rint(x * 1e7) / 1e7, t)]
            problem = unusable(new)
            if problem:
                stats["tier_state"] = problem
                continue
            stats.update(more, tier_state="relaxed" if relaxed else "accepted")
            return new, "TIERS", decision + "+tiers", stats
    if not flat:
        return parts, "V7", decision, stats
    try:
        x, t, more = prism(plan, co, o, target)
    except (ValueError, RuntimeError, sh.errors.GEOSException) as exc:
        stats["tier_state"] = str(exc)
        return parts, "V7", decision, stats
    x = np.rint(x * 1e7) / 1e7
    new = [(key, host, "CORE", x, t)]
    problem = unusable(new)
    if problem:
        stats["tier_state"] = "prism_" + problem
        return parts, "V7", decision, stats
    # A box over a pitched roof Roofer could not model costs ~1.5 m of roof
    # error: keep the smoothed mesh there instead (accuracy over looks).
    if "v7_mae" in stats:
        h = surface(x, t, test)
        ok = np.isfinite(h)
        mae = float(abs(h[ok] - test[ok, 2]).mean()) if ok.any() else np.inf
        stats["prism_mae"] = mae
        if mae > stats["v7_mae"] + PRISM_COST:
            stats["tier_state"] = "prism_fit"
            return parts, "V7", decision, stats
    stats.update(more)
    return new, "PRISM", decision + "+prism", stats


# --flat: a prism may cost at most this much roof error (m) over the V7 mesh.
PRISM_COST = 0.50


def unusable(parts):
    """Why a rebuilt parent fails the checks _feature applies after assembly, or None."""
    try:
        v, f, _, _ = assemble(parts)
        floor(v, f)
        grade(v, f)
    except (ValueError, RuntimeError, np.linalg.LinAlgError, sh.errors.GEOSException) as exc:
        return "assembled_" + str(exc).replace(" ", "_")[:40]
    return None


def columns(w, items):
    for k, n in items:
        w.field(k, "C", n)
    for k in ["N_PIECES", "EDGE_BINS", "H_EPSG", "V_EPSG"]:
        w.field(k, "N", 9)
    for k in [
        "VOL_M3",
        "TOTAL_M3",
        "PLAN_M2",
        "MEAN_H_M",
        "BASE_Z_M",
        "DZ_M",
        "DV_M3",
        "MAX_GAP",
        "EDGE_M",
        "COVER6",
        "ROOF_MAE",
    ]:
        w.field(k, "N", 22, 7)


def _check(job):
    out, layer, count = job
    if layer == "reassembled":
        return layer, rebuild(out / "pieces.shp")
    return layer, audit(out, set(), count_override=count, layer=layer)


def _open(cache, bounds, folder):
    global _context
    m, _ = survey(cache, bounds)
    g, r = (np.load(folder / name, mmap_mode="r") for name in ["g.npy", "r.npy"])
    _context = (m, (pad(bounds, HALO), g, r))


def _rounding_only(shape, expected, digest, prior=None):
    """Verify both sides of the export grid snap on a single Roofer shell.

    With prior, the shell was re-cut into the V7 parts (repartitioned): the
    pieces cannot share its digest, so their total must equal the snapped shell.
    """
    xyz, _, inv, _ = unique_rows(np.c_[shape.points, shape.z])
    faces = inv.reshape(-1, 3)
    if abs(validate(xyz, faces) - expected) > 1e-4:
        return False
    if prior is not None:
        return abs(validate(np.rint(xyz * 1e7) / 1e7, faces) - prior) <= 1e-4
    # join hashes the canonical oriented triangles after the 1e-7 m snap.
    return join([(xyz, faces)])[2] == digest


def _joint_score_matches(base, score, test, height):
    """Reproduce roofer_score.measure's comparison on shared roof returns."""
    from roofer_score import v7

    if not score.get("r_mae") or not int(score.get("e_missing") or 0):
        return False
    baseline = np.isfinite(surface(*v7(base), test))
    shared = baseline & np.isfinite(height)
    if (
        len(test) != int(score["n"])
        or (~baseline).sum() != int(score["e_missing"])
        or shared.sum() != int(score["joint"])
        or not shared.any()
    ):
        return False
    joint_mae = abs(height[shared] - test[shared, 2]).mean()
    return abs(joint_mae - float(score["r_mae"])) <= 0.01


def _feature(job, context=None):
    m, raster = _context if context is None else context
    rec, shape, line, plan, qa, score, keep_parts, h_id, v_id, flat = job
    base = json.loads(line)
    uid = rec.BID
    if rec.GROUP_KEY != base["GROUP_KEY"] or abs(base["TOTAL_M3"] - rec.V7_M3) > 1e-5:
        raise ValueError("stale group")
    parts, source, decision = choose(
        base,
        rec,
        shape,
        plan,
        qa.get("repeat_check", qa.get("matches_repeat")),
        keep_parts,
        qa.get("policy") in ("roofer-first", "regular"),
    )
    v, f, digest, prior = assemble(parts)
    if abs(prior - (rec.VOL_M3 if source == "ROOFER" else rec.V7_M3)) > 1e-4:
        if not (
            source == "ROOFER"
            and (
                (decision == "accepted" and _rounding_only(shape, rec.VOL_M3, digest))
                or (decision == "repartitioned" and _rounding_only(shape, rec.VOL_M3, digest, prior))
            )
        ):
            raise ValueError("stale geometry")
    p, _ = floor(v, f)
    co, o = grade(v, f)
    tier_info = {}
    if flat and source == "V7" and decision == "retain_parts" and shape is not None:
        # Roofer's shell fitted but could not be split into the V7 parts:
        # a planar parent in one piece beats keeping the smoothed parts.
        try:
            single, kind, _ = choose(base, rec, shape, plan, qa.get("repeat_check"), False)
            if kind != "ROOFER":
                raise ValueError(kind)
            x, t, dd, vol = assemble(single)
            parts, source, decision = single, "ROOFER", "single_part"
            v, f, digest, prior = x, t, dd, vol
            p, _ = floor(v, f)
            co, o = grade(v, f)
        except (ValueError, np.linalg.LinAlgError, sh.errors.GEOSException):
            pass
    if source == "V7" and qa.get("policy") == "regular" and (len(parts) == 1 or flat):
        parts, source, decision, tier_info = flatten(
            m, parts, plan, v, f, co, o, decision, flat, rec.V7_M3
        )
        if source in ("TIERS", "PRISM"):
            v, f, digest, prior = assemble(parts)
            p, _ = floor(v, f)
    info = terrain_delta(m, p, co, o, prior, raster)
    delta = round(info["candidate_m"], 7) if info["reason"] == "dem" else 0.0
    if delta:
        try:
            shifted = move(parts, delta)
            vv, ff, dd, vol = assemble(shifted)
            if abs(vol - prior + p.area * delta) > max(0.0001, prior * 1e-8):
                raise ValueError("volume change")
            v, f, digest, parts = vv, ff, dd, shifted
        except (ValueError, np.linalg.LinAlgError):
            info["reason"] = "geometry"
            delta = 0.0
    total = vol if delta else prior
    q = m.query(pad(p.bounds, 2), facade=True)
    q = q[q[:, 3] == 6]
    if not len(q):
        raise ValueError("missing survey coverage")
    edge = edge_check(q, p)
    test = q[sh.contains_xy(plan.buffer(-0.2), *q[:, :2].T)]
    height = surface(v, f, test)
    valid = np.isfinite(height)
    err = abs(height[valid] - test[valid, 2])
    mae = float(err.mean()) if len(err) else None
    info.update(
        test_returns=len(test),
        missing_z=int((~valid).sum()),
        roof_p90_m=float(np.quantile(err, 0.9)) if len(err) else None,
    )
    if source == "ROOFER" and (
        not score.get("r_mae") or mae is None or abs(mae - float(score["r_mae"])) > 0.01
    ):
        if not _joint_score_matches(base, score, test, height):
            raise ValueError("roof scores inconsistent with current survey")
    base_z = float((np.asarray(p.centroid.coords[0]) - o) @ co[:2] + co[2] + delta)
    row = dict(
        mean_height_m=total / p.area,
        base_z_m=base_z,
        PARENT_ID=uid,
        GROUP_KEY=rec.GROUP_KEY,
        source=source,
        decision=decision,
        pieces=len(parts),
        old_parts=len(base["pieces"]),
        policy=qa.get("policy", "strict"),
        fit_rule=qa.get("fit_rule"),
        loss_cells=score.get("loss_cells"),
        repeat_check=qa.get("repeat_check"),
        repeat_delta_m3=qa.get("repeat_delta_m3"),
        v7_m3=rec.V7_M3,
        prior_m3=prior,
        total_m3=total,
        area_m2=p.area,
        dz_m=delta,
        dv_m3=total - prior,
        roof_mae_m=mae,
        centroid_shift_m=p.centroid.distance(plan.centroid),
        outline_diff_m2=p.symmetric_difference(plan).area,
        **info,
        **edge,
        **tier_info,
    )
    common_values = [
        uid,
        rec.GROUP_KEY,
        digest,
        source,
        {"ROOFER": "HYBRID", "TIERS": "TIERS", "PRISM": "PRISM"}.get(source, base["METHOD"]),
        "REVIEW",
        info["reason"],
        decision,
    ]

    def values(volume):
        return [
            len(parts),
            edge["edge_bins"],
            h_id,
            v_id,
            volume,
            total,
            p.area,
            total / p.area,
            base_z,
            delta,
            total - prior,
            info.get("max_gap_m"),
            edge["edge_spread_m"],
            info.get("roof_cells"),
            mae,
        ]

    pieces = [
        (a, b, [key, *common_values, key, host, kind, *values(validate(a, b))])
        for key, host, kind, a, b in parts
    ]
    return row, v, f, p, [uid, *common_values, *values(total)], pieces


def _compute(cache, bounds, out, m, raster, jobs, workers):
    if workers == 1:
        for job in jobs:
            yield _feature(job, (m, raster))
        return
    # Spawn-safe shared inputs, removed after every worker closes its maps.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        np.save(folder / "g.npy", raster[1])
        np.save(folder / "r.npy", raster[2])
        yield from run_jobs(_feature, jobs, workers, _open, (cache, bounds, folder))


def run(
    cache,
    root,
    eaves,
    hybrid,
    scores,
    out,
    bounds,
    keep_parts=True,
    workers=1,
    grids_out=None,
    flat=False,
):
    grid(bounds)
    m, crs = survey(cache, bounds)
    h, vref = crs.sub_crs_list
    h_id, v_id = h.to_epsg(), vref.to_epsg()
    for prj in [root / "roofs.prj", hybrid / "trial.prj"]:
        if not h.equals(CRS(prj.read_text()), ignore_axis_order=True):
            raise ValueError("CRS mismatch")
    plans = outlines(root)

    def read(path):
        with path.open() as f:
            return {r["PARENT_ID"]: r for r in csv.DictReader(f)}

    qa = read(hybrid / "decisions.csv")
    metrics = read(scores / "scores.csv")
    old = volume_lines(eaves)
    if not plans.keys() == old.keys() == qa.keys() == metrics.keys():
        raise ValueError("mismatched parent sets")
    out.mkdir(parents=True, exist_ok=False)
    extent = pad(bounds, HALO)
    ground, dsm, six = aggregate(
        m, extent, workers=workers, need_dsm=grids_out is not None
    )
    if grids_out is not None:
        produce(m, bounds, crs, grids_out, workers=workers, observed=(ground, dsm, six))
    del dsm
    raster = (extent, ground, six)
    rows = []
    common = [
        ("BID", 35),
        ("PARENT_ID", 35),
        ("GROUP_KEY", 50),
        ("SHELL_HASH", 24),
        ("SOURCE", 14),
        ("METHOD", 15),
        ("STATUS", 12),
        ("GRADE", 16),
        ("DECISION", 40),
    ]
    with shapefile.Reader(str(hybrid / "trial.shp")) as reader, Writer(
        str(out / "parents.shp"), shapeType=shapefile.MULTIPATCH
    ) as parents, Writer(
        str(out / "pieces.shp"), shapeType=shapefile.MULTIPATCH
    ) as pieces, shapefile.Writer(
        str(out / "plans.shp"), shapeType=shapefile.POLYGON
    ) as footprints:
        columns(parents, common)
        columns(footprints, common)
        columns(pieces, common + [("PIECE_ID", 35), ("HOST_ID", 35), ("KIND", 14)])

        def jobs():
            for record in reader.iterRecords():
                uid = record.BID
                # V7 comes directly from the linked architecture. Avoid decoding
                # its redundant trial triangles when they cannot be selected.
                shape = reader.shape(record.oid) if record.SOURCE != "V7" else None
                yield SimpleNamespace(**record.as_dict()), shape, old.pop(uid), plans[
                    uid
                ], qa[uid], metrics[uid], keep_parts, h_id, v_id, flat

        for row, v, f, p, attrs, part_rows in _compute(
            cache, bounds, out, m, raster, jobs(), workers
        ):
            rows.append(row)
            put_mesh(parents, v, f)
            footprints.shape(sh.orient_polygons(p, exterior_cw=True).__geo_interface__)
            for w in [parents, footprints]:
                w.record(*attrs)
            for a, b, fields in part_rows:
                put_mesh(pieces, a, b)
                pieces.record(*fields)
            if len(rows) % 100 == 0:
                print(len(rows), flush=True)
    if old:
        raise ValueError("missing hybrid parents")
    for name in ["parents", "pieces", "plans"]:
        (out / (name + ".prj")).write_text(h.to_wkt("WKT1_ESRI"))
        (out / (name + ".cpg")).write_text("UTF-8")
    (out / "survey.wkt").write_text(crs.to_wkt(pretty=True))
    build.csvfile(out / "quality.csv", rows)
    stats = dict(
        sources=Counter(r["source"] for r in rows),
        decisions=Counter(r["decision"] for r in rows),
        grade=Counter(r["reason"] for r in rows),
    )
    checks = [
        (out, "reassembled", None),
        (out, "parents", len(rows)),
        (out, "pieces", sum(r["pieces"] for r in rows)),
    ]
    stats.update(run_jobs(_check, checks, min(workers, 3)))
    (out / "audit.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["cache", "root", "eaves", "hybrid", "scores", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("bounds", type=float, nargs=4)
    p.add_argument(
        "--keep-parts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preserve all V7 multipart groups",
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--grids-out",
        type=Path,
        help="Produce the five terrain layers using the same observation pass",
    )
    p.add_argument(
        "--flat",
        action="store_true",
        help="Planar fallback: replace every remaining V7 parent by tiers or a prism",
    )
    run(**vars(p.parse_args()))
