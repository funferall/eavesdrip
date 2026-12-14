"""LiDAR-only roof step hypotheses. These never alter primary building IDs."""

from pathlib import Path
import json, argparse
from collections import deque
import build, share
import numpy as np
import shapely as sh
from shapely.ops import split
from shapely.affinity import translate
import shapefile
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter1d
from tiles import Mosaic, jsondump
from roofs import reconstruct, fit, design, predict
from fast import median


def detect(p, q):
    """Find dense collinear bands of abrupt jumps, then test independent
    cross sections for a consistent high and low side over the full chord."""
    if len(q) < 140 or len(q) > 120000 or p.area < 75 or p.interiors:
        return
    q = q[sh.contains_xy(p.buffer(-0.18), *q[:, :2].T)]
    if len(q) < 120:
        return
    # Use close neighbours. An ordinary slope or ridge should not seed a cut.
    d, j = cKDTree(q[:, :2]).query(q[:, :2], k=9)
    i, k = np.where((d < 0.58) & (q[j, 2] - q[:, 2, None] > 1.10))
    if len(i) < 12:
        return
    mid = (q[i, :2] + q[j[i, k], :2]) * 0.5
    ring = np.array(p.exterior.coords)
    e = np.diff(ring, axis=0)
    lengths = np.linalg.norm(e, axis=1)
    dirs = []
    for a in np.argsort(-lengths):
        if lengths[a] < 3.8 or len(dirs) >= 4:
            break
        u = e[a] / lengths[a]
        if any(abs(u @ other) > 0.994 for other in dirs):
            continue
        dirs.extend([u, np.array([-u[1], u[0]])])
    best = None
    score = 0
    tested = []
    for u in dirs:
        N = np.array([-u[1], u[0]])
        x = mid @ u
        y = mid @ N
        bins = np.floor((y - y.min()) / 0.20).astype(int)
        hist = np.convolve(np.bincount(bins, minlength=3), np.ones(3), mode="same")
        peaks = np.flatnonzero((hist >= 12) & (hist == maximum_filter1d(hist, 7)))
        for peak in peaks[np.argsort(-hist[peaks])[:7]]:
            c = y.min() + 0.20 * (peak + 0.5)
            use = abs(y - c) < 0.42
            if use.sum() < 10 or np.ptp(x[use]) < 3.5:
                continue
            # Robust orthogonal offset and small azimuth adjustment.
            for tol in [0.30, 0.24]:
                a, b = np.linalg.lstsq(
                    np.c_[x[use], np.ones(use.sum())], y[use], rcond=None
                )[0]
                use = abs(y - (a * x + b)) < tol
                if use.sum() < 10:
                    break
            if abs(a) > 0.145 or use.sum() < 10:
                continue
            along = (u + a * N) / np.hypot(1, a)
            normal = (N - a * u) / np.hypot(1, a)
            center = normal * b / np.hypot(1, a)
            far = 3 * max(10, np.max(abs(ring)))
            line = sh.LineString([center - far * along, center + far * along])
            chord = p.intersection(line)
            if chord.geom_type != "LineString" or chord.length < 4.5:
                continue
            start, end = np.asarray(chord.coords)[[0, -1]]
            if tested:
                # Skip a chord within 23 cm of one already tested, either direction.
                pairs = np.array(tested)
                fwd = np.linalg.norm(pairs - np.array([start, end]), axis=2).max(1)
                rev = np.linalg.norm(pairs - np.array([end, start]), axis=2).max(1)
                if (np.minimum(fwd, rev) < 0.23).any():
                    continue
            tested.append(np.array([start, end]))
            xy = q[:, :2] - start
            t = xy @ along
            across = xy @ normal
            keep = (abs(across) < 1.55) & (t > 0) & (t < chord.length)
            t = t[keep]
            across = across[keep]
            z = q[keep, 2]
            nb = max(5, int(np.ceil(chord.length / 1.25)))
            delta = []
            details = []
            need = max(4, int(np.ceil(0.70 * nb)))
            if len(z) < need * 12:
                continue
            # Strips beside the line on each side. They do not depend on the bin.
            strips = [
                ((sign * across > 0.09) & (sign * across < 0.73), sign * across > 0.76)
                for sign in (-1, 1)
            ]
            for bin_id, h in enumerate(
                np.linspace(0.5, nb - 0.5, nb) * chord.length / nb
            ):
                if len(delta) + nb - bin_id < need:
                    break
                inbin = abs(t - h) < 0.50 * chord.length / nb
                sides = []
                for close, far_side in strips:
                    near = inbin & close
                    outer = inbin & far_side
                    if near.sum() < 3 or outer.sum() < 3:
                        break
                    zn = z[near]
                    inner = median(zn)
                    back = median(z[outer])
                    if abs(back - inner) > 0.85 or median(abs(zn - inner)) > 0.29:
                        break
                    sides.append((inner, back))
                if len(sides) != 2:
                    continue
                jump = sides[1][0] - sides[0][0]
                # Extrapolate both strips to the line to reject continuous slopes.
                offset = jump + 0.5 * (jump - (sides[1][1] - sides[0][1]))
                if abs(jump) > 1.15 and jump * offset > 0 and abs(offset) > 1.05:
                    delta.append(offset)
                    details.append(h)
            if len(delta) < 4:
                continue
            delta = np.array(delta)
            side = np.sign(np.median(delta))
            agree = side * delta > 0
            if agree.mean() < 0.90 or agree.sum() / nb < 0.7:
                continue
            jump = np.median(abs(delta[agree]))
            span = np.ptp(np.array(details)[agree]) / chord.length
            if span < 0.64 or jump < 1.35:
                continue
            strength = agree.sum() / nb * np.sqrt(chord.length) * min(jump, 3)
            if strength <= score:
                continue
            cut = split(p, line)
            if len(cut.geoms) != 2 or min(part.area for part in cut.geoms) < max(
                30, p.area * 0.12
            ):
                continue
            if any(part.buffer(-1.6).is_empty for part in cut.geoms):
                continue
            if strength > score:
                best = dict(
                    length_m=chord.length,
                    jump_m=jump,
                    sections=nb,
                    agree=int(agree.sum()),
                    span=span,
                    paired=len(i),
                    line=chord,
                    parts=list(cut.geoms),
                )
                score = strength
    return best


def partition(uid, p, q, r, v, f, n, oldvol):
    """Fit two roof domains independently. They share a grade plane and a cut.
    Require a measurable reduction in residual near the cut and check volume."""
    base = fit(v[len(v) // 2 :])
    roof = q[
        (q[:, 3] == 6)
        & sh.contains_xy(p.buffer(-0.22), *q[:, :2].T)
        & (q[:, 2] - design(q) @ base > 1.45),
        :3,
    ]
    parts = r.pop("parts")
    if (
        abs(sum(g.area for g in parts) - p.area) > 0.001
        or parts[0].intersection(parts[1]).area > 0.001
    ):
        raise ValueError("area")
    parent = predict(v, f, n, roof)
    xyz = sh.points(roof[:, :2])
    near = sh.distance(r["line"], xyz) < 1.25
    out = []
    checks = []
    for suffix, poly in zip("AB", parts):
        if not poly.is_valid:
            raise ValueError("invalid_part")
        V, F, N, meta = reconstruct(poly, q, shared_grade=(base, 0, 0))
        if meta["support"] < 0.81:
            raise ValueError("low_support")
        if meta["fit_p90_m"] > 1.25:
            raise ValueError("rough_part")
        mask = sh.contains(poly, xyz)
        if (mask & near).sum() < 15:
            raise ValueError("few_points")
        pred = predict(V, F, N, roof[mask])
        use = np.isfinite(pred) & np.isfinite(parent[mask])
        if use.mean() < 0.995:
            raise ValueError("coverage")
        checks.append(
            np.c_[
                near[mask],
                np.abs(parent[mask] - roof[mask, 2]),
                np.abs(pred - roof[mask, 2]),
            ][use]
        )
        meta.update(
            id=uid + "_" + suffix,
            parent=uid,
            status="REVIEW",
            flags="possible_contact|shared_grade|" + meta["flags"],
        )
        meta.pop("grade_p90_m")
        meta.pop("ground_gap_m")
        out.append((meta, poly, V, F, N))
    stats = np.vstack(checks)
    err = np.minimum(stats[:, 1:], 1.5)
    before, after = err[stats[:, 0] > 0].mean(0)
    whole = err.mean(0)
    change = 100 * (sum(a[0]["volume_m3"] for a in out) / oldvol - 1)
    r.update(
        before_m=before,
        after_m=after,
        delta_pct=change,
        whole_before=whole[0],
        whole_after=whole[1],
    )
    if abs(change) > 5:
        raise ValueError("volume")
    if before - after < 0.07 or after > 0.78 * before or whole[1] > whole[0] + 0.005:
        raise ValueError("weak_gain")
    return out


def examine(job):
    """Detect a step in one building and try to split it there. Any worker may
    run this. Returns None without a step line, else the row and the parts,
    with None for parts when the split failed."""
    uid, p, q, line, volume, o = job
    r = detect(p, q[:, :3])
    if r is None:
        return None
    obj = json.loads(line)
    if obj["id"] != uid:
        raise ValueError("unexpected order")
    v = np.array(obj["xyz"])
    v[:, :2] -= o
    r.update(id=uid, base_m3=volume, status="REVIEW")
    try:
        alt = partition(
            uid,
            p,
            q,
            r,
            v,
            np.array(obj["faces"]),
            obj["roof_faces"],
            volume,
        )
    except (
        ValueError,
        RuntimeError,
        sh.errors.GEOSException,
        np.linalg.LinAlgError,
    ) as e:
        r["status"] = "LINE_ONLY"
        r["reason"] = str(e)
        return r, None
    r["status"] = "PARTS"
    return r, alt


def run(folder, cache):
    import verify, time

    start = time.time()
    folder = Path(folder)
    dest = folder / "contacts"
    dest.mkdir(exist_ok=False)
    summary = json.loads((folder / "summary.json").read_text())
    if not summary["solids"]:
        return
    db = [
        json.loads((Path(cache) / t / "info.json").read_text())
        for t in summary["neighbors"]
    ]
    m = Mosaic(
        cache,
        db,
        np.array(summary["owner"]["bounds"])
        + np.array([-1, -1, 1, 1]) * summary["halo_m"],
    )
    epsg = summary["owner"]["epsg"]
    rows = []
    solids = []
    local = deque()
    with shapefile.Reader(str(folder / "outlines.shp")) as src, (
        folder / "meshes.jsonl"
    ).open() as stream, (dest / "part_meshes.jsonl").open("w") as sc:

        def pending():
            for rec, line in zip(src.iterShapeRecords(), stream, strict=True):
                meta = rec.record
                uid = meta.BID
                if meta.AREA_M2 < 75:
                    continue
                p = sh.geometry.shape(rec.shape.__geo_interface__)
                o = np.floor(p.bounds[:2])
                q = m.query(p.bounds)
                q = q[q[:, 3] == 6]
                q[:, :2] -= o
                q = q[np.lexsort((q[:, 2], q[:, 1], q[:, 0]))]
                p = translate(p, *(-o))
                local.append((uid, o))
                yield uid, p, q, line, meta.VOL_M3, o

        # Buildings may be examined in other workers; results return in order.
        for found in share.imap(examine, pending()):
            uid, o = local.popleft()
            if found is None:
                continue
            r, alt = found
            for data, poly, V, F, N in alt or ():
                V[:, :2] += o
                solids.append((data, translate(poly, *o), V, F, N))
                sc.write(
                    json.dumps(
                        dict(
                            id=data["id"],
                            parent=uid,
                            xyz=V.round(5).tolist(),
                            faces=F.tolist(),
                            roof_faces=N,
                        ),
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            a, b = np.asarray(r.pop("line").coords)[[0, -1]] + o
            r.update(x1=a[0], y1=a[1], x2=b[0], y2=b[1])
            rows.append(r)
    if rows:
        with shapefile.Writer(str(dest / "steps"), shapeType=shapefile.POLYLINE) as w:
            w.field("BID", "C", 35)
            w.field("STATUS", "C", 14)
            for k in [
                "LENGTH_M",
                "JUMP_M",
                "SECTIONS",
                "AGREE",
                "BEFORE_M",
                "AFTER_M",
                "DELTA_PCT",
            ]:
                w.field(k, "N", 15, 5)
            for r in rows:
                w.line([[[r["x1"], r["y1"]], [r["x2"], r["y2"]]]])
                w.record(
                    *(
                        r.get(k)
                        for k in [
                            "id",
                            "status",
                            "length_m",
                            "jump_m",
                            "sections",
                            "agree",
                            "before_m",
                            "after_m",
                            "delta_pct",
                        ]
                    )
                )
        (dest / "steps.prj").write_text((folder / "outlines.prj").read_text())
        (dest / "steps.cpg").write_text("UTF-8")
    build.csvfile(dest / "steps.csv", rows)
    build.csvfile(dest / "parts.csv", [x[0] for x in solids])
    build.write_shapes(dest, epsg, solids)
    for a in [*dest.glob("solids.*"), *dest.glob("outlines.*")]:
        a.rename(a.with_name("part_" + a.name))
    audit = dict(
        lines=len(rows),
        parents=len(solids) // 2,
        seconds=round(time.time() - start, 2),
        verify=verify.audit(dest, set(), parts=True),
    )
    jsondump(dest / "audit.json", audit)
    print(folder.name, audit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", required=True)
    args = parser.parse_args()
    dirs = sorted(f.parent for f in args.folder.rglob("summary.json"))
    if not dirs:
        parser.error("No model folders")
    for d in dirs:
        run(d, args.cache)
