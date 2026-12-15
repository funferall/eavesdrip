"""Check the actual exported shells and compare vertical errors on shared returns."""

import build
import argparse, json, csv, shutil
from collections import Counter
from pathlib import Path
import shapefile
import numpy as np
import shapely as sh
from fast import Writer, put_mesh, unique_rows
from partition import validate
from verify import topology
from tiles import Mosaic
from ordered import run_jobs, volume_lines
from roofer_trial import outlines


def surface(v, t, q):
    """Uppermost roof intersection. Coincident XY at a vertical step is legal."""
    result = np.full(len(q), -np.inf)
    p = v[t]
    a, b, c = p.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    good = abs(normal[:, 2]) > 1.0e-11
    if not np.any(good) or not len(q):
        return result
    tree = sh.STRtree(sh.polygons(p[good, :, :2]))
    i, j = tree.query(sh.points(q[:, :2]), predicate="intersects")
    n = normal[good][j]
    base = a[good][j]
    z = base[:, 2] + np.sum((base[:, :2] - q[i, :2]) * n[:, :2], axis=1) / n[:, 2]
    np.maximum.at(result, i, z)
    return result


def v7(obj):
    from roof_lines import key

    hidden = set()
    for part in obj["pieces"]:
        if part["attributes"]["KIND"] == "RAISED":
            n = part["attributes"]["ROOF_N"]
            hidden.update(
                map(key, np.array(part["xyz"])[np.array(part["faces"][n : 2 * n])])
            )
    v = []
    t = []
    offset = 0
    for part in obj["pieces"]:
        n = part["attributes"]["ROOF_N"]
        y = np.asarray(part["xyz"])
        faces = np.array(part["faces"][:n])
        if hidden and part["attributes"]["KIND"] != "RAISED":
            faces = faces[[key(a) not in hidden for a in y[faces]]]
        t.append(faces + offset)
        v.append(y)
        offset += len(y)
    verts, _, idx, _ = unique_rows(np.vstack(v))
    tri = idx[np.vstack(t)]
    # Topmost height naturally accounts for the host beneath raised parts.
    return verts, tri


def bend(v, t):
    """Metres of shared roof edges bent 2 to 25 degrees."""
    edges = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    order = np.lexsort(edges.T)
    i = np.flatnonzero((np.diff(edges[order], axis=0) == 0).all(1))
    a, b, c = v[t].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1)[:, None]
    angle = np.degrees(
        np.arccos(
            np.clip(
                np.sum(n[order[i] % len(t)] * n[order[i + 1] % len(t)], axis=1), -1, 1
            )
        )
    )
    e = edges[order[i[(angle > 2) & (angle < 25)]]]
    return float(np.linalg.norm(v[e[:, 1], :2] - v[e[:, 0], :2], axis=1).sum())


def face_triangles(v, rings):
    """Triangulate in the dominant projection, retaining all original XYZ."""
    outer = v[rings[0]]
    e = outer - outer[0]
    n = np.cross(e, np.roll(e, -1, axis=0)).sum(0)
    if np.linalg.norm(n) < 1e-10:
        raise ValueError("degenerate_polygon")
    if len(rings) == 1 and len(outer) == 3:
        return [rings[0]]
    k = int(abs(n).argmax())
    lookup = {}
    coords = []
    for ring in rings:
        xy = v[ring][:, [(k + 1) % 3, (k + 2) % 3]]
        lookup.update(zip(map(tuple, xy), ring))
        coords.append(xy)
    p = sh.Polygon(coords[0], coords[1:])
    if not p.is_valid or p.area == 0:
        raise ValueError("bad_projection")
    tris = sh.get_coordinates(sh.constrained_delaunay_triangles(p)).reshape(-1, 4, 2)[
        :, :3
    ]
    out = np.array([[lookup[tuple(x)] for x in tri] for tri in tris])
    a, b, c = v[out].transpose(1, 0, 2)
    flip = np.cross(b - a, c - a) @ n < 0
    out[flip] = out[flip, ::-1]
    return out.tolist()


def local_loss(q, e, r):
    """Largest connected set of 1 m cells newly misfit by the proposed roof."""
    # Use sparse cell keys to bound memory even on long sparse structures.
    from scipy.stats import binned_statistic

    cells, idx, counts = np.unique(
        np.floor(q[:, :2]).astype(np.int64),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    errors = binned_statistic(
        idx.ravel(), [e, r], statistic="median", bins=np.arange(len(cells) + 1) - 0.5
    ).statistic
    old, new = errors
    bad = (counts >= 3) & (abs(new) > 0.5) & (abs(new) - abs(old) > 0.25)
    remaining = set(map(tuple, cells[bad]))
    biggest = 0
    while remaining:
        stack = [remaining.pop()]
        size = 0
        while stack:
            x, y = stack.pop()
            size += 1
            for key in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]:
                if key in remaining:
                    remaining.remove(key)
                    stack.append(key)
        biggest = max(biggest, size)
    return biggest


def measure(row, q, E, R):
    he = surface(*E, q)
    hr = surface(*R, q)
    valid = np.isfinite(he) & np.isfinite(hr)
    row.update(
        n=len(q),
        joint=int(valid.sum()),
        e_missing=int((~np.isfinite(he)).sum()),
        r_missing=int((~np.isfinite(hr)).sum()),
    )
    if valid.any():
        for label, h in [("e", he), ("r", hr)]:
            err = h[valid] - q[valid, 2]
            row[label + "_mae"] = float(abs(err).mean())
            row[label + "_p90"] = float(np.quantile(abs(err), 0.9))
            row[label + "_bias"] = float(err.mean())
            row[label + "_outliers"] = int((abs(err) > 0.5).sum())
        row["loss_cells"] = local_loss(
            q[valid], he[valid] - q[valid, 2], hr[valid] - q[valid, 2]
        )
        row["r_minus_e"] = row["r_mae"] - row["e_mae"]


def summary(rows):
    result = dict(parents=len(rows), states=dict(Counter(r["state"] for r in rows)))
    complete = [
        r for r in rows if "r_mae" in r and r["joint"] >= 25 and r["state"] == "ok"
    ]
    if not complete:
        return result
    result.update(
        scored=len(complete),
        returns=sum(r["joint"] for r in complete),
        roofer_wins=sum(r["r_minus_e"] < 0 for r in complete),
    )
    for label in ["e", "r"]:
        result[label] = {}
        for key in ["mae", "p90", "bias", "volume", "tri", "bend", "missing"]:
            vals = [r[label + "_" + key] for r in complete if label + "_" + key in r]
            if not vals:
                continue
            result[label][key] = dict(
                median=float(np.median(vals)),
                mean=float(np.mean(vals)),
                total=float(np.sum(vals)),
            )
        result[label]["weighted_mae"] = (
            sum(r[label + "_mae"] * r["joint"] for r in complete) / result["returns"]
        )
        result[label]["over_50cm"] = (
            sum(r[label + "_outliers"] for r in complete) / result["returns"]
        )
    ratio = np.array([r["r_volume"] / r["e_volume"] for r in complete])
    result["relative_volume"] = dict(
        median=float(np.median(ratio - 1)),
        median_absolute=float(np.median(abs(ratio - 1))),
        p90_absolute=float(np.quantile(abs(ratio - 1), 0.9)),
    )
    return result


def cityseq(folder):
    seen = set()
    paths = sorted(folder.rglob("*.city.jsonl"))
    if not paths:
        raise ValueError("no CityJSONSeq")
    for path in paths:
        with path.open() as src:
            head = json.loads(next(src))
            scale = np.array(head["transform"]["scale"])
            origin = np.array(head["transform"]["translate"])
            for obj in map(json.loads, src):
                buildings = [
                    (k, c)
                    for k, c in obj["CityObjects"].items()
                    if c["type"] == "Building"
                ]
                ((name, building),) = buildings
                attr = building.get("attributes", {})
                uid = attr.get("BID", name)
                if uid in seen:
                    raise ValueError("duplicate " + uid)
                seen.add(uid)
                yield uid, attr, obj, np.asarray(obj["vertices"]).reshape(
                    -1, 3
                ) * scale + origin


def batch_faces(v, shell):
    """Vectorize short simple faces. GEOS still chooses each constrained diagonal.
    Fall back in original order for ambiguous projection or malformed geometry,
    so the first rejection reason remains unchanged.
    """
    groups = {}
    result = [None] * len(shell)
    for i, rings in enumerate(shell):
        if len(rings) == 1 and 3 <= len(rings[0]) <= 8:
            groups.setdefault(len(rings[0]), []).append(i)
    for size, indices in groups.items():
        if len(indices) < 4:
            continue
        ids = np.asarray([shell[i][0] for i in indices])
        pts = v[ids]
        e = pts - pts[:, :1]
        normal = np.cross(e, np.roll(e, -1, axis=1)).sum(axis=1)
        if (np.linalg.norm(normal, axis=1) < 1e-9).any():
            continue
        if size == 3:
            for i in indices:
                result[i] = [shell[i][0]]
            continue
        axis = np.argmax(abs(normal), axis=1)
        proj = (axis[:, None] + [1, 2]) % 3
        xy = np.take_along_axis(pts, proj[:, None, :], axis=2)
        try:
            polygons = sh.polygons(xy)
            if not np.all(sh.is_valid(polygons) & (sh.area(polygons) > 0)):
                continue
            tri = sh.constrained_delaunay_triangles(polygons)
            if np.any(sh.get_num_geometries(tri) != size - 2):
                continue
            coords = sh.get_coordinates(tri).reshape(len(ids), size - 2, 4, 2)[:, :, :3]
        except (ValueError, sh.errors.GEOSException):
            continue
        # Map each projected corner back to exactly one original 3D vertex.
        match = (coords[:, :, :, None, :] == xy[:, None, None, :, :]).all(axis=-1)
        if np.any(match.sum(axis=-1) != 1):
            continue
        out = ids[np.arange(len(ids))[:, None, None], match.argmax(axis=-1)]
        a, b, c = v[out].transpose(2, 0, 1, 3)
        dot = np.matmul(np.cross(b - a, c - a), normal[:, :, None])[:, :, 0]
        if (np.abs(dot) < 1e-10).any():
            continue
        flip = dot < 0
        out[flip] = out[flip][:, ::-1]
        for i, t in zip(indices, out.tolist()):
            result[i] = t
    for i, rings in enumerate(shell):
        yield result[i] if result[i] is not None else face_triangles(v, rings)


def parse(obj, v):
    roof = []
    rest = []
    count = 0
    solids = 0
    vol = 0.0
    for child in obj["CityObjects"].values():
        for geo in child.get("geometry", []):
            if str(geo["lod"]) != "2.2" or geo["type"] != "Solid":
                continue
            semantics = geo["semantics"]
            if len(geo["boundaries"]) != 1:
                raise ValueError("interior_shell")
            faces = []
            for triangles, key in zip(
                batch_faces(v, geo["boundaries"][0]),
                semantics["values"][0],
                strict=True,
            ):
                isroof = semantics["surfaces"][key]["type"] == "RoofSurface"
                faces.extend(triangles)
                (roof if isroof else rest).extend(triangles)
                count += int(isroof)
            if not faces:
                raise ValueError("no_faces")
            # Collapse duplicate XYZ only to check for hidden topological defects.
            f = np.asarray(faces)
            points, _, idx, _ = unique_rows(v[f.ravel()])
            vol += validate(points, idx.reshape(-1, 3))
            problem = topology(idx.reshape(-1, 3), len(points))
            if problem:
                raise ValueError(problem)
            solids += 1
    if not roof:
        raise ValueError("no_lod22")
    return np.asarray(roof + rest), len(roof), count, solids, vol


def _open(cache, meta, extent):
    global _survey
    _survey = Mosaic(cache, meta, extent)


def _score(job):
    uid, attr, obj, v, line, p, epsg, masked, hole = job
    e = json.loads(line)
    row = dict(
        PARENT_ID=uid,
        GROUP_KEY="E" + str(epsg) + "_" + uid,
        state="ok",
        mode=attr.get("rf_extrusion_mode"),
        codes=attr.get("rf_val3dity_lod22"),
        area_m2=p.area,
        e_method=e.get("METHOD"),
        e_volume=e.get("TOTAL_M3"),
        r_reported=attr.get("rf_volume_lod22"),
        e_caps=sum(
            part["attributes"]["KIND"] == "RAISED" for part in e.get("pieces", [])
        ),
    )
    try:
        f, nt, nplanes, nsolids, vol = parse(obj, v)
    except (ValueError, RuntimeError, sh.errors.GEOSException) as exc:
        row["state"] = "roofer_" + str(exc)
        return row, None
    if "failure" in e:
        row["state"] = "eaves_" + e["failure"]
        return row, None
    if row["mode"] != "standard":
        row["state"] = "fallback"
    E = v7(e)
    R = (v, f[:nt])
    row.update(
        r_roofs=nplanes,
        r_solids=nsolids,
        r_volume=vol,
        volume_pct=100 * (vol / e["TOTAL_M3"] - 1),
        e_tri=len(E[1]),
        r_tri=nt,
        e_bend=bend(*E),
        r_bend=bend(*R),
    )
    row["r_ground"] = attr.get("rf_h_ground")
    row["r_low_coverage"] = attr.get("rf_pointcloud_unusable")
    if masked and hole is None:
        row["state"] = "too_small"
        return row, None
    q = _survey.query(p.bounds)
    q = q[q[:, 3] == 6, :3]
    if masked:
        x, y, r = hole
        q = q[np.round(np.linalg.norm(q[:, :2] - [x, y], axis=1), 6) < r]
    else:
        q = q[sh.contains_xy(p.buffer(-0.20), *q[:, :2].T)]
    measure(row, q, E, R)

    return row, None if masked else (v, f)


def compare(a):
    a.out.mkdir(parents=True, exist_ok=False)
    meta = [json.loads(p.read_text()) for p in sorted(a.cache.glob("*/info.json"))]
    if len({r["epsg"] for r in meta}) != 1:
        raise ValueError("One CRS required")
    boxes = np.array([r["bounds"] for r in meta])
    extent = np.r_[boxes[:, :2].min(0), boxes[:, 2:].max(0)]
    plans = outlines(a.root)
    holes = json.loads((a.root / "holes.json").read_text()) if a.mask else {}
    base = volume_lines(a.eaves)
    if set(base) != set(plans):
        raise ValueError("different parent sets")
    rows = {}
    with Writer(str(a.out / "roofer.shp"), shapeType=shapefile.MULTIPATCH) as w:
        w.field("PARENT_ID", "C", 35)
        w.field("GROUP_KEY", "C", 48)
        w.field("STATUS", "C", 16)
        w.field("R_M3", "N", 21, 6)
        w.field("E_M3", "N", 21, 6)
        w.field("ROOFS", "N", 10)
        jobs = (
            (
                uid,
                attr,
                obj,
                v,
                base[uid],
                plans[uid],
                meta[0]["epsg"],
                a.mask,
                holes.get(uid),
            )
            for uid, attr, obj, v in cityseq(a.roofer)
        )
        for row, mesh in run_jobs(
            _score, jobs, getattr(a, "workers", 1), _open, (a.cache, meta, extent)
        ):
            uid = row["PARENT_ID"]
            rows[uid] = row
            if mesh is not None:
                put_mesh(w, *mesh)
                w.record(
                    uid,
                    row["GROUP_KEY"],
                    row["state"],
                    row["r_volume"],
                    row["e_volume"],
                    row["r_roofs"],
                )
    if a.mask:
        for ext in ["shp", "dbf", "shx"]:
            (a.out / ("roofer." + ext)).unlink()
    else:
        shutil.copyfile(a.root / "roofs.prj", a.out / "roofer.prj")
    for uid in plans.keys() - rows.keys():
        rows[uid] = dict(PARENT_ID=uid, state="roofer_missing")
    out = list(rows.values())
    build.csvfile(a.out / "scores.csv", out)
    result = summary(out)
    print(json.dumps(result, indent=2))
    (a.out / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["root", "cache", "eaves", "roofer", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--mask", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    compare(p.parse_args())
