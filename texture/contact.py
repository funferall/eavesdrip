"""Fit only the foundation perimeter to a DEM, preserving source roofs and XY."""

import itertools
import json
from collections import Counter

import numpy as np
from pyproj import CRS

from fast import unique_rows
from partition import boundary, validate
from verify import topology


class Terrain:
    """Piecewise planar DEM surface. Pixel centers, NE to SW diagonal."""

    def __init__(self, path, survey):
        import rasterio

        with rasterio.open(path) as src:
            c = CRS(src.crs)
            if not (
                c.is_compound
                and survey.is_compound
                and c.sub_crs_list[0].equals(
                    survey.sub_crs_list[0], ignore_axis_order=True
                )
                and c.sub_crs_list[1].to_epsg()
                == survey.sub_crs_list[1].to_epsg()
                == 5703
            ):
                raise ValueError(
                    "DEM must match the horizontal survey CRS and NAVD88 metres"
                )
            t = src.transform
            if t.b or t.d or t.a <= 0 or t.a != -t.e or min(src.shape) < 2:
                raise ValueError("Expected north-up DEM with square pixels")
            self.z = src.read(1, masked=True).astype("f8").filled(np.nan)
            self.step = np.array([t.a, t.e])
            self.origin = np.array([t.c + t.a * 0.5, t.f + t.e * 0.5])
            self.touched = np.zeros(self.z.shape, dtype=bool)

    def pixel(self, points):
        return (points[..., :2] - self.origin) / self.step

    def sample(self, xy, remember=False):
        uv = self.pixel(xy)
        h, w = self.z.shape
        good = ((uv >= 0) & (uv <= [w - 1, h - 1])).all(axis=1)
        pos = np.clip(np.floor(uv).astype(int), 0, [w - 2, h - 2])
        j, i = pos.T
        x, y = (uv - pos).T
        # Weights of NW, NE, SW, SE in the two triangles.
        b = np.maximum(x + y - 1, 0)
        weights = np.c_[np.maximum(1 - x - y, 0), x - b, y - b, b]
        corners = np.c_[
            self.z[i, j], self.z[i, j + 1], self.z[i + 1, j], self.z[i + 1, j + 1]
        ]
        if remember:
            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                self.touched[i[good] + dy, j[good] + dx] = True
        values = np.where(weights > 1e-9, corners * weights, 0).sum(1)
        return np.where(good, values, np.nan)

    def profile(self, lines):
        """Visit every grid and diagonal crossing. Residual extrema occur here."""
        p = self.pixel(lines)
        p = np.concatenate([p, p.sum(axis=2, keepdims=True)], axis=2)
        lengths = np.linalg.norm(lines[:, 0, :2] - lines[:, 1, :2], axis=1)
        if (lengths <= 1e-7).any() or lengths.max() > 1e6:
            raise ValueError("invalid perimeter")
        # Sort all fractions together, retaining the two ends of every segment.
        idx = np.arange(len(lines))
        keys = [idx * 2.0, idx * 2.0 + 1]
        for a, b in p.transpose(2, 1, 0):
            start = np.floor(np.minimum(a, b)).astype(int) + 1
            count = np.maximum(0, np.ceil(np.maximum(a, b)).astype(int) - start)
            ids = np.repeat(idx, count)
            n = np.arange(len(ids)) - np.repeat(count.cumsum() - count, count)
            frac = (start[ids] + n - a[ids]) / (b[ids] - a[ids])
            keys.append(ids * 2.0 + frac)
        key = np.unique(np.concatenate(keys))
        ids = (key / 2).astype(int)
        u = key - ids * 2
        xyz = lines[ids, 0] + u[:, None] * (lines[ids, 1] - lines[ids, 0])
        ends = np.flatnonzero(u == 1)
        between = np.delete((xyz[:-1] + xyz[1:]) * 0.5, ends[:-1], axis=0)
        # Mark all crossed cells for the adaptive preview, including cells whose
        # only two intersections lie exactly on the far boundaries.
        mid = self.sample(between, remember=True)
        z = self.sample(xyz, remember=True)
        if not np.isfinite(z).all() or not np.isfinite(mid).all():
            raise ValueError("missing DEM support")
        return u, xyz, z, ends


def simplify(u, z, tolerance):
    """Retain breakpoints until every linear piece is within tolerance vertically."""
    pending = [(0, len(u) - 1)]
    keep = [0, len(u) - 1]
    while pending:
        a, b = pending.pop()
        if b - a <= 1:
            continue
        v = (u[a + 1 : b] - u[a]) / (u[b] - u[a])
        diff = abs(z[a + 1 : b] - (z[a] + v * (z[b] - z[a])))
        k = diff.argmax()
        if diff[k] > tolerance:
            split = a + 1 + k
            keep.append(split)
            pending.extend(((a, split), (split, b)))
    return sorted(keep)


def subdivide(v, f, base, edges, dem, report, limit, closed, walls):
    u, original, z, ends = dem.profile(v[edges])
    residual = original[:, 2] - z
    report.update(
        checks=len(z),
        before_above_m=float(max(0, residual.max())),
        before_below_m=float(max(0, -residual.min())),
        before_max_m=float(abs(residual).max()),
    )
    if abs(residual).max() > limit:
        raise ValueError("shift limit")
    x = v.copy()
    added = []
    cuts = {}
    err = 0.0
    start = 0
    for (a, b), end in zip(edges, ends, strict=True):
        s = slice(start, end + 1)
        x[a, 2], x[b, 2] = z[start], z[end]
        keep = simplify(u[s], z[s], 0.005)
        err = max(err, float(abs(np.interp(u[s], u[s][keep], z[s][keep]) - z[s]).max()))
        if len(keep) > 2:
            m = len(v) + len(added)
            for k in keep[1:-1]:
                point = original[start + k].copy()
                point[2] = z[start + k]
                added.append(point)
            cuts[a, b] = list(range(m, m + len(keep) - 2))
            cuts[b, a] = cuts[a, b][::-1]
        start = end + 1
    # Split both sides of a shared edge. Multiple cuts on different edges of
    # the same floor triangle require an interior fan, never a T-junction.
    foot = np.zeros(len(v), bool)
    foot[edges.ravel()] = True
    incident = foot[f].sum(1) >= 2
    pieces = []
    owner = []
    for pos in np.flatnonzero(incident):
        face = f[pos]
        hits = [j for j in range(3) if (face[j], face[(j + 1) % 3]) in cuts]
        if len(hits) == 1:
            a, b, c = np.roll(face, -hits[0])
            chain = [a, *cuts[a, b], b]
            pieces.extend((l, r, c) for l, r in itertools.pairwise(chain))
            owner.extend([pos] * (len(chain) - 1))
        elif hits:
            if not base[pos]:
                raise ValueError("ambiguous wall")
            ring = []
            for a, b in zip(face, np.roll(face, -1)):
                ring.extend([a, *cuts.get((a, b), [])])
            c = len(v) + len(added)
            added.append(x[face].mean(0))
            pieces.extend((l, r, c) for l, r in zip(ring, ring[1:] + ring[:1]))
            owner.extend([pos] * len(ring))
        else:
            incident[pos] = False
    xf = np.vstack([f[~incident], np.asarray(pieces, dtype=int).reshape(-1, 3)])
    owner = np.r_[np.flatnonzero(~incident), np.asarray(owner, dtype=int)]
    if added:
        x = np.vstack([x, added])
    a, b, c = x[xf].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    a, b, c = v[f].transpose(1, 0, 2)
    old = np.cross(b - a, c - a)
    wall = ~base[owner]
    if (np.sum(normals[wall] * old[owner[wall]], axis=1) <= 0).any():
        raise ValueError("wall inversion")
    if closed:
        vol = validate(x, xf)
        issue = topology(xf, len(x))
        if issue:
            raise ValueError(issue)
        report["fitted_volume_m3"] = vol
        if walls is not None:
            # Classify with the input triangle, since a tilted floor may be steep.
            length = np.linalg.norm(old, axis=1)
            mask = (~base) & (abs(old[:, 2]) <= 0.3 * length) & (length > 2e-10)
            walls.append(x[xf[mask[owner]]])
    report.update(after_max_m=err, inserted_vertices=len(added))
    return x[xf]


def fit(triangles, dem, limit=1.5, *, bottom=None, walls=None):
    """Closed survey solid, or display-only prism walls at a known bottom."""
    report = {}
    try:
        v, _, inv, _ = unique_rows(triangles.reshape(-1, 3))
        f = inv.reshape(-1, 3)
        if bottom is None:
            a, b, c = triangles.transpose(1, 0, 2)
            nz = np.cross(b - a, c - a)[:, 2]
            span = np.linalg.norm((b - a)[:, :2], axis=1) + np.linalg.norm(
                (c - a)[:, :2], axis=1
            )
            base = nz < -np.maximum(span * 2e-5, 1e-9)
            # A floor faces clearly down (more than ~6 degrees off vertical). Cut walls
            # of split pieces, written at 0.1 mm from float32 booleans, lean 1e-5..1e-3
            # and stay walls; otherwise the floor plane would take in their 10 m tops.
            base &= nz < -0.1 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
            if not base.any():
                raise ValueError("no floor")
            # Reject overhangs, multiple floor levels or shared roof vertices.
            low = v[np.unique(f[base])]
            xy = np.c_[low[:, :2] - low[:, :2].mean(0), np.ones(len(low))]
            coef, _, rank, _ = np.linalg.lstsq(xy, low[:, 2], rcond=None)
            if rank != 3 or abs(xy @ coef - low[:, 2]).max() > 0.002:
                raise ValueError("nonplanar source grade")
            # Recover very narrow floor faces after coordinate quantization.
            # A nearly vertical wall can have a tiny negative projected area too.
            height = (v[:, :2] - low[:, :2].mean(0)) @ coef[:2] + coef[2]
            base |= (nz < 0) & (abs(v[:, 2] - height)[f] < 0.002).all(1)
            edges = boundary(f[base])
            roof = nz > 0.3 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
            if np.intersect1d(edges, f[roof]).size:
                raise ValueError("shared roof vertex")
        else:
            base = np.zeros(len(f), bool)
            pairs = np.stack([f.ravel(), np.roll(f, -1, axis=1).ravel()], 1)
            edges = pairs[(v[pairs, 2] == bottom).all(1)]
        if not len(edges):
            raise ValueError("no perimeter")
        result = subdivide(v, f, base, edges, dem, report, limit, bottom is None, walls)
        report["status"] = "fitted"
        return result, report
    except (ValueError, np.linalg.LinAlgError) as exc:
        report["status"] = "review"
        report["reason"] = str(exc)
        report["after_max_m"] = report.get("before_max_m")
        return triangles, report


def summarize(records):
    valid = [d for d in records if d["status"] == "fitted"]
    return {
        "fitted": len(valid),
        "review": dict(
            Counter(d["reason"] for d in records if d["status"] != "fitted")
        ),
        "before_max_m": max((d["before_max_m"] for d in valid), default=None),
        "after_max_m": max((d["after_max_m"] for d in valid), default=None),
    }


def prepare(features, dem, limit):
    """Keep the survey solids untouched. The export owns its fitted copies."""
    fitted, records, display = {}, {}, {}
    for at, tri in features:
        uid = at["PARENT_ID"]
        wall = []
        fitted[uid], report = fit(tri, dem, limit, walls=wall)
        if wall:
            display[uid] = wall[0]
        records[uid] = {"solid": report}
    return fitted, records, display


def save_report(out, records, limit):
    counts = {
        k: summarize([r[k] for r in records.values()])
        for k in ("solid", "detail", "overview")
    }
    document = {
        "summary": counts,
        "max_shift_m": limit,
        "tolerance_m": 0.005,
        "surface": "DEM centers, NE-SW diagonal",
        "buildings": records,
    }
    (out / "contact.json").write_text(json.dumps(document, allow_nan=False, indent=2))
    return counts
