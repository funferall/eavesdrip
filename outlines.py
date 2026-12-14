"""Identify and regularize roof outlines solely from classified lidar."""

import numpy as np
import shapely as sh
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import contourpy
from fast import median


def coarse(xy, extent, xp=np):
    """Candidate neighborhoods, not final outlines. Absolute grid alignment."""
    low = np.floor(np.array(extent[:2]) * 2) / 2
    size = np.ceil((np.array(extent[2:]) - low) * 2).astype(int) + 1
    if np.prod(size) > 150_000_000:
        raise ValueError("work extent too large, subdivide")
    ix = np.floor((xy - low) * 2).astype(np.int32)
    if xp is np:
        a = np.zeros(size[::-1], bool)
        a[ix[:, 1], ix[:, 0]] = 1
        mask = ndi.binary_dilation(a, np.ones((5, 5), bool))
    else:
        import cupyx.scipy.ndimage as gpu

        a = xp.zeros(tuple(int(s) for s in size[::-1]), bool)
        ij = xp.asarray(ix)
        a[ij[:, 1], ij[:, 0]] = True
        mask = gpu.maximum_filter(a.astype(xp.uint8), size=5).get() > 0
    labels, n = ndi.label(mask, np.ones((3, 3)))
    counts = np.bincount(labels[ix[:, 1], ix[:, 0]], minlength=n + 1)
    for i, r in enumerate(ndi.find_objects(labels), 1):
        if counts[i] < 25:
            continue
        y, x = r
        yield (
            *low + [x.start * 0.5, y.start * 0.5],
            *low + [x.stop * 0.5, y.stop * 0.5],
        ), i, labels, low


def regularize(ring, points):
    # Estimate orientation modulo 90 degrees. Fit offsets to the outer band
    # of class 6 points. Oblique features and poorly supported edges survive.
    a = np.array(ring.coords)[:-1]
    b = np.roll(a, -1, axis=0)
    edges = b - a
    lengths = np.linalg.norm(edges, axis=1)
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    moment = np.average(np.exp(4j * angles), weights=lengths**1.65)
    main = np.angle(moment) / 4
    snapped = main + np.rint((angles - main) / (np.pi / 2)) * np.pi / 2
    use = (abs(snapped - angles) < np.deg2rad(14)) & (abs(moment) > 0.42)
    theta = np.where(use, snapped, angles)
    directions = np.c_[np.cos(theta), np.sin(theta)]
    normal = directions[:, [1, 0]] * [-1, 1]
    centers = (a + b) / 2
    offsets = (normal * centers).sum(1)
    for i in range(len(a)):
        # Ring orientation independent. Data must be on one side locally.
        if lengths[i] < 1.8:
            continue
        xy = points - centers[i]
        lateral = xy @ normal[i]
        good = (abs(xy @ directions[i]) < lengths[i] * 0.42) & (abs(lateral) < 0.85)
        if good.sum() < 10:
            continue
        s = lateral[good]
        centre = median(s)
        if abs(centre) < 0.16:
            continue
        sign = np.sign(centre)
        adjust = sign * (np.quantile(s * sign, 0.035) - 0.04)
        offsets[i] += np.clip(adjust, -0.23, 0.23)
    out = a.copy()
    for i in range(len(a)):
        M = normal[[i - 1, i]]
        if abs(np.linalg.det(M)) < 0.22:
            continue
        v = np.linalg.solve(M, offsets[[i - 1, i]])
        if np.linalg.norm(v - a[i]) < 0.72:
            out[i] = v
    return out


def outlines(cloud, belongs, origin, repair=False):
    pts = cloud[belongs, :2]
    low = np.floor(pts.min(0)) - 2
    size = (np.ceil(pts.max(0)) - low + 2).astype(int) * 4
    if np.prod(size) > 36000000:
        raise ValueError("oversize_cluster")
    counts = np.zeros(size[::-1], np.float32)
    ix = np.floor((pts - low) * 4).astype(int)
    np.add.at(counts, (ix[:, 1], ix[:, 0]), 1)
    # A capped density prevents flight line overlap from bridging empty space.
    d = ndi.gaussian_filter(np.minimum(counts, 2), 1.45)
    local = ndi.maximum_filter(ndi.uniform_filter(d, 5), size=11)
    mask = d > np.clip(0.39 * local, 0.095, 0.46)
    mask = ndi.binary_closing(
        mask, ndi.iterate_structure(ndi.generate_binary_structure(2, 1), 2)
    )
    contours, ends = contourpy.contour_generator(
        z=mask, fill_type="OuterOffset"
    ).filled(0.5, 2.0)
    for coords, limits in zip(contours, ends):
        rings = np.split(low + (coords + 0.5) / 4, limits[1:-1])
        shell = sh.Polygon(rings[0])
        if shell.area < 10:
            continue
        retained = []
        infill = 0.0
        flags = []
        for ring in rings[1:]:
            hole = sh.Polygon(ring)
            if hole.area < 1.5:
                infill += hole.area
                continue
            ground = cloud[cloud[:, 3] == 2, :2]
            interior = hole.buffer(-0.22)
            ng = sh.contains_xy(interior, *ground.T).sum()
            if ng >= max(4, interior.area * 0.6):
                retained.append(ring)
                flags.append("court")
            elif hole.area > max(40.0, 0.27 * shell.area):
                # Ambiguous large void, don't decide whether it is a courtyard.
                flags.append("ambiguous_void")
                retained.append(ring)
            else:
                infill += hole.area
        raw = sh.Polygon(rings[0], retained)
        if not raw.is_valid:
            raw = sh.make_valid(raw)
        if raw.geom_type != "Polygon" or raw.area < 10:
            continue
        approx = raw.simplify(0.43, preserve_topology=True)
        reg = sh.Polygon(
            regularize(approx.exterior, pts),
            [regularize(r, pts) for r in approx.interiors],
        )
        if (
            reg.is_valid
            and 0.9 < reg.area / raw.area < 1.1
            and reg.hausdorff_distance(raw) < 0.95
        ):
            p = reg.simplify(0.08)
        else:
            p = approx
            flags.append("irregular")
        rect = p.minimum_rotated_rectangle
        if (
            not retained
            and p.area / rect.area > 0.955
            and p.hausdorff_distance(rect) < 0.72
        ):
            # Refit the four sides to central edge bands instead of letting
            # a single protruding return expand the whole rectangle.
            adjusted = sh.Polygon(regularize(rect.exterior, pts))
            if adjusted.is_valid and 0.96 < adjusted.area / p.area < 1.04:
                p = adjusted
        p = sh.set_precision(sh.set_precision(p, 0.001), 0.0)
        if p.geom_type != "Polygon" or p.is_empty:
            raise ValueError("invalid_outline")
        before = p.area
        if repair:
            p = repair_notch(p, cloud)
            if p.area > before + 0.1:
                flags.append("inferred_edge")
        if infill > 3:
            flags.append("infill")
        # Narrow connections indicate possible merges. These are candidates,
        # never asserted to be separate buildings or separate tax parcels.
        inner = p.buffer(-0.8)
        if (
            inner.geom_type == "MultiPolygon"
            and sum(g.area > 5 for g in inner.geoms) > 1
        ):
            flags.append("neck")
        boundary = sh.get_coordinates(sh.segmentize(p.exterior, 0.5))
        gaps = cKDTree(pts).query(boundary)[0]
        edge = p.exterior.buffer(0.85)
        l, b, r, t = edge.bounds
        near = (
            (cloud[:, 3] >= 5)
            & (cloud[:, 0] >= l)
            & (cloud[:, 0] <= r)
            & (cloud[:, 1] >= b)
            & (cloud[:, 1] <= t)
        )
        near[near] = sh.contains_xy(edge, *cloud[near, :2].T)
        veg = np.sum(near & (cloud[:, 3] == 5))
        bld = np.sum(near & (cloud[:, 3] == 6))
        fraction = veg / max(1, veg + bld)
        if gaps.max() > 1.15:
            flags.append("edge_gap")
        if fraction > 0.22:
            flags.append("tree_edge")
        elif veg > 15:
            # Localized canopy can hide a single corner of an otherwise clear roof.
            canopy = cloud[near & (cloud[:, 3] == 5), :3]
            local_roof = cloud[near & (cloud[:, 3] == 6), :3]
            if len(local_roof) > 12:
                h = local_roof[cKDTree(local_roof[:, :2]).query(boundary)[1], 2]
                ids = cKDTree(canopy[:, :2]).query_ball_point(boundary, 1.35)
                covered = np.array(
                    [(canopy[k, 2] > z + 1).sum() >= 5 for k, z in zip(ids, h)]
                )
                if (
                    np.convolve(
                        np.r_[covered, covered[:5]], np.ones(6), mode="valid"
                    ).max()
                    >= 5
                ):
                    flags.append("local_canopy")
        if raw.area > 1500:
            flags.append("large")
        yield p, dict(
            infill_m2=infill,
            edge_add_m2=p.area - before,
            edgeveg=fraction,
            edge_gap_m=gaps.max(),
            raw_m2=raw.area,
        ), flags


def repair_notch(p, cloud):
    """Test one small indentation backed by class 5 evidence. Never extend a corner."""
    xy = np.array(p.exterior.coords)[:-1]
    n = len(xy)
    if n < 7:
        return p
    delta = np.roll(xy, -1, axis=0) - xy
    length = np.linalg.norm(delta, axis=1)
    axis = delta / np.maximum(length[:, None], 1e-6)
    ground = cloud[cloud[:, 3] == 2, :2]
    veg = cloud[cloud[:, 3] == 5, :3]
    roof = cloud[cloud[:, 3] == 6, :3]
    if len(veg) < 8:
        return p
    for i in np.flatnonzero(length > 1.6):
        u = axis[i]
        v = np.array([-u[1], u[0]])
        a = xy[(i + 1) % n]
        for count in range(3, min(n - 2, 11)):
            j = (i + count) % n
            if length[j] < 1.6 or axis[j] @ u < 0.988:
                continue
            diff = xy[j] - a
            width = diff @ u
            if abs(diff @ v) > 0.3 or not 1.2 < width < 7:
                continue
            verts = xy[(j + np.arange(n - count + 2)) % n]
            g = sh.Polygon(verts, p.interiors)
            if (
                not g.is_valid
                or not g.contains(p)
                or not 0.65 < g.area - p.area < min(16, 0.12 * p.area)
            ):
                continue
            added = g.difference(p)
            if sh.contains_xy(added.buffer(-0.4), *ground.T).sum() > 1:
                continue
            across = (roof[:, :2] - a) @ u
            close = abs((roof[:, :2] - a) @ v) < 1.3
            left = close & (across > -2.25) & (across < 0)
            right = close & (across > width) & (across < width + 2.25)
            if min(left.sum(), right.sum()) < 10:
                continue
            q = roof[left | right]
            mat = np.c_[q[:, :2], np.ones(len(q))]
            c = np.linalg.lstsq(mat, q[:, 2], rcond=None)[0]
            if (
                np.linalg.norm(c[:2]) > 1.5
                or np.percentile(abs(mat @ c - q[:, 2]), 85) > 0.2
            ):
                continue
            hits = veg[sh.contains_xy(added, *veg[:, :2].T)]
            e = hits[:, 2] - (hits[:, :2] @ c[:2] + c[2])
            supported = (abs(e) < 0.18) | (e > 1.25)
            if supported.sum() < max(8, added.area * 1.5):
                continue
            bins = np.unique(np.floor((hits[supported, :2] - a) @ u))
            if len(bins) < max(2, 0.5 * width):
                continue
            return g
    return p
