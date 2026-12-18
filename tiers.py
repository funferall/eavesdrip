"""Rebuild a parent as flat height tiers when its LiDAR roof is flat or stepped.

Used for parents that keep V7 geometry under the regular policy. A smoothed TIN
over a flat roof sags between returns and blends towers into podiums. Flat tiers
give level roofs and vertical steps. Pitched roofs fail the fit gate and keep V7.
"""

import numpy as np
import shapely as sh
from scipy import ndimage as ndi

CELL = 0.5


def levels(h, tol, min_cells):
    """Height clusters from a 0.25 m histogram, strongest first, merged within tol."""
    edges = np.arange(np.floor(h.min() * 4) / 4 - 0.25, h.max() + 0.5, 0.25)
    hist, edges = np.histogram(h, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    peaks = []
    for k in np.argsort(-hist, kind="stable"):
        if hist[k] < min_cells / 2:
            break
        if all(abs(centers[k] - p) > tol for p in peaks):
            peaks.append(centers[k])
    return np.sort(peaks)


def regions(plan, pts, zref, tol=1.0, min_area=12.0, snap=0.4):
    """Label a 0.5 m height raster into flat levels. Returns [(height, polygon)]."""
    x0, y0, x1, y1 = plan.bounds
    nx, ny = int(np.ceil((x1 - x0) / CELL)), int(np.ceil((y1 - y0) / CELL))
    H = np.full((ny, nx), np.nan)
    i = np.clip(((pts[:, 0] - x0) / CELL).astype(int), 0, nx - 1)
    j = np.clip(((y1 - pts[:, 1]) / CELL).astype(int), 0, ny - 1)
    np.fmax.at(H, (j, i), pts[:, 2] - zref)
    xs = x0 + (np.arange(nx) + 0.5) * CELL
    ys = y1 - (np.arange(ny) + 0.5) * CELL
    inside = sh.contains_xy(plan, xs[None, :], ys[:, None])
    if not np.isfinite(H[inside]).any():
        raise ValueError("tiers_empty")
    _, (jj, ii) = ndi.distance_transform_edt(~np.isfinite(H), return_indices=True)
    F = ndi.median_filter(H[jj, ii], size=3)
    min_cells = min_area / CELL**2
    peaks = levels(F[inside], tol, min_cells)
    if not len(peaks):
        raise ValueError("tiers_no_level")
    lab = np.full(F.shape, -1)
    lab[inside] = np.argmin(abs(F[inside][:, None] - peaks[None, :]), axis=1)
    # Absorb small blobs into their most common neighbour.
    for _ in range(3):
        changed = False
        for k in range(len(peaks)):
            cc, n = ndi.label(lab == k)
            if not n:
                continue
            sizes = ndi.sum(np.ones_like(cc), cc, range(1, n + 1))
            for r in np.flatnonzero(sizes < min_cells) + 1:
                blob = cc == r
                ring = ndi.binary_dilation(blob) & ~blob & (lab >= 0)
                if ring.any():
                    lab[blob] = np.bincount(lab[ring]).argmax()
                    changed = True
        if not changed:
            break
    out = []
    for k, peak in enumerate(peaks):
        m = lab == k
        if m.sum() < min_cells:
            continue
        raw = H[m]
        raw = raw[np.isfinite(raw)]
        level = float(np.median(raw)) if len(raw) > 4 else float(peak)
        r, c = np.nonzero(m)
        cells = sh.box(x0 + c * CELL, y1 - (r + 1) * CELL, x0 + (c + 1) * CELL, y1 - r * CELL)
        g = sh.union_all(cells)
        out.append((level, g))
    return out


def nest(plan, tiers, snap=0.4):
    """Nested footprints: level k covers every region at least as tall (no gaps)."""
    tiers = sorted(tiers, key=lambda t: t[0])
    result = []
    for k, (h, _) in enumerate(tiers):
        if k == 0:
            R = plan
        else:
            R = sh.union_all([g for _, g in tiers[k:]])
            R = R.simplify(CELL * 0.9)
            R = R.buffer(snap, join_style="mitre").buffer(-snap, join_style="mitre")
            R = R.buffer(-snap, join_style="mitre").buffer(snap, join_style="mitre")
            R = sh.make_valid(R.intersection(plan))
            R = sh.unary_union([g for g in sh.get_parts(R) if g.area >= 4.0])
            if R.is_empty:
                continue
            # Keep each step at least a little inside the outline.
            R = R.buffer(0)
        result.append((h, R))
    # Drop tiers whose footprint vanished or barely differ in height.
    keep = []
    for h, R in result:
        if keep and h - keep[-1][0] < 0.5:
            continue
        keep.append((h, R))
    return keep


def solid(plan, tiers, co, o, zref):
    """Union of flat prisms; floor vertices follow the V7 grade plane."""
    import manifold3d as m3

    origin = np.floor(np.asarray(plan.centroid.coords[0]))
    body = None
    for h, R in tiers:
        for g in sh.get_parts(sh.orient_polygons(R)):
            g = sh.transform(g, lambda xy: xy - origin)
            rings = [np.asarray(g.exterior.coords)[:-1]] + [
                np.asarray(r.coords)[:-1] for r in g.interiors
            ]
            cs = m3.CrossSection(rings)
            prism = m3.Manifold.extrude(cs, float(h + 50.0)).translate((0, 0, -50.0))
            body = prism if body is None else body + prism
    if body is None or body.status() != m3.Error.NoError:
        raise ValueError("tiers_boolean")
    mesh = body.to_mesh()
    v = np.asarray(mesh.vert_properties, float)[:, :3]
    f = np.asarray(mesh.tri_verts, np.int64)
    if body.genus() != 0 and body.genus() < 0:
        raise ValueError("tiers_genus")
    v[:, :2] += origin
    # Put float32 vertices back on the exact input corners so faces stay noded.
    from scipy.spatial import cKDTree
    corners = np.unique(np.concatenate([
        sh.get_coordinates(sh.get_parts(sh.orient_polygons(R))) for _, R in tiers
    ]), axis=0)
    d, i = cKDTree(corners).query(v[:, :2])
    near = d < 1e-3
    v[near, :2] = corners[i[near]]
    v[~near, :2] = np.round(v[~near, :2], 5)
    low = v[:, 2] < -49.0
    top = ~low
    # Exact tier heights (float32 noise removed), then floor on the grade plane.
    hs = np.array([h for h, _ in tiers])
    k = np.argmin(abs(v[top, 2][:, None] - hs[None, :]), axis=1)
    if np.max(abs(v[top, 2] - hs[k])) > 1e-3:
        raise ValueError("tiers_height")
    v[top, 2] = np.round(zref + hs[k], 5)
    v[low, 2] = np.c_[v[low, :2] - o, np.ones(low.sum())] @ co
    return v, f


def build(plan, pts, co, o, base_mae, base_p90, area_limit=1.0, relaxed=False, target_m3=None):
    """Return (v, f, stats) or raise ValueError when tiers do not fit.

    relaxed (the --flat fallback) drops the flat-share test, allows at most
    RELAXED["max_tiers"] levels and a larger error cost, but requires the
    volume to stay within RELAXED["volume"] of target_m3 (the V7 volume).
    """
    from partition import validate
    from verify import topology
    from roofer_score import surface

    inner = plan.buffer(-0.2)
    pts = pts[sh.contains_xy(inner, *pts[:, :2].T)]
    if len(pts) < 50:
        raise ValueError("tiers_sparse")
    zref = float(np.r_[np.asarray(plan.centroid.coords[0]) - o, 1] @ co)
    t = nest(plan, regions(plan, pts, zref))
    if not t:
        raise ValueError("tiers_none")
    if relaxed and len(t) > RELAXED["max_tiers"]:
        raise ValueError("tiers_many")
    if t[0][0] < 2.0:
        raise ValueError("tiers_low")
    v, f = solid(plan, t, co, o, zref)
    a, b, c = v[f].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    # Walls must be exactly vertical so the floor and roofs can be told apart.
    span = np.linalg.norm(n, axis=1)
    wall = abs(n[:, 2]) < 1e-6 * np.maximum(span, 1e-12)
    floor_ids = np.unique(f[(n[:, 2] < 0) & ~wall])
    if np.min(np.delete(v[:, 2], floor_ids) - (np.c_[np.delete(v, floor_ids, 0)[:, :2] - o, np.ones(len(v) - len(floor_ids))] @ co)) < 0.25:
        raise ValueError("tiers_clearance")
    vol = validate(v, f)
    issue = topology(f, len(v))
    if issue:
        raise ValueError("tiers_" + issue)
    # The hybrid writer reads the footprint back from the floor faces.
    from roofer_hybrid import vertical_component
    fa, fb, fc = v[f].transpose(1, 0, 2)
    tri = sh.polygons(v[f[vertical_component(fa, fb, fc) < -1e-9], :2])
    try:
        foot = sh.coverage_union_all(tri)
    except sh.errors.GEOSException:
        foot = None
    if foot is None or foot.geom_type != "Polygon" or not foot.is_valid:
        foot = sh.union_all(tri, grid_size=1e-6)
    if foot.geom_type != "Polygon" or not foot.is_valid or foot.symmetric_difference(plan).area > 0.01 * plan.area:
        raise ValueError("tiers_floor")
    roof = f[(n[:, 2] > 0) & ~wall]
    h = surface(v, roof, pts)
    ok = np.isfinite(h)
    if ok.mean() < 0.98:
        raise ValueError("tiers_coverage")
    err = abs(h[ok] - pts[ok, 2])
    mae, p90 = float(err.mean()), float(np.quantile(err, 0.9))
    flat = float((err < 0.4).mean())
    stats = dict(
        tiers=len(t), tier_mae=mae, tier_p90=p90, tier_flat=flat, tier_m3=vol
    )
    if relaxed:
        if (
            mae > base_mae + RELAXED["mae_cost"]
            or mae > RELAXED["max_mae"]
            or target_m3 is None
            or abs(vol / target_m3 - 1) > RELAXED["volume"]
        ):
            raise ValueError("tiers_fit")
        return v, f, stats
    # Accept a modest loss for a level roof; pitched roofs fail the flat share.
    if flat < 0.6 or mae > base_mae + 0.20 or p90 > base_p90 + 0.60 or mae > 0.8:
        raise ValueError("tiers_fit")
    return v, f, stats


# Limits for the relaxed tiers of the --flat fallback (metres; volume is a share).
RELAXED = dict(max_tiers=3, mae_cost=0.50, max_mae=1.50, volume=0.05)


def prism(plan, co, o, target_m3):
    """One flat prism over the whole outline whose volume equals target_m3.

    The last resort of the --flat fallback: planar, simple, and it keeps the
    measured volume (so mean height) exactly; only roof shape detail is lost.
    """
    from partition import validate
    from verify import topology

    zref = float(np.r_[np.asarray(plan.centroid.coords[0]) - o, 1] @ co)
    h = max(target_m3 / plan.area, 2.0)
    for _ in range(3):
        v, f = solid(plan, [(h, plan)], co, o, zref)
        vol = validate(v, f)
        if abs(vol - target_m3) <= 1e-4 * target_m3:
            break
        h = max(h + (target_m3 - vol) / plan.area, 2.0)
    issue = topology(f, len(v))
    if issue:
        raise ValueError("prism_" + issue)
    return v, f, dict(tiers=1, tier_m3=vol, prism_h_m=h)
