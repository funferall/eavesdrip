"""Extend observed roof facets across interior gaps. Distances are in metres."""

import numpy as np
from scipy.spatial import cKDTree


def _anchors(points, tree, ids):
    """Fit a robust tangent at each distinct observed anchor, in local XYZ."""
    seed = points[ids]
    dist, near = tree.query(seed[:, :2], k=16)
    offsets = points[near] - seed[:, None]
    xy, z = offsets[:, :, :2], offsets[:, :, 2]
    A = np.concatenate((xy, np.ones_like(z[:, :, None])), axis=2)
    mask = dist <= 1.6
    for _ in range(3):
        At = (A * mask[:, :, None]).transpose(0, 2, 1)
        G = At @ A
        co = np.linalg.solve(G + 1e-8 * np.eye(3), At @ z[:, :, None])[:, :, 0]
        residual = abs(np.einsum("ijk,ik->ij", A, co) - z)
        mask = (dist <= 1.6) & (residual < 0.14)
    good = (
        (mask.sum(axis=1) >= 11)
        & (abs(co[:, 2]) < 0.15)
        & (np.linalg.norm(co[:, :2], axis=1) <= 1.6)
        & (np.median(residual, axis=1) < 0.065)
        & (np.linalg.eigvalsh(G)[:, 0] > 0.1)
    )
    return co, good


def predict(points, xy, baseline, vegetation, ground):
    """Return synthetic elevations and evidence flags. NaN means leave unfilled."""
    z = np.full(len(xy), np.nan)
    method = np.full(len(xy), "skip", dtype="U8")
    if len(points) < 16 or not len(xy):
        return z, method
    tree = cKDTree(points[:, :2])
    # Only real building-class observations may vote for a plane.
    theta = np.arange(16) * (2 * np.pi / 16)
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    ground_tree = cKDTree(ground[:, :2])
    canopy_tree = cKDTree(vegetation[:, :2])
    for start in range(0, len(xy), 2048):
        part = slice(start, start + 2048)
        q, base = xy[part], baseline[part]
        radius = tree.query(q)[0]
        probes = q[:, None] + (radius + 0.6)[:, None, None] * directions
        ids = tree.query(probes)[1]
        unique, inv = np.unique(ids, return_inverse=True)
        co, good = _anchors(points, tree, unique)
        anchor = points[ids]
        delta = q[:, None] - anchor[:, :, :2]
        distance = np.linalg.norm(delta, axis=2)
        inv = inv.reshape(ids.shape)
        fit = co[inv]
        height = anchor[:, :, 2] + fit[:, :, 2] + (delta * fit[:, :, :2]).sum(axis=2)
        # Repeated probes at an isolated return do not count as separate votes.
        distinct = ids[:, :, None] == ids[:, None, :]
        usable = good[inv] & ~np.tril(distinct, -1).any(axis=2)
        usable &= distance <= (radius + 1.75)[:, None]
        agrees = (abs(height[:, :, None] - height[:, None, :]) <= 0.18) & usable[
            :, None, :
        ]
        votes = agrees.sum(axis=2)
        best = (votes - distance * 0.4 - 100 * ~usable).argmax(axis=1)
        row = np.arange(len(q))
        consensus = agrees[row, best]
        estimate = np.ma.median(np.ma.array(height, mask=~consensus), axis=1).filled(
            np.nan
        )
        unit = delta / np.maximum(distance[:, :, None], 1e-6)
        balance = np.linalg.norm((unit * consensus[:, :, None]).sum(axis=1), axis=1)
        count = consensus.sum(axis=1)
        plane = (count >= 4) & (balance < 0.86 * count)
        # Guard a competing facet or dormer. Require much stronger evidence for
        # long spans and for extrapolations far from the independent V7 guess.
        strong = (count >= 7) & (balance < 0.60 * count)
        plane &= (abs(estimate - base) <= 0.45) | (
            strong & (abs(estimate - base) <= 1.2)
        )
        near_ground = ground_tree.query(q)[0] <= 0.65
        canopy = np.zeros(len(q), bool)
        if len(vegetation):
            d, j = canopy_tree.query(q, k=min(3, len(vegetation)))
            canopy = (
                (d.reshape(len(q), -1) < 1.25)
                & (vegetation[j, 2].reshape(len(q), -1) > estimate[:, None] + 0.25)
            ).any(1)
        ordinary = (radius < 3.25) & ~near_ground & np.isfinite(base)
        extended = (radius >= 3.25) & (radius < 5) & strong & canopy & ~near_ground
        use = plane & (ordinary | extended)
        z[part] = np.where(use, estimate, np.where(ordinary, base, np.nan))
        method[part] = np.where(
            use, np.where(canopy, "canopy", "plane"), np.where(ordinary, "v7", "skip")
        )
    return z, method
