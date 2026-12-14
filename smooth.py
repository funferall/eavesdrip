"""Piecewise-planar roof denoising with fixed XY, interfaces and volume."""

import warnings
import numpy as np
import shapely as sh
from scipy import sparse
from scipy.sparse.linalg import spsolve, MatrixRankWarning
from matplotlib.tri import Triangulation
from fast import unique_rows
from partition import validate
from reassemble import join


def operators(xy, t):
    """P1 basis gradients, signed normal jump at each interior edge, area weights."""
    a, b, c = xy[t].transpose(1, 0, 2)
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
        c[:, 0] - a[:, 0]
    )
    if np.min(det) < 1e-10:
        raise ValueError("degenerate_plan")
    gx = (
        np.column_stack((b[:, 1] - c[:, 1], c[:, 1] - a[:, 1], a[:, 1] - b[:, 1]))
        / det[:, None]
    )
    gy = (
        np.column_stack((c[:, 0] - b[:, 0], a[:, 0] - c[:, 0], b[:, 0] - a[:, 0]))
        / det[:, None]
    )
    mass = np.bincount(t.ravel(), weights=np.repeat(det / 6, 3))
    edges = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    keys = edges[:, 0] * len(xy) + edges[:, 1]
    order = keys.argsort()
    j = np.flatnonzero(np.diff(keys[order]) == 0)
    l, r = order[j] % len(t), order[j + 1] % len(t)
    e = edges[order[j]]
    d = xy[e[:, 1]] - xy[e[:, 0]]
    length = np.linalg.norm(d, axis=1)
    nx, ny = np.c_[-d[:, 1], d[:, 0]].T / length

    def normal(i):
        return gx[i] * nx[:, None] + gy[i] * ny[:, None]

    cols = np.c_[t[l], t[r]].ravel()
    vals = np.c_[normal(l), -normal(r)].ravel()
    D = sparse.csr_matrix(
        (vals, (np.repeat(np.arange(len(j)), 6), cols)), shape=(len(j), len(xy))
    )
    return mass, D, length, (gx, gy, l, r)


def samples(xy, t, grad, q):
    gx, gy = grad[:2]
    k = Triangulation(*xy.T, triangles=t).get_trifinder()(*q[:, :2].T)
    if np.any(k < 0):
        raise ValueError("outside_mesh")
    dx, dy = (q[:, :2] - xy[t[k, 0]]).T
    bary = gx[k] * dx[:, None] + gy[k] * dy[:, None]
    bary[:, 0] += 1
    return sparse.csr_matrix(
        (bary.ravel(), (np.repeat(np.arange(len(q)), 3), t[k].ravel())),
        shape=(len(q), len(xy)),
    )


def folds(grad, t, z):
    gx, gy, l, r = grad
    n = np.column_stack(((gx * z[t]).sum(1), (gy * z[t]).sum(1), -np.ones(len(t))))
    n /= np.linalg.norm(n, axis=1)[:, None]
    return np.degrees(np.arccos(np.clip(np.sum(n[l] * n[r], axis=1), -1, 1)))


def solve(z, mass, D, length, B, h, free, limit):
    """Robust data term and sparse slope jumps. Constrain integrated displacement to zero."""
    jump = D @ z
    err = h - B @ z
    m = mass[free]
    df, bf = D[:, free], B[:, free]
    # Avoid ill-conditioned weights at slivers created by footprint cuts.
    scale = np.maximum(1, np.sqrt(D.multiply(D).sum(axis=1).A1) / 18)
    x = np.zeros_like(m)
    counts = B.T @ np.ones(len(h))
    # Downweight dense overlap strips.
    obs = 1.7 * np.minimum(0.20, B @ (mass / np.maximum(counts, 0.1)))
    for eps in (
        0.20,
        0.09,
        0.04,
        0.017,
        0.007,
        0.003,
        0.001,
        0.0003,
        0.0001,
        0.00004,
        0.00001,
    ):
        slope = (jump + df @ x) / scale
        w = 0.095 * length / (scale**2 * (slope * slope + eps * eps) ** 0.5)
        w *= 1 / (1 + (slope / 0.52) ** 2)
        if eps < 0.01:
            w *= np.clip((0.08 / np.hypot(slope, eps)) ** 0.35, 0.35, 8)
        w = np.where(abs(jump) < 0.008, np.maximum(w, 3.0e3 * length / scale**2), w)
        data = obs / np.hypot(1, (bf @ x - err) / 0.14)
        wd = df.T.multiply(w).tocsr()
        wb = bf.T.multiply(data).tocsr()
        stiff = np.maximum(0, abs(x) / limit - 0.80)
        a = (
            wd @ df
            + wb @ bf
            + sparse.diags((0.4 * m + 0.012) * (1 + np.minimum(12, 10 * stiff**2)))
        )
        rhs = wb @ err - wd @ jump
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            u, v = spsolve(a.tocsc(), np.c_[rhs, m]).T
        x = u - v * ((m @ u) / (m @ v))
    if not np.isfinite(x).all():
        raise ValueError("unstable")
    # Project the update onto the volume-preserving box if necessary.
    if np.any(abs(x) > limit):
        lo, hi = -abs(x).max(), abs(x).max()
        for _ in range(40):
            mid = (lo + hi) * 0.5
            if m @ np.clip(x - mid, -limit, limit) > 0:
                lo = mid
            else:
                hi = mid
        x = np.clip(x - mid, -limit, limit)
    dz = np.zeros_like(z)
    dz[free] = x
    return dz


def fit(it, locked, q, caps, row):
    if (
        it["evidence"] in ("ARRANGEMENT", "GABLE", "LEVEL", "MONOPITCH")
        or it["nt"] < 10
    ):
        raise ValueError("simple")
    if it["nt"] > 18000:
        raise ValueError("size_limit")
    ids, rev = np.unique(it["f"][: it["nt"]].ravel(), return_inverse=True)
    t = rev.reshape(-1, 3)
    top = it["v"][ids]
    origin = np.floor(top[:, :2].min(0))
    xy = top[:, :2] - origin
    z = top[:, 2]
    mass, D, length, grad = operators(xy, t)
    before = folds(grad, t, z)
    if length[before > 0.5].sum() < 0.03 * length.sum() or not np.any(
        (before > 0.5) & (before < 25)
    ):
        raise ValueError("already_planar")
    # Match the lower surface by XY, including the common rim of a raised piece.
    if it["kind"] == "RAISED":
        bottom = it["v"][np.unique(it["f"][it["nt"] : 2 * it["nt"]])]
    else:
        # Earlier plane fits can retriangulate just the roof. Match each
        # surviving top vertex to its grade vertex regardless of bottom order.
        allv = it["v"]
        keys, _, mapping, _ = unique_rows(allv[:, :2])
        low = np.full(len(keys), np.inf)
        np.minimum.at(low, mapping, allv[:, 2])
        bottom = np.c_[top[:, :2], low[mapping[ids]]]
    if len(bottom) != len(ids):
        raise ValueError("unsupported_base")
    order = np.lexsort(top[:, :2].T)
    floor = np.empty_like(z)
    b = bottom[np.lexsort(bottom[:, :2].T)]
    if not np.array_equal(top[order, :2], b[:, :2]):
        raise ValueError("unmatched_base")
    floor[order] = b[:, 2]
    free = ~locked[ids] & (z - floor > 0.045)
    if free.sum() < 3:
        raise ValueError("locked")
    raised = it["kind"] == "RAISED"
    limit = np.minimum(0.20 if raised else 0.40, 0.60 * (z - floor)[free])
    keep = sh.contains_xy(it["plan"].buffer(-(0.04 if raised else 0.12)), *q[:, :2].T)
    for cap in caps:
        keep &= ~sh.contains_xy(cap["plan"].buffer(0.06), *q[:, :2].T)
    q = q[keep]
    ij = np.floor(q[:, :2] * 2).astype(np.int64)
    block = (ij[:, 0] + 3 * ij[:, 1]) % 6
    train, gate, audit = block >= 2, block == 1, block == 0
    if train.sum() < 20 or gate.sum() < 6:
        raise ValueError("sparse")
    q[:, :2] -= origin
    B = samples(xy, t, grad, q)
    dz = solve(z, mass, D, length, B[train], q[train, 2], free, limit)
    old = B @ z - q[:, 2]
    change = B @ dz

    def bends(a):
        return float(length[(a > 2) & (a < 25)].sum())

    row.update(
        edges_m=float(length.sum()),
        bends_old=bends(before),
        flat_old=float(length[before <= 0.5].sum()),
    )
    for fraction in (1, 0.75, 0.5, 0.25):
        new = old + fraction * change
        if any(
            np.mean(abs(new[k])) > np.mean(abs(old[k])) + 0.015
            or np.quantile(abs(new[k]), 0.9) > np.quantile(abs(old[k]), 0.9) + 0.035
            for k in (train, gate)
        ):
            continue
        height = np.round(z + fraction * dz, 7)
        after = folds(grad, t, height)
        # Do not trade moderate ripples for an increase in steep folds.
        if (
            length[after >= 25].sum()
            > length[before >= 25].sum() + 0.025 * length.sum()
        ):
            continue
        if length[after <= 0.5].sum() < row["flat_old"] - 0.01 * length.sum() or bends(
            after
        ) >= 0.98 * bends(before):
            continue
        v = it["v"].copy()
        v[ids, 2] = height
        vol = validate(v, it["f"])
        if abs(vol - it["vol"]) > max(0.00001, mass.sum() * 1e-7):
            raise ValueError("volume")
        row.update(
            fraction=fraction,
            bends_new=bends(after),
            flat_new=float(length[after <= 0.5].sum()),
            max_dz=float(abs(height - z).max()),
            delta_m3=vol - it["vol"],
        )
        for name, k in [("train", train), ("gate", gate), ("audit", audit)]:
            row[name] = int(k.sum())
            if k.any():
                row[name + "_old"] = float(np.mean(abs(old[k])))
                row[name + "_new"] = float(np.mean(abs(new[k])))
        result = dict(it, v=v, vol=vol)
        if raised:
            result["height"] = float(np.max(height - floor))
        return result
    raise ValueError("quality_gate")


def refine(parts, cloud, meta, v, f):
    q = cloud[cloud[:, 3] == 6, :3]
    q = q[np.lexsort((q[:, 2], q[:, 1], q[:, 0]))]
    vertices = np.vstack([it["v"] for it in parts])
    _, _, inv, n = unique_rows(np.rint(vertices * 1e7).astype(np.int64))
    locks = np.split(
        n[inv] > 1, np.cumsum([len(it["v"]) for it in parts[:-1]], dtype=int)
    )
    rows = []
    trial = []
    for it, lock in zip(parts, locks):
        row = dict(PARENT_ID=meta["PARENT_ID"], PIECE_ID=it["id"], kind=it["kind"])
        caps = [p for p in parts if p["host"] == it["id"]]
        try:
            if (
                meta.get("METHOD")
                in ("gable", "plane", "cross_gable", "valley", "hip3", "hip4")
                and it["evidence"] == "BASE"
            ):
                raise ValueError("analytic")
            trial.append(fit(it, lock, q, caps, row))
            row["decision"] = "accepted"
        except (
            ValueError,
            RuntimeError,
            np.linalg.LinAlgError,
            sh.errors.GEOSException,
            MatrixRankWarning,
        ) as exc:
            row["decision"] = str(exc)[:100]
            trial.append(it)
        rows.append(row)
    if any(a is not b for a, b in zip(parts, trial)):
        try:
            whole, F, digest, pairs = join([(it["v"], it["f"]) for it in trial])
            vol = validate(whole, F)
            if len(F) != len(f) or abs(vol - sum(it["vol"] for it in trial)) > max(
                1e-6, vol * 1e-10
            ):
                raise ValueError("join")
        except (ValueError, RuntimeError):
            for row in rows:
                if row["decision"] == "accepted":
                    row["decision"] = "rollback"
        else:
            parts[:] = trial
            meta.update(SHELL_HASH=digest, TOTAL_M3=vol)
            return whole, F, rows
    return v, f, rows
