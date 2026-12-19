"""Building lean (relief displacement) in a near-nadir ortho, per building, for one year's flight.

MassGIS orthos are not true orthos: a point (x, y, z) on a building appears in the photo at
    (x, y) + k * (z - z_base)        k = (kx, ky), metres of lean per metre of height.
k is searched per tall building (>= 8 m) by maximising ortho edge strength across the model's wall-top
outline. Low or poorly matched buildings borrow k from strong neighbours within 250 m (inverse distance),
since k changes smoothly inside one photo frame; with none nearby, k = 0.
"""

import numpy as np
from multiprocessing import get_context
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

KMAX = 0.22  # camera ~3 km up, building < ~700 m from the photo centre
MIN_H = 8.0
_G = {}


def wall_tops(tri, min_len=0.5):
    """Top edges of vertical wall triangles: the roof outline at eave height."""
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    zb = tri[:, :, 2].min()
    W = tri[np.abs(n[:, 2]) < 0.05]
    out = []
    for t in W:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            e = t[[a, b]]
            if abs(e[0, 2] - e[1, 2]) < 0.3 and e[:, 2].min() > zb + 2.0 and np.hypot(*(e[1, :2] - e[0, :2])) >= min_len:
                out.append(e)
    return np.array(out).reshape(-1, 2, 3)


def samples(E, step=0.3, cap=5000):
    P, N = [], []
    for e in E:
        d = e[1, :2] - e[0, :2]
        L = np.hypot(*d)
        if L < 0.5:
            continue
        n = max(int(L / step), 1)
        t = (np.arange(n) + 0.5) / n
        P.append(e[0] + t[:, None] * (e[1] - e[0]))
        N.append(np.repeat([[-d[1] / L, d[0] / L]], len(t), 0))
    if not P:
        return None, None
    P, N = np.concatenate(P), np.concatenate(N)
    if len(P) > cap:
        i = np.random.default_rng(0).choice(len(P), cap, replace=False)
        P, N = P[i], N[i]
    return P, N


def _search(job):
    pid, P, N, zr = job
    O, T = _G["O"], _G["T"]
    res = T.a
    pad = KMAX * zr.max() + 3.0
    x0, x1 = P[:, 0].min() - pad, P[:, 0].max() + pad
    y0, y1 = P[:, 1].min() - pad, P[:, 1].max() + pad
    c0, c1 = max(int((x0 - T.c) / res), 0), min(int((x1 - T.c) / res) + 1, O.shape[2])
    r0, r1 = max(int((T.f - y1) / res), 0), min(int((T.f - y0) / res) + 1, O.shape[1])
    if c1 - c0 < 8 or r1 - r0 < 8:
        return pid, None
    I = gaussian_filter(O[:, r0:r1, c0:c1].astype(np.float32).mean(0) / 255, 1.0)
    gy, gx = np.gradient(I)
    gy = -gy  # rows go south; make gy point north

    def score(k):
        x = P[:, 0] + k[0] * zr
        y = P[:, 1] + k[1] * zr
        c = (x - T.c) / res - 0.5 - c0
        r = (T.f - y) / res - 0.5 - r0
        g = map_coordinates(gx, [r, c], order=1) * N[:, 0] + map_coordinates(gy, [r, c], order=1) * N[:, 1]
        return np.abs(g).mean()

    s0 = score((0, 0))
    best = (s0, 0.0, 0.0)
    for kx in np.arange(-KMAX, KMAX + 1e-6, 0.02):
        for ky in np.arange(-KMAX, KMAX + 1e-6, 0.02):
            if kx * kx + ky * ky <= KMAX * KMAX:
                best = max(best, (score((kx, ky)), kx, ky))
    _, bx, by = best
    for kx in np.arange(bx - 0.024, bx + 0.0241, 0.004):
        for ky in np.arange(by - 0.024, by + 0.0241, 0.004):
            best = max(best, (score((kx, ky)), kx, ky))
    s, kx, ky = best
    return pid, dict(kx=float(kx), ky=float(ky), score=float(s), score0=float(s0), gain=float(s / max(s0, 1e-6)))


def estimate(buildings, O, T, workers=1):
    """buildings: list of dict(pid, tri). O: uint8 (3, H, W) ortho; T: its affine transform.
    Returns {pid: dict(k_used=[kx, ky], choice=own|neighbours|zero, ...)}."""
    out, jobs = {}, []
    for b in buildings:
        tri = b["tri"]
        zb = tri[:, :, 2].min()
        h = float(tri[:, :, 2].max() - zb)
        c = tri[:, :, :2].reshape(-1, 2).mean(0)
        out[b["pid"]] = dict(cx=float(c[0]), cy=float(c[1]), height=round(h, 2))
        if h < MIN_H:
            continue
        P, N = samples(wall_tops(tri))
        if P is None or len(P) <= 100:
            continue
        jobs.append((b["pid"], P[:, :2], N, P[:, 2] - zb))
    _G.update(O=O, T=T)
    if workers > 1 and len(jobs) > 8:
        with get_context("fork").Pool(workers) as pool:
            found = pool.map(_search, jobs, chunksize=4)
    else:
        found = list(map(_search, jobs))
    _G.clear()
    for pid, r in found:
        if r:
            out[pid].update(r)
    strong = [p for p, v in out.items() if v.get("gain", 0) >= 1.5 and v["height"] >= MIN_H]
    if strong:
        tree = cKDTree([[out[p]["cx"], out[p]["cy"]] for p in strong])
        K = np.array([[out[p]["kx"], out[p]["ky"]] for p in strong])
    for pid, v in out.items():
        if pid in strong:
            v["k_used"], v["choice"] = [v["kx"], v["ky"]], "own"
            continue
        idx = tree.query_ball_point([v["cx"], v["cy"]], 250.0) if strong else []
        if idx:
            d = np.hypot(*(tree.data[idx] - [v["cx"], v["cy"]]).T)
            w = 1 / (d + 20) ** 2
            v["k_used"], v["choice"] = ((w[:, None] * K[idx]).sum(0) / w.sum()).tolist(), "neighbours"
        else:
            v["k_used"], v["choice"] = [0.0, 0.0], "zero"
    return out
