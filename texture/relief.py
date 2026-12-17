"""Estimate per-building relief displacement in an ortho (roofs lean away from the photo nadir).

Model (parallel projection, good locally): a point (x, y, z) on a building appears in the ortho at
    (x, y) + k * (z - z_base)                  k = (kx, ky), metres of lean per metre of height
k is searched per building by maximising ortho edge strength along the LiDAR roof outline.
Weak buildings (low or poor fit) borrow k from reliable neighbours (inverse-distance), since k
changes smoothly inside one photo frame.

"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

KMAX = 0.22  # max lean per metre of height (camera ~3 km up, <~700 m from the photo centre)


def wall_tops(tri, min_len=0.5):
    """Top edges of vertical wall triangles = the roof outline at eave height (clean, straight)."""
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    zb = tri[:, :, 2].min()
    W = tri[np.abs(n[:, 2]) < 0.05]
    out = []
    for t in W:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            e = t[[a, b]]
            if (
                abs(e[0, 2] - e[1, 2]) < 0.3
                and e[:, 2].min() > zb + 2.0
                and np.hypot(*(e[1, :2] - e[0, :2])) >= min_len
            ):
                out.append(e)
    return np.array(out).reshape(-1, 2, 3)


def samples(E, step=0.3, cap=5000):
    P, N = [], []
    for e in E:
        d = e[1, :2] - e[0, :2]
        L = np.hypot(*d)
        if L < 0.5:
            continue
        t = (np.arange(int(L / step)) + 0.5) / max(int(L / step), 1)
        P.append(e[0] + t[:, None] * (e[1] - e[0]))
        N.append(np.repeat([[-d[1] / L, d[0] / L]], len(t), 0))
    if not P:
        return None, None
    P, N = np.concatenate(P), np.concatenate(N)
    if len(P) > cap:
        i = np.random.default_rng(0).choice(len(P), cap, replace=False)
        P, N = P[i], N[i]
    return P, N


def estimate(features, rgb, T, workers=1):
    res = T.a
    I = rgb.mean(0, dtype=np.float32)
    gy, gx = np.gradient(gaussian_filter(I, 1.0))  # rows go south
    gy = -gy  # make gy point north

    # Evaluate candidate tilts in chunks, keeping large tower fits bounded.
    coarse = np.arange(-KMAX, KMAX + 1e-6, 0.02)
    pairs = np.array(
        [(x, y) for x in coarse for y in coarse if x * x + y * y <= KMAX * KMAX]
    )
    fine = np.arange(-6, 7) * 0.004
    delta = np.array([(x, y) for x in fine for y in fine])

    def fit(feature):
        at, tri = feature
        pid = at["PARENT_ID"]
        zb = tri[:, :, 2].min()
        E = wall_tops(tri)
        P, N = samples(E)
        cxy = tri[:, :, :2].reshape(-1, 2).mean(0)
        h = float(tri[:, :, 2].max() - zb)
        if P is None:
            return pid, dict(
                cx=float(cxy[0]), cy=float(cxy[1]), height=h, reliable=False
            )
        c = (P[:, 0] - T.c) / res - 0.5
        r = (T.f - P[:, 1]) / res - 0.5
        dz = (P[:, 2] - zb) / res

        def scores(tilts):
            chunk = max(1, 65536 // len(P))
            values = []
            for start in range(0, len(tilts), chunk):
                dx, dy = tilts[start : start + chunk].T
                rc = np.stack((r - dy[:, None] * dz, c + dx[:, None] * dz))
                g = (
                    map_coordinates(gx, rc, order=1) * N[:, 0]
                    + map_coordinates(gy, rc, order=1) * N[:, 1]
                )
                values.extend(np.abs(g).mean(1))
            return values

        def best_of(tilts):
            return max((s, x, y) for s, (x, y) in zip(scores(tilts), tilts))

        s0 = scores(np.zeros((1, 2)))[0]
        best = max((s0, 0.0, 0.0), best_of(pairs))
        best = max(best, best_of(delta + best[1:]))
        s, kx, ky = best
        return pid, dict(
            cx=float(cxy[0]),
            cy=float(cxy[1]),
            height=h,
            kx=float(kx),
            ky=float(ky),
            score=float(s),
            score0=float(s0),
            gain=float(s / max(s0, 1e-6)),
            reliable=bool(h >= 10 and s / max(s0, 1e-6) > 1.15 and len(P) > 100),
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        res_ = dict(pool.map(fit, features))
    # Strong own estimates are kept; weaker buildings borrow k from strong neighbours (inverse distance),
    # since k varies smoothly inside one photo frame; with no strong neighbour within 250 m, k = 0.
    strong = [v for v in res_.values() if v.get("gain", 0) >= 1.5 and v["height"] >= 8]
    for pid, v in res_.items():
        if v.get("gain", 0) >= 1.5 and v["height"] >= 8:
            v["k_used"] = [v["kx"], v["ky"]]
            v["choice"] = "own"
            continue
        d = np.array([np.hypot(v["cx"] - q["cx"], v["cy"] - q["cy"]) for q in strong])
        m = d < 250
        if m.any():
            w = 1 / (d[m] + 20) ** 2
            kk = np.array([[q["kx"], q["ky"]] for q, mm in zip(strong, m) if mm])
            v["k_used"] = ((w[:, None] * kk).sum(0) / w.sum()).tolist()
            v["choice"] = "neighbours"
        else:
            v["k_used"] = [0.0, 0.0]
            v["choice"] = "zero"
    return res_
