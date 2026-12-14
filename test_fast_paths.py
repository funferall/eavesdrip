"""Bitwise equivalence of the faster code paths with the implementations they replace."""

import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

from fast import median
from verify import topology


def reference_topology(f, n):
    # The earlier pure-Python checks in verify.audit.
    links = defaultdict(dict)
    for i, j, k in f.tolist():
        for u, v, w in ((i, j, k), (j, k, i), (k, i, j)):
            if v in links[u]:
                return "repeated directed edge"
            links[u][v] = w
    for ring in links.values():
        start = next(iter(ring))
        v = start
        while v in ring:
            v = ring.pop(v)
        if ring or v != start:
            return "invalid vertex link"
    parent = list(range(n))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j, k in f.tolist():
        parent[root(i)] = parent[root(j)] = root(k)
    if len({root(i) for i in range(n)}) != 1:
        return "disconnected"
    return None


def sphere(rng, n=40):
    from scipy.spatial import ConvexHull

    p = rng.normal(size=(n, 3))
    hull = ConvexHull(p / np.linalg.norm(p, axis=1)[:, None])
    f = hull.simplices.copy()
    # Orient outward.
    c = p[f].mean(1)
    a, b, d = p[f].transpose(1, 0, 2)
    flip = np.einsum("ij,ij->i", np.cross(b - a, d - a), c) < 0
    f[flip] = f[flip][:, ::-1]
    return f, n


def relabel(f, n, rng):
    perm = rng.permutation(n)
    g = perm[f]
    g = g[rng.permutation(len(g))]
    return np.roll(g, rng.integers(3), axis=1), n


class Median(unittest.TestCase):
    def test_bitwise(self):
        rng = np.random.default_rng(5)
        for n in list(range(1, 60)) + [101, 400, 1001]:
            for scale in (1e-3, 1.0, 250.0):
                a = np.round(rng.normal(size=n) * scale, rng.integers(0, 4))
                ref, new = np.median(a), median(a)
                self.assertEqual(np.float64(ref).tobytes(), np.float64(new).tobytes())


class Topology(unittest.TestCase):
    def cases(self):
        rng = np.random.default_rng(11)
        for trial in range(60):
            f, n = sphere(rng, int(rng.integers(8, 90)))
            f, n = relabel(f, n, rng)
            yield f, n
            yield f[1:], n  # open surface
            yield np.vstack([f, f[:1]]), n  # repeated face
            g = f.copy()
            g[0] = g[0, ::-1]  # one flipped triangle
            yield g, n
            # Two closed shells, disjoint or pinched at one vertex.
            yield np.vstack([f, f + n]), 2 * n
            pinch = f + n - 1
            yield np.vstack([f, pinch]), 2 * n - 1
            # Two shells sharing one edge, so four triangles meet at it.
            h = f + n
            a, b = f[0, 0], f[0, 1]
            h[h == h[0, 0]] = -1
            h[h == h[0, 1]] = -2
            h[h == -1], h[h == -2] = b, a
            used, inv = np.unique(np.vstack([f, h]), return_inverse=True)
            yield inv.reshape(-1, 3), len(used)

    def test_matches_reference(self):
        seen = set()
        for f, n in self.cases():
            ref = reference_topology(f, n)
            self.assertEqual(topology(f, n), ref)
            seen.add(ref)
        self.assertEqual(
            seen,
            {None, "repeated directed edge", "invalid vertex link", "disconnected"},
        )


class Chords(unittest.TestCase):
    def test_tested_chords(self):
        rng = np.random.default_rng(3)
        for _ in range(300):
            tested = list(rng.normal(size=(int(rng.integers(1, 30)), 2, 2)) * 3)
            start, end = rng.normal(size=(2, 2)) * 3
            if rng.random() < 0.3:
                k = rng.integers(len(tested))
                start, end = tested[k][:: rng.choice([1, -1])] + rng.normal(
                    size=(2, 2)
                ) * 0.1
            ref = any(
                min(
                    np.linalg.norm(pair - [start, end], axis=1).max(),
                    np.linalg.norm(pair - [end, start], axis=1).max(),
                )
                < 0.23
                for pair in tested
            )
            pairs = np.array(tested)
            fwd = np.linalg.norm(pairs - np.array([start, end]), axis=2).max(1)
            rev = np.linalg.norm(pairs - np.array([end, start]), axis=2).max(1)
            self.assertEqual(bool((np.minimum(fwd, rev) < 0.23).any()), ref)


class Query(unittest.TestCase):
    def test_store_query(self):
        from test_pipeline import scene, write
        from tiles import stage_one, Store, BLOCK

        rng = np.random.default_rng(8)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            q = np.vstack([scene("gable"), scene("hip", rotate=1.1)])
            q[:, 3] = rng.choice([1, 2, 3, 4, 5, 6], len(q))
            write(tmp / "t.las", q)
            stage_one((tmp / "t.las", tmp / "cache", 6347, None))
            meta = json.loads((tmp / "cache" / "t" / "info.json").read_text())
            s = Store(tmp / "cache", meta)

            def reference(extent, roof=False, facade=False):
                x, y, X, Y = extent
                ij = np.floor((np.reshape(extent, (2, 2)) - s.lo) / BLOCK).astype(int)
                i, j = ij[0].clip(0, [s.nx, s.ny])
                I, J = (ij[1] + 1).clip(0, [s.nx, s.ny])
                if i >= I or j >= J:
                    return []
                rows = []
                for r in range(j, J):
                    a = s.P[s.index[r * s.nx + i] : s.index[r * s.nx + I]]
                    if roof:
                        a = a[a[:, 3] == 6, :2]
                    elif not facade:
                        a = a[(a[:, 3] == 2) | (a[:, 3] == 5) | (a[:, 3] == 6), :4]
                    if not len(a):
                        continue
                    t = a.astype(float)
                    t[:, :2] = t[:, :2] * 0.001 + s.lo
                    if not roof:
                        t[:, 2] *= 0.001
                    good = (
                        (t[:, 0] >= x) & (t[:, 1] >= y) & (t[:, 0] <= X) & (t[:, 1] <= Y)
                    )
                    if good.any():
                        rows.append(t[good])
                return rows

            lo = np.array(meta["bounds"][:2])
            for _ in range(40):
                a = lo + rng.uniform(-5, 50, 2)
                extent = np.r_[a, a + rng.uniform(0.5, 40, 2)]
                for kw in ({}, {"roof": True}, {"facade": True}):
                    ref = reference(extent, **kw)
                    new = s.query(extent, **kw)
                    self.assertEqual(len(ref), len(new))
                    for u, v in zip(ref, new):
                        self.assertEqual(u.dtype, v.dtype)
                        self.assertEqual(u.shape, v.shape)
                        self.assertEqual(u.tobytes(), v.tobytes())


if __name__ == "__main__":
    unittest.main()
