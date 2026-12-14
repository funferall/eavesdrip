"""Known roofs with noisy elevations and an occluded patch."""

import unittest
import numpy as np
import shapely as sh
from roofs import solid
from smooth import operators, refine
from partition import validate


def fixture(shape):
    rng = np.random.default_rng(11)
    nx = 25
    x, y = np.meshgrid(np.linspace(0, 12, nx), np.linspace(0, 9, 19))
    xy = np.c_[x.ravel(), y.ravel()]
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    t = np.vstack((np.c_[i, i + 1, i + nx], np.c_[i + 1, i + nx + 1, i + nx]))

    def model(a):
        return 9 + shape * 0.5 * abs(a[:, 0] - 6) + 0.04 * a[:, 1]

    true = model(xy)
    z = true + rng.normal(0, 0.058, len(xy))
    p = sh.box(0, 0, 12, 9)
    v, f, vol = solid(p, xy, t, z, np.array([0.0, 0.0, 1.0]))
    it = dict(
        id="core",
        host="",
        v=v,
        f=f,
        kind="CORE",
        nt=len(t),
        plan=p,
        evidence="BASE",
        vol=vol,
    )
    q = rng.uniform([0, 0], [12, 9], (2500, 2))
    q = q[np.linalg.norm(q - [3, 4], axis=1) > 1.6]
    cloud = np.c_[q, model(q) + rng.normal(0, 0.035, len(q)), np.full(len(q), 6)]
    return (
        [it],
        cloud,
        dict(PARENT_ID="test", TOTAL_M3=vol, METHOD="patches"),
        v,
        f,
        true,
    )


class Denoise(unittest.TestCase):
    def test_recover_planes(self):
        for shape in (-1, 1, 0):
            with self.subTest(shape=shape):
                parts, q, meta, v, f, true = fixture(shape)
                v2, f2, rows = refine(parts, q, meta, v, f)
                self.assertEqual(rows[0]["decision"], "accepted")
                n = len(true)
                top = parts[0]["v"][:n]
                np.testing.assert_array_equal(top[:, :2], v[:n, :2])
                np.testing.assert_array_equal(parts[0]["v"][n:], v[n:])
                self.assertAlmostEqual(validate(v2, f2), validate(v, f), places=5)
                err = abs(top[:, 2] - true)
                self.assertLess(err.mean(), 0.015)
                self.assertLess(err[top[:, 0] == 6].max(), 0.045)
                self.assertLess(rows[0]["bends_new"], 0.20 * rows[0]["bends_old"])
                self.assertLess(rows[0]["audit_new"], rows[0]["audit_old"])

    def test_invariance(self):
        a, b = fixture(-1), fixture(-1)
        hashes = []
        for sample, step in [(a, 1), (b, -1)]:
            parts, q, meta, v, f, _ = sample
            refine(parts, q[::step], meta, v, f)
            hashes.append(meta["SHELL_HASH"])
        self.assertEqual(*hashes)

    def test_sparse(self):
        parts, q, meta, v, f, _ = fixture(1)
        v2, f2, rows = refine(parts, q[:4], meta, v, f)
        self.assertEqual(rows[0]["decision"], "sparse")
        np.testing.assert_array_equal(v2, v)
        np.testing.assert_array_equal(f2, f)

    def test_affine_nullspace(self):
        parts, _, _, v, f, _ = fixture(0)
        xy = v[: len(v) // 2, :2]
        m, D, _, _ = operators(xy, f[: parts[0]["nt"]])
        self.assertAlmostEqual(m.sum(), 108)
        np.testing.assert_allclose(D @ (xy @ [0.4, -0.7] + 3), 0, atol=1e-12)
