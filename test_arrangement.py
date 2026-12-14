"""Continuous ridges, valleys, cap joins and conservative fallback."""

import unittest
import numpy as np
import shapely as sh
from arrangement import solve, evaluate, regions, build_host, arrange
from partition import validate, walls
from reassemble import join
from roofs import solid


def original():
    xy = np.array([[0.0, 0.0], [14.0, 0.0], [14.0, 12.0], [0.0, 12.0]])
    t = np.array([[0, 1, 2], [0, 2, 3]])
    p = sh.Polygon(xy)
    v, f, vol = solid(p, xy, t, np.full(4, 8.0), np.array([0.0, 0.0, 1.0]))
    return dict(v=v, f=f, nt=2, kind="CORE", plan=p, vol=vol)


class Arrangement(unittest.TestCase):
    def test_crossed_gables(self):
        seed = np.array([[0.5, 0, 6], [-0.5, 0, 13], [0, 0.5, 6], [0, -0.5, 12.0]])
        rng = np.random.default_rng(90)
        xy = rng.uniform([0, 0], [14, 12], (4200, 2))
        z = np.maximum(9.5 - 0.5 * abs(xy[:, 0] - 7), 9 - 0.5 * abs(xy[:, 1] - 6))
        use = np.linalg.norm(xy - [5, 7], axis=1) > 1.6
        q = np.c_[xy, z + rng.normal(0, 0.015, len(z))][use]
        C, g, s, n = solve(q, seed)
        self.assertEqual(n, 4)
        pred, _ = evaluate(C, g, s, xy)
        self.assertLess(abs(pred - z).max(), 0.02)
        item = original()
        p = item["plan"]
        poly = regions(p, C, g, s)
        self.assertEqual(len(poly), 4)
        host = build_host(item, [], p, np.zeros(2), C, g, s, poly)[0]
        self.assertGreater(validate(host["v"], host["f"]), 0)
        self.assertLess(host["nt"], 45)

    def test_nested_projection(self):
        host = original()
        xy = np.array([[1.0, 2.0], [4.0, 2.0], [4.0, 6.0], [1.0, 6.0]])
        t = np.array([[0, 1, 2], [0, 2, 3]])
        v, f, vol = solid(
            sh.Polygon(xy), xy, t, np.full(4, 9.0), np.array([0.5, 0.0, 6.05])
        )
        cap = dict(v=v, f=f, nt=2, kind="RAISED", plan=sh.Polygon(xy), vol=vol)
        C = np.array([[0.5, 0.0, 6.0], [-0.5, 0.0, 13.0]])
        g = [(0, 1)]
        p = host["plan"]
        out = build_host(host, [cap], p, np.zeros(2), C, g, 1, regions(p, C, g, 1))
        v, f, _, pairs = join([(it["v"], it["f"]) for it in out])
        self.assertEqual(pairs, 2)
        self.assertAlmostEqual(validate(v, f), sum(it["vol"] for it in out))
        self.assertAlmostEqual(validate(v, f), 14 * 12 * 6.75 + 12 * 1.75)

    def test_preserve_sections(self):
        h = original()
        v, f, row = arrange(
            [h, h], None, dict(PARENT_ID="test"), h["v"], h["f"], h["vol"]
        )
        self.assertEqual(row["decision"], "multiple_sections")
        self.assertIs(v, h["v"])
        self.assertIs(f, h["f"])

    def test_noisy_ridge_selective(self):
        from arrangement import selective
        from scipy.spatial import Delaunay

        rng = np.random.default_rng(13)
        x, y = np.meshgrid(np.linspace(0, 14, 29), np.linspace(0, 12, 25))
        xy = np.c_[x.ravel(), y.ravel()]
        t = Delaunay(xy).simplices
        p = sh.box(0, 0, 14, 12)
        C = np.array([[0.5, 0, 6], [-0.5, 0, 13]])
        z = 9.5 - 0.5 * abs(xy[:, 0] - 7) + rng.normal(0, 0.024, len(xy))
        v, f, vol = solid(p, xy, t, z, np.array([0.0, 0.0, 1.0]))
        host = dict(v=v, f=f, nt=len(t), kind="CORE", plan=p, vol=vol)
        pts = rng.uniform([0.2, 0.2], [13.8, 11.8], (7000, 2))
        q = np.c_[pts, 9.5 - 0.5 * abs(pts[:, 0] - 7)]
        block = np.arange(len(q)) % 6
        row = {}
        out = selective(
            [host], q, block >= 2, block == 1, block == 0, C, np.zeros(2), row
        )[0]
        self.assertGreater(row["crease_after"], 10.0)
        self.assertLess(row["audit_new"], row["audit_old"])
        self.assertLess(out["nt"], 0.25 * host["nt"])
        self.assertAlmostEqual(validate(out["v"], out["f"]), 14 * 12 * 6.75)
