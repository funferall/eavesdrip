"""Guards for the regular policy: straight outlines, flat tiers and the Roofer gate."""

import unittest

import numpy as np
import shapely as sh

from roofer_hybrid import regular_rule
from straighten import straighten
from tiers import build


def score(**kw):
    s = dict(area_m2=200.0, loss_cells=0, r_mae=0.5)
    s.update(kw)
    return s


class RegularRule(unittest.TestCase):
    def test_strict_and_regular(self):
        self.assertEqual(regular_rule(score(), -0.1, 0.0), "strict")
        self.assertEqual(regular_rule(score(), 0.2, 0.8), "regular")

    def test_vetoes(self):
        with self.assertRaisesRegex(ValueError, "fit"):
            regular_rule(score(), 0.4, 0.0)
        with self.assertRaisesRegex(ValueError, "fit"):
            regular_rule(score(r_mae=2.5), 0.1, 0.1)
        # A misfit patch must be large to veto Roofer.
        self.assertEqual(regular_rule(score(loss_cells=20), 0.0, 0.0), "strict")
        with self.assertRaisesRegex(ValueError, "local_loss"):
            regular_rule(score(loss_cells=60), 0.0, 0.0)


class Straighten(unittest.TestCase):
    def test_jagged_rectangle(self):
        ring = [(0, 0), (10, 0.15), (10.1, 3), (9.95, 6), (0.1, 6.1), (0, 3)]
        p, changed = straighten(sh.Polygon(ring))
        self.assertTrue(changed)
        self.assertTrue(p.is_valid)
        self.assertEqual(len(p.exterior.coords), 5)
        self.assertLess(abs(p.area - sh.Polygon(ring).area), 0.03 * p.area)

    def test_keeps_real_corners(self):
        ell = sh.Polygon([(0, 0), (12, 0), (12, 5), (6, 5), (6, 10), (0, 10)])
        p, _ = straighten(ell)
        self.assertAlmostEqual(p.symmetric_difference(ell).area, 0.0, places=6)


class Tiers(unittest.TestCase):
    def test_two_levels(self):
        plan = sh.box(0, 0, 20, 10)
        o = np.zeros(2)
        co = np.array([0.0, 0.0, 10.0])  # level ground at z = 10
        rng = np.random.default_rng(0)
        xy = rng.uniform([0.3, 0.3], [19.7, 9.7], (3000, 2))
        z = np.where(xy[:, 0] < 10, 16.0, 19.0) + rng.normal(0, 0.05, len(xy))
        v, f, stats = build(plan, np.c_[xy, z], co, o, 0.6, 2.0)
        self.assertEqual(stats["tiers"], 2)
        self.assertLess(stats["tier_mae"], 0.2)
        tops = np.unique(np.round(v[v[:, 2] > 12, 2], 3))
        np.testing.assert_allclose(tops, [16.0, 19.0], atol=0.1)
        floor = v[v[:, 2] < 12]
        np.testing.assert_allclose(floor[:, 2], 10.0)


if __name__ == "__main__":
    unittest.main()
