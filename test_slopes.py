"""Fitted sloped roofs for spot fixes: known shapes, closed solids and refusals."""

import sys
import unittest
from pathlib import Path

import numpy as np
import shapely as sh

sys.path.insert(0, str(Path(__file__).resolve().parent / ".claude/skills/building-spotfix/scripts"))

try:
    from common import Grid, manifold_ok, score, to_manifold, volume
    from fix_slopes import rebuild
except ImportError as e:  # GDAL Python bindings are part of the full environment
    raise unittest.SkipTest(f"spot-fix scripts need the full environment: {e}")

X0, Y0, N, GROUND = 326000.0, 4692040.0, 80, 5.0  # a 40 m square of 0.5 m cells


def scene(plan, height, noise=0.03):
    """Roof and ground grids for a roof height function over a plan, both in local metres."""
    x = (np.arange(N) + 0.5) * 0.5
    X, Y = np.meshgrid(x, 40 - x)
    inside = sh.contains_xy(plan, X, Y)
    z = np.where(inside, GROUND + height(X, Y) + np.random.default_rng(3).normal(0, noise, X.shape), np.nan)
    fp = sh.transform(plan, lambda xy: xy + [X0, Y0 - 40])
    return fp, Grid(z, X0, Y0), Grid(np.full(z.shape, GROUND), X0, Y0)


class Slopes(unittest.TestCase):
    def check(self, plan, height, mae=0.12):
        fp, ref, dem = scene(plan, height)
        V, F, ok, regs, _ = rebuild(fp, ref, dem, GROUND)
        self.assertTrue(ok)
        o = np.floor(V.min(0))
        self.assertTrue(manifold_ok(to_manifold(V, F, o)))
        self.assertGreater(volume(V - o, F), 0)
        s = score([(V, F)], fp, ref)
        self.assertGreater(s["model_cover"], 0.99)  # the solid stands on the whole plan
        self.assertLess(s["mae_m"], mae)
        self.assertAlmostEqual(V[:, 2].min(), GROUND, places=3)
        return [r["roof"] for r in regs], V, F

    def test_gable_at_any_angle(self):
        for deg in (0, 23, 71):
            t = np.radians(deg)
            box = sh.affinity.rotate(sh.box(12, 15, 28, 25), deg, origin=(20, 20))
            across = lambda x, y: -(x - 20) * np.sin(t) + (y - 20) * np.cos(t)
            roofs, _, _ = self.check(box, lambda x, y: 9 - 0.8 * abs(across(x, y)))
            self.assertEqual(roofs, ["gable"])

    def test_hip_and_mansard(self):
        edge = lambda x, y: np.minimum(8 - abs(x - 20), 5 - abs(y - 20))
        self.check(sh.box(12, 15, 28, 25), lambda x, y: 6 + 0.7 * edge(x, y))
        self.check(sh.box(12, 15, 28, 25), lambda x, y: np.minimum(6 + 2.5 * edge(x, y), 9))

    def test_low_rear_ell_is_not_swallowed(self):
        plan = sh.union_all([sh.box(12, 18, 28, 28), sh.box(16, 10, 21, 18)])
        roofs, _, _ = self.check(plan, lambda x, y: np.where(y > 18, 9 - 0.8 * abs(y - 23), 3.0), mae=0.25)
        self.assertGreaterEqual(len(roofs), 2)

    def test_dormer_does_not_tilt_the_roof(self):
        dormer = lambda x, y: (abs(x - 20) < 1.5) & (y > 21) & (y < 24)
        h = lambda x, y: np.where(dormer(x, y), 8.8, 9 - 0.8 * abs(y - 20))
        _, V, _ = self.check(sh.box(12, 15, 28, 25), h, mae=0.2)
        self.assertAlmostEqual(V[:, 2].max(), GROUND + 9, delta=0.3)

    def test_refuses_an_empty_footprint(self):
        fp, ref, dem = scene(sh.box(12, 15, 28, 25), lambda x, y: 9 + 0 * x)
        ref.a[:] = np.nan
        with self.assertRaises(SystemExit):
            rebuild(fp, ref, dem, GROUND)


if __name__ == "__main__":
    unittest.main()
