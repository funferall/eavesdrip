import unittest
import numpy as np
import shapely as sh
from facades import inspect_edge
from roofs import coupled_hip, design, envelope


class TestV2(unittest.TestCase):
    def test_uniform_clutter(self):
        rng = np.random.default_rng(10)
        for _ in range(60):
            t = rng.uniform(-4, 4, 130)
            a = np.c_[
                t,
                rng.uniform(-0.6, 1.3, len(t)),
                rng.uniform(2, 7, len(t)),
                np.full(len(t), 5),
                rng.choice([1, 2], len(t)),
            ]
            self.assertIsNone(inspect_edge(a, 8))

    def test_facade(self):
        rng = np.random.default_rng(2)
        for slope in [0.0, -0.055, 0.03]:
            t = rng.uniform(-4.6, 4.6, 100)
            d = 0.4 + slope * t + rng.normal(0, 0.024, len(t))
            A = np.c_[
                t,
                d,
                rng.uniform(1.5, 5.0, len(t)),
                np.ones(len(t)),
                rng.choice([120, 220], len(t)),
            ]
            A[:15, 1] = rng.uniform(-0.6, 1.2, 15)
            r = inspect_edge(A, 10)
            self.assertIsNotNone(r)
            self.assertLess(abs(r["inset_m"] - 0.4), 0.02)
            self.assertLess(abs(r["slope"] - slope), 0.009)
            self.assertEqual(r["split"], "sources")
            A[:, 2] = 3.0
            self.assertIsNone(inspect_edge(A, 10))

    def test_slope_clip(self):
        from facades import shift_lines, cut_solid
        from roofs import solid
        from walls import screen

        p = sh.Polygon([(0, 0), (10, 0), (10, 8), (0, 8)])
        xy = np.asarray(p.exterior.coords)[:-1]
        v, f, original = solid(
            p,
            xy,
            np.array([[0, 1, 2], [2, 3, 0]]),
            np.full(4, 9.0),
            np.array([0.0, 0.1, 2.0]),
        )
        for sides, area, expected in [
            ([0], 75.0, 75 * (7 - 0.1 * 4.25)),
            ([0, 1, 2, 3], 63.0, 63 * (7 - 0.1 * 4)),
        ]:
            adjusted = shift_lines(p, {i: dict(slope=0.0, inset_m=0.5) for i in sides})
            self.assertAlmostEqual(adjusted.area, area)
            V, F, nt, volume = cut_solid(adjusted, v, f, 2)
            self.assertAlmostEqual(volume, expected, delta=0.01)
            self.assertLess(volume, original)
        with self.assertRaises(ValueError):
            shift_lines(p, {0: dict(slope=0.0, inset_m=-0.5)})
        r = dict(
            vegetation=0.0,
            length=10,
            span_m=9,
            n_in=20,
            n_test=22,
            split_m=0.05,
            slope=0.01,
            inset_m=0.30,
        )
        self.assertEqual(screen(r), "eligible")
        self.assertEqual(screen(dict(r, vegetation=0.9)), "vegetation")
        self.assertEqual(screen(dict(r, inset_m=0.1)), "offset")

    def test_hidden_hip(self):
        rng = np.random.default_rng(7)
        xy = rng.uniform([-4, -3], [4, 3], (1000, 2))
        xy = xy[np.linalg.norm(xy, axis=1) > 2.45]
        z = 4 + np.minimum(4 - abs(xy[:, 0]), 3 - abs(xy[:, 1])) * 0.48
        result = coupled_hip(
            np.c_[xy, z + rng.normal(0, 0.04, len(z))],
            sh.box(-4, -3, 4, 3),
            np.zeros(3),
        )
        self.assertIsNotNone(result)
        self.assertAlmostEqual(
            envelope(np.array([[0.0, 0.0, 1.0]]), *result)[0], 5.44, delta=0.05
        )
        self.assertIsNone(
            coupled_hip(np.c_[xy, z * 0 + 4], sh.box(-4, -3, 4, 3), np.zeros(3))
        )


if __name__ == "__main__":
    unittest.main()
