import unittest
import build
from test_pipeline import scene
import numpy as np
import shapely as sh
from shapely.affinity import rotate
from contacts import detect, partition
from roofs import reconstruct, solid, predict, design
from planes import groups
from architecture import planar


class Architecture(unittest.TestCase):
    def test_rotated_step(self):
        q = scene("step")
        p = rotate(sh.box(-9, -6, 9, 6), 0.36, use_radians=True)
        cloud = q[q[:, 3] == 6]
        r = detect(p, cloud[:, :3])
        self.assertIsNotNone(r)
        self.assertAlmostEqual(r["jump_m"], 4, delta=0.2)
        self.assertLess(r["line"].distance(sh.Point(0, 0)), 0.15)
        v, f, n, stats = reconstruct(p, q)
        parts = partition("s", p, cloud, r, v, f, n, stats["volume_m3"])
        self.assertEqual(len(parts), 2)
        self.assertLess(abs(sum(x[0]["volume_m3"] for x in parts) - 1728), 15)
        self.assertLess(r["after_m"], r["before_m"])

    def test_no_step(self):
        p = rotate(sh.box(-9, -6, 9, 6), 0.36, use_radians=True)
        for kind in ["hip", "gable", "plane"]:
            q = scene(kind)
            self.assertIsNone(detect(p, q[q[:, 3] == 6, :3]))
        q = scene("plane")
        q[(q[:, 0] > 0) & (q[:, 1] > 2), 2] += 2.7
        self.assertIsNone(detect(p, q[q[:, 3] == 6, :3]))

    def test_ridge(self):
        p = sh.box(-6, -4, 6, 4)
        c = np.array([[0.6, 0.0, 8.0], [-0.6, 0.0, 8.0]])
        xy = np.random.default_rng(4).uniform([-6, -4], [6, 4], (2500, 2))
        for sign, kind in [(1, "RIDGE"), (-1, "VALLEY")]:
            q = np.c_[xy, 8 - sign * 0.6 * abs(xy[:, 0])]
            pts, t, z = planar(p, q, c)
            v, f, vol = solid(p, pts, t, z, np.zeros(3))
            self.assertAlmostEqual(vol, p.area * (8 - sign * 1.8), places=3)
            faces, creases = groups(v, f[: len(t)])
            self.assertEqual(len(faces), 2)
            self.assertEqual([r[1] for r in creases], [kind])
            self.assertLess(abs(predict(v, f, len(t), q) - q[:, 2]).max(), 1e-5)


if __name__ == "__main__":
    unittest.main()
