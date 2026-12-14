"""Known dimensions and synthetic roof features. All geometry is in meters."""

import unittest
from partition import *
from reassemble import join
from roofs import solid


def field(raised=False):
    def roof(x, y):
        z = 7 + 0.16 * y
        if raised:
            z = z + np.where((abs(x) < 2.15) & (abs(y) < 1.55), 1.55, 0)
        return z

    p = sh.box(-8, -6, 8, 6)
    x, y = np.meshgrid(np.arange(-8, 8.01, 0.5), np.arange(-6, 6.01, 0.5))
    xy = np.c_[x.ravel(), y.ravel()]
    i = np.arange(len(xy)).reshape(x.shape)[:-1, :-1].ravel()
    n = x.shape[1]
    t = np.vstack([np.c_[i, i + 1, i + n], np.c_[i + n, i + 1, i + n + 1]])
    v, f, m = solid(p, xy, t, roof(*xy.T), np.array([0.04, 0.03, 0.5]))
    rng = np.random.default_rng(81)
    q = rng.uniform([-8, -6], [8, 6], (4650, 2))
    q = np.c_[q, roof(*q.T) + rng.normal(0, 0.025, len(q))]
    return v, f, len(t), q, m


class Volumes(unittest.TestCase):
    def check(self, v, f, n, q, m, cutline=None):
        pieces, _ = partition(v, f, n, q, cutline)
        for piece in pieces:
            validate(piece["v"], piece["f"])
        pairs = [(a["v"], a["f"]) for a in pieces]
        x, t, digest, c = join(pairs)
        self.assertEqual(digest, join(pairs[::-1])[2])
        self.assertAlmostEqual(m, validate(x, t), places=5)
        self.assertAlmostEqual(m, sum(volume(*pair) for pair in pairs), places=5)
        return pieces

    def test_raised(self):
        items = self.check(*field(True))
        self.assertEqual(len(items), 2)
        self.assertEqual(items[1]["kind"], "RAISED")
        self.assertGreater(items[1]["v"][:, 2].min(), 6)
        self.assertTrue(items[1]["plan"].area > 10)

    def test_simple(self):
        self.assertEqual(len(self.check(*field(False))), 1)

    def test_cut_and_cap(self):
        items = self.check(*field(True), np.array([[4.12, -6], [4.44, 6]]))
        self.assertEqual(len(items), 3)

    def test_shared_wall(self):
        pieces = self.check(*field(False), np.array([[0, -6], [0, 6]]))
        self.assertEqual(len(pieces), 2)
        self.assertAlmostEqual(sum(x["plan"].area for x in pieces), 192)

    def test_duplicate(self):
        v, f, n, q, m = field()
        with self.assertRaises(ValueError):
            join([(v, f), (v, f)])

    def test_crossed_cuts(self):
        v, f, n, q, m = field()
        pts = np.c_[v[: len(v) // 2], v[len(v) // 2 :, 2]]
        t = f[:n]
        labels = np.zeros(len(t), int)
        for k in [0, 1]:
            pts, t, h, labels = cut(pts, t, pts[:, k] - 0.37, labels)
            labels[(h[t].mean(1) > 0) & (labels == 0)] = k + 1
        groups = []
        for k in range(3):
            xy, tt = compact(pts, t[labels == k])
            size = len(xy)
            rows = np.vstack([xy[:, :3], xy[:, [0, 1, 3]]])
            faces = np.vstack([tt, tt[:, ::-1] + size, walls(tt, size)])
            validate(rows, faces)
            groups.append((rows, faces))
        V, F, _, _ = join(groups)
        self.assertAlmostEqual(validate(V, F), m, places=5)


if __name__ == "__main__":
    unittest.main()
