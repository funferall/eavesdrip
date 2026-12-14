"""Run with python -m unittest -v. Synthetic fixtures, not validation data."""

import unittest
import tempfile
from types import SimpleNamespace
import build
from build import *
from tiles import stage_one
from roofs import reconstruct


def scene(kind="gable", gap=False, rotate=0.36):
    rng = np.random.default_rng(315)
    X = rng.uniform(-25, 25, (50000, 2))
    x, y = X.T
    inside = (abs(x) < 9) & (abs(y) < 6)
    if kind == "court":
        inside &= ~((abs(x) < 3) & (abs(y) < 2))
    h = 7 - 0.5 * abs(y)
    if kind == "hip":
        h = np.minimum(h, 4 + 0.5 * (9 - abs(x)))
    if kind in ["plane", "court"]:
        h = np.full(len(x), 6.0)
    if kind == "step":
        h = np.where(x < 0, 6.0, 10.0)
    klass = np.where(inside, 6, 2)
    if gap:
        klass[inside & (x * x + y * y < 6.25)] = 5
    z = 80 + 0.04 * x - 0.01 * y + rng.normal(0, 0.035, len(x)) + np.where(inside, h, 0)
    z[klass == 5] += rng.uniform(2, 9, (klass == 5).sum())
    c, s = np.cos(rotate), np.sin(rotate)
    return np.c_[X @ np.array([[c, s], [-s, c]]), z, klass]


def write(path, q):
    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.add_crs(CRS.from_epsg(6347))
    hdr.offsets = [695000, 4688000, 80]
    d = laspy.LasData(hdr)
    d.x = q[:, 0] + 695000
    d.y = q[:, 1] + 4688000
    d.z = q[:, 2]
    d.classification = q[:, 3].astype("u1")
    d.write(path)


import laspy


class Buildings(unittest.TestCase):
    def check(self, kind, gap=False):
        q = scene(kind, gap)
        p, stats, flags = next(outlines(q, q[:, 3] == 6, np.zeros(2)))
        v, f, n, r = reconstruct(p, q)
        self.assertLess(abs(p.area / (192 if kind == "court" else 216) - 1), 0.06)
        self.assertTrue(np.isfinite(v).all())
        if kind == "court":
            self.assertEqual(len(p.interiors), 1)
        if gap:
            self.assertEqual(len(p.interiors), 0)
            self.assertGreater(stats["infill_m2"], 5.0)
        ref = {"plane": 6, "court": 6, "hip": 31 / 6, "gable": 5.5, "step": 8}[kind]
        self.assertLess(abs(r["mean_h_m"] - ref), 0.18)
        print(kind, gap, r["method"], r["area_m2"], r["volume_m3"])
        return r

    def test_simple(self):
        for kind in ["plane", "gable", "hip", "court", "step"]:
            with self.subTest(kind=kind):
                self.check(kind)

    def test_canopy(self):
        r = self.check("gable", True)
        self.assertLess(abs(r["volume_m3"] / 1188 - 1), 0.06)

    def test_inset(self):
        p = sh.box(-9, -6, 9, 6)
        v, f, n, r = reconstruct(p, scene("plane", rotate=0))
        self.assertAlmostEqual(inset_volume(p, v, f, n, 0.3), 17.4 * 11.4 * 6, delta=1)

    def test_notch(self):
        q = scene(rotate=0)
        missing = (q[:, 0] ** 2 + (q[:, 1] - 6) ** 2 < 2.5**2) & (q[:, 3] == 6)
        q[missing, 3] = 5
        q[missing, 2] += 5
        p, s, flags = next(outlines(q, q[:, 3] == 6, np.zeros(2), True))
        self.assertIn("inferred_edge", flags)
        self.assertGreater(s["edge_add_m2"], 5)
        q[missing, 3] = 2
        q[missing, 2] = 80.0
        p, s, flags = next(outlines(q, q[:, 3] == 6, np.zeros(2), True))
        self.assertNotIn("inferred_edge", flags)

    def test_no_roof(self):
        q = scene()
        with self.assertRaises(ValueError):
            reconstruct(sh.box(-8, -4, 8, 4), q[q[:, 3] != 6])

    def test_seams(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            q = scene(gap=True)
            q = q[(abs(q[:, :2]) < 25).all(1)]

            def run(name, parts):
                cache = root / name
                args = SimpleNamespace(
                    out=str(root / (name + "_out")),
                    cache=cache,
                    halo=20,
                    inset=0.3,
                    mask_test=False,
                    edge_test=False,
                    repair_notches=False,
                )
                for tile, pts, box in parts:
                    src = root / (tile + ".laz")
                    write(src, pts)
                    stage_one(
                        (
                            src,
                            cache,
                            None,
                            (np.array(box) + [695000, 4688000] * 2).tolist(),
                        )
                    )
                meta = [
                    json.loads(p.read_text()) for p in sorted(cache.glob("*/info.json"))
                ]
                for m in meta:
                    process(m, meta, args, np)
                meshes = [
                    json.loads(s)
                    for p in Path(args.out).glob("*/meshes.jsonl")
                    for s in p.read_text().splitlines()
                ]
                return meshes

            one = run("one", [("site", q, [-25, -25, 25, 25])])
            self.assertEqual(len(one), 1)
            parts = []
            for i in [-25, 0]:
                for j in [-25, 0]:
                    k = (
                        (q[:, 0] >= i)
                        & (q[:, 0] < i + 25)
                        & (q[:, 1] >= j)
                        & (q[:, 1] < j + 25)
                    )
                    parts.append(("q" + str(len(parts)), q[k], [i, j, i + 25, j + 25]))
            four = run("four", parts)
            self.assertEqual(len(four), 1)
            self.assertEqual(one[0]["id"], four[0]["id"])
            self.assertEqual(one[0]["faces"], four[0]["faces"])
            np.testing.assert_allclose(
                one[0]["xyz"], four[0]["xyz"], atol=0.001, rtol=0
            )
            self.assertEqual(run("missing", parts[:-1]), [])


if __name__ == "__main__":
    unittest.main()
