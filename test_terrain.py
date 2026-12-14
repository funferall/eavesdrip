import unittest, tempfile, shutil
from pathlib import Path
import numpy as np
import shapely as sh
from pyproj import CRS
from terrain import grid, aggregate, interpolate, export
from hybrid_gis import floor, move, assemble, terrain_delta, edge_check
from test_roofer import block
from roofer_score import parse


class Survey:
    cover = sh.box(-60, -60, 60, 60)

    def __init__(self, q):
        self.q = q

    def query(self, bounds, facade):
        return self.q


class TestTerrain(unittest.TestCase):
    def test_half_open(self):
        q = np.array(
            [
                [0, 0, 3, 2, 1],
                [0, 0.1, 1, 2, 1],
                [0.5, 0.5, 1, 2, 1],
                [0.5, 0.5, 5, 6, 1],
                [0.5, 0.5, 12, 5, 1],
                [1, 0, 91, 5, 1],
                [0, 1, 98, 5, 1],
            ]
        )
        g, d, r = aggregate(Survey(q), (0, 0, 1, 1))
        self.assertEqual(g[1, 0], 2.0)
        self.assertTrue(np.isnan(g[0, 1]))
        self.assertEqual(np.nanmax(d), 12)
        self.assertEqual(r[0, 1], 5)
        with self.assertRaises(ValueError):
            grid([0.25, 0, 1, 1])

    def test_no_ground(self):
        g = np.full((100, 100), np.nan, dtype="f4")
        self.assertTrue(np.isnan(interpolate(g)[0]).all())
        g[:, 0] = 14
        d, gap = interpolate(g)
        self.assertTrue(np.isnan(d[:, 49:]).all())
        np.testing.assert_allclose(d[:, :49], 14)
        self.assertEqual(gap[0, 48], 24)

    def test_local_same(self):
        g = np.random.default_rng(123).normal(100, 1, size=(210, 230)).astype("f4")
        g[83:122, 75:142] = np.nan
        mask = np.zeros_like(g, bool)
        mask[90:112, 80:127] = True
        np.testing.assert_array_equal(
            interpolate(g, mask)[0][mask], interpolate(g)[0][mask]
        )

    def test_floor(self):
        obj, v = block()
        f = parse(obj, v)[0]
        parts = [("p", "", "CORE", v, f)]
        new = move(parts, 0.15)
        np.testing.assert_array_equal(new[0][3][4:], v[4:])
        self.assertAlmostEqual(assemble(new)[3], 80 - 0.15 * floor(v, f)[0].area)
        with self.assertRaises(ValueError):
            move(parts, 3.95)

    def test_mask_and_edge(self):
        x, y = np.mgrid[-6:9:0.5, -6:9:0.5].reshape(2, -1)
        q = np.c_[
            x,
            y,
            np.where((abs(x) < 4) & (abs(y) < 4), 12.0, 5.0),
            np.full(len(x), 2),
            np.ones(len(x)),
        ]
        args = [
            Survey(q),
            sh.box(-4, -4, 4, 4),
            np.array([0, 0, 4.9]),
            np.zeros(2),
            500,
        ]
        result = terrain_delta(*args)
        self.assertEqual(result["reason"], "dem")
        self.assertAlmostEqual(result["candidate_m"], 0.1)
        args[0].cover = sh.box(-10, -10, 10, 10)
        self.assertEqual(terrain_delta(*args)["reason"], "edge_context")
        self.assertIsNone(edge_check(q, args[1])["edge_spread_m"])

    @unittest.skipUnless(
        shutil.which("gdalinfo") and shutil.which("gdal_translate"), "needs GDAL CLI"
    )
    def test_geotiff(self):
        with tempfile.TemporaryDirectory() as d:
            export(
                Path(d) / "ground.tif",
                np.ones((3, 4)),
                [694500, 4687500, 694502, 4687501.5],
                CRS("EPSG:6347+5703"),
            )


if __name__ == "__main__":
    unittest.main()
