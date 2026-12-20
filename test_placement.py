"""Independent NOAA numerical controls and foundation regression tests."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import shapely
from pyproj import CRS, Transformer

from test_texture import available, fixture
from texture.geodesy import Frame, global_xyz

if available:
    import rasterio

    from texture.__main__ import main
    from texture.check import verify
    from texture.contact import Terrain, fit
    from texture.geometry import prism
    from texture.preview import adaptive


# NOAA NCAT and geoid height API (model 14). Longitude, latitude, E, N, geoid.
CONTROL = np.array(
    [
        [-71.091923, 42.367949, 327749.979, 4692750.039, -27.766],
        [-71.100800, 42.361032, 327000.026, 4691999.987, -27.797],
        [-71.082597, 42.361364, 328500.001, 4691999.962, -27.771],
        [-71.101250, 42.374532, 327000.032, 4693499.983, -27.760],
        [-71.083043, 42.374865, 328500.018, 4693500.051, -27.735],
    ]
)
SURVEY = CRS("EPSG:6348+5703")
GRID = os.getenv("EAVESDRIP_GEOID18")


class Controls(unittest.TestCase):
    def test_utm(self):
        xy = Transformer.from_crs(6318, 6348, always_xy=True).transform(
            *CONTROL[:, :2].T
        )
        np.testing.assert_allclose(
            np.column_stack(xy), CONTROL[:, 2:4], atol=0.001, rtol=0
        )

    def test_westford(self):
        # NOAA WES2 ARP, PID AF9520. Both coordinate sets at 2010.0.
        nad = (1492233.943, -4458090.928, 4296046.088)
        llh = Transformer.from_crs(6317, 6319, always_xy=True).transform(*nad)
        np.testing.assert_allclose(
            global_xyz(*llh, 2010.0),
            (1492233.165, -4458089.496, 4296046.052),
            atol=0.002,
            rtol=0,
        )

    def test_wrong_survey(self):
        for crs in ("EPSG:6348", "EPSG:26919+5703"):
            with self.assertRaisesRegex(ValueError, "NAVD88"):
                Frame(crs, [327750, 4692750], grid="unused")

    @unittest.skipUnless(GRID, "Set EAVESDRIP_GEOID18 to the NOAA grid")
    def test_grid_and_tile_transform(self):
        frame = Frame(SURVEY, CONTROL[0, 2:4], grid=GRID)
        np.testing.assert_allclose(
            frame.grid(*CONTROL[:, :2].T), CONTROL[:, 4], atol=0.005, rtol=0
        )
        with self.assertRaises(ValueError):
            frame.grid(0.0, 0.0)
        p = CONTROL[:, 2:5].copy()
        p[:, 2] = 3.0
        xyz = np.c_[frame.enu(p), np.ones(len(p))] @ np.reshape(
            frame.transform(), (4, 4)
        )
        llh = np.column_stack(
            Transformer.from_crs(
                7789, 6319, always_xy=True, allow_ballpark=False
            ).transform(*xyz[:, :3].T, tt=np.full(len(p), 2010.0))[:3]
        )
        np.testing.assert_allclose(llh[:, :2], CONTROL[:, :2], atol=2e-8, rtol=0)
        np.testing.assert_allclose(llh[:, 2], 3 + CONTROL[:, 4], atol=0.005, rtol=0)


def write_dem(path, z, survey=SURVEY, origin=(0, 12)):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        crs=survey.to_wkt(),
        transform=rasterio.transform.from_origin(*origin, 1, 1),
        width=z.shape[1],
        height=z.shape[0],
        count=1,
        dtype="float32",
        nodata=-9999,
    ) as dst:
        dst.write(z.astype("f4"), 1)


@unittest.skipUnless(available, "Install texture requirements")
class Contact(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "test.tif"
        y, x = np.indices((12, 12))
        write_dem(self.path, 3 + np.sin(x + y * 0.8) * 0.4)
        self.dem = Terrain(self.path, SURVEY)
        roof, wall = prism(shapely.box(2.2, 2.1, 9.3, 9.4), 3.0, 12.0)
        self.tri = np.concatenate([roof, wall, roof[:, ::-1] - [0, 0, 9]])
        self.wall = wall

    def test_fit(self):
        from partition import boundary, validate

        before = self.tri.copy()
        mesh, report = fit(self.tri, self.dem)
        self.assertEqual(report["status"], "fitted", report)
        self.assertGreater(len(mesh), len(before))
        np.testing.assert_array_equal(self.tri, before)
        np.testing.assert_array_equal(mesh[:2], before[:2])
        v, inv = np.unique(mesh.reshape(-1, 3), axis=0, return_inverse=True)
        f = inv.reshape(-1, 3)
        self.assertGreater(validate(v, f), 0)
        edges = v[boundary(f[(mesh[:, :, 2] < 5).all(1)])]
        u = np.linspace(0, 1, 101)[None, :, None]
        xyz = (edges[:, :1] * (1 - u) + edges[:, 1:] * u).reshape(-1, 3)
        np.testing.assert_allclose(xyz[:, 2], self.dem.sample(xyz), atol=0.005, rtol=0)
        _, r = fit(self.wall, self.dem, bottom=3.0)
        self.assertEqual(r["status"], "fitted")
        xy, row, col, idx = adaptive(self.dem)
        a, b, c = xy[idx].reshape(-1, 3, 2).transpose(1, 0, 2)
        self.assertTrue(
            ((b - a)[:, 0] * (c - a)[:, 1] > (b - a)[:, 1] * (c - a)[:, 0]).all()
        )
        centers = (a + b + c) / 3
        # Only the cells along a foundation have every full-resolution vertex.
        t = self.dem.touched
        dense = t[1:, 1:] & t[:-1, :-1] & t[1:, :-1] & t[:-1, 1:]
        j, i = np.floor(self.dem.pixel(centers)).astype(int).T
        local = dense[i, j]
        self.assertGreater(dense.sum(), 0)
        self.assertEqual(local.sum(), 2 * dense.sum())
        np.testing.assert_allclose(
            self.dem.sample(centers[local]),
            self.dem.z[row, col][idx].reshape(-1, 3).mean(1)[local],
            atol=1e-7,
        )

    def test_review_keeps_entire_solid(self):
        m, r = fit(self.tri, self.dem, limit=0.05)
        self.assertIs(m, self.tri)
        self.assertEqual(r["reason"], "shift limit")
        self.dem.z[2, 5] = np.nan
        m, r = fit(self.tri, self.dem)
        self.assertIs(m, self.tri)
        self.assertEqual(r["reason"], "missing DEM support")

    def test_leaning_walls_stay_walls(self):
        # Spot-fix pieces are written at 0.1 mm: a wall whose top sits 1e-4 m
        # outside its foot faces slightly down and must not count as floor 9 m up.
        t = self.tri.copy()
        top = t[:, :, 2] > 11.99
        t[top, :2] += 1e-4 * np.sign(t[top, :2] - [5.75, 5.75])
        m, r = fit(t, self.dem)
        self.assertEqual(r["status"], "fitted", r)
        # A real underside high up is still not a single grade plane.
        roof, _ = prism(shapely.box(4, 4, 6, 6), 8.0, 9.0)
        ceiling = roof[:, ::-1] * [1, 1, 0] + [0, 0, 8.0]
        _, r = fit(np.concatenate([self.tri, ceiling]), self.dem)
        self.assertEqual(r["reason"], "nonplanar source grade")

    def test_dem_vertical_required(self):
        write_dem(self.path, self.dem.z, CRS(6348))
        with self.assertRaisesRegex(ValueError, "NAVD88"):
            Terrain(self.path, SURVEY)

    @unittest.skipUnless(GRID, "Set EAVESDRIP_GEOID18 to the NOAA grid")
    def test_export(self):
        fixture(self.root)
        grids = self.root / "grids"
        grids.mkdir(exist_ok=True)
        write_dem(grids / "dem.tif", np.full((60, 60), 3.25), origin=(327000, 4692060))
        out = self.root / "delivery"
        main(
            [
                str(self.root),
                str(self.root / "first.tif"),
                "--out",
                str(out),
                "--geoid-grid",
                GRID,
                "--compression",
                "jpeg",
                "--ground",
            ]
        )
        doc = json.loads((out / "contact.json").read_text())
        for summary in doc["summary"].values():
            self.assertEqual(summary["fitted"], 2)
            self.assertEqual(summary["after_max_m"], 0)
        self.assertTrue((out / "ground.glb").is_file())
        # Geometry only: imagery is streamed onto it by the viewers, never baked from local orthos.
        glb = (out / "ground.glb").read_bytes()
        gltf = json.loads(glb[20 : 20 + int.from_bytes(glb[12:16], "little")])
        self.assertFalse(gltf.get("images"))
        self.assertNotIn("TEXCOORD_0", gltf["meshes"][0]["primitives"][0]["attributes"])
        # ground.json: the ground as a quadtree in the buildings' frame, cut small for draped imagery.
        gdoc = json.loads((out / "ground.json").read_text())
        # A zero top-level error makes Cesium skip the tileset: no ground at all.
        self.assertGreater(gdoc["geometricError"], 0)
        tiles = gdoc["root"]
        build = json.loads((out / "tileset.json").read_text())["root"]
        self.assertEqual(tiles["transform"], build["transform"])
        stack, leaves = [tiles], []
        while stack:
            t = stack.pop()
            self.assertTrue((out / t["content"]["uri"]).is_file(), t)
            self.assertTrue(t["content"]["uri"].startswith("ground/"))
            stack += t.get("children", [])
            if "children" not in t:
                leaves.append(t)
                self.assertEqual(t["geometricError"], 0)
                # 4 x 4 primitives per leaf, each at most 28 m: MassGIS level 20 when draped.
                self.assertLessEqual(2 * max(t["boundingVolume"]["box"][3], t["boundingVolume"]["box"][7]), 4 * 28 + 10)
        self.assertTrue(leaves)
        self.assertEqual(verify(self.root, out)["solid_fitted"], 2)
        doc["buildings"]["first"]["solid"]["after_max_m"] = 0.04
        (out / "contact.json").write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "tolerance"):
            verify(self.root, out)
