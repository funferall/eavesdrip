"""Opt-in texture tests, skipped when only the base Eavesdrip environment is installed."""

import csv
import importlib.util
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import shapefile
import shapely
from fast import Writer, put_mesh
from pyproj import CRS

available = all(
    importlib.util.find_spec(name) for name in ("rasterio", "mapbox_earcut", "PIL")
)
if available:
    import rasterio
    from texture.__main__ import main
    from texture.check import verify
    from texture.export import Frame
    from texture.geometry import prism
    from texture.i3s import stage, unwrap
    from texture.relief import estimate
    from texture.table import write_table


def fixture(root):
    """Two small parents across a cell boundary in a projected grid."""
    d = root / "buildings"
    d.mkdir()
    crs = CRS("EPSG:6348+5703")
    (d / "survey.wkt").write_text(crs.to_wkt())
    for name in ["plans", "parents"]:
        (d / f"{name}.prj").write_text(crs.sub_crs_list[0].to_wkt("WKT1_ESRI"))
    with (
        Writer(str(d / "parents.shp"), shapeType=31) as meshes,
        shapefile.Writer(str(d / "plans.shp"), shapeType=5) as plans,
    ):
        meshes.field("PARENT_ID", "C", 35)
        meshes.field("SOURCE", "C", 14)
        plans.field("BID", "C", 35)
        for x, uid, src in [(14, "first", "ROOFER"), (38, "b2345678", "V7")]:
            fp = shapely.box(327000 + x, 4692010, 327012 + x, 4692024)
            roof, wall = prism(fp, 3, 12)
            t = np.concatenate((roof, wall, roof[:, ::-1] - [0, 0, 9]))
            put_mesh(meshes, t.reshape(-1, 3), np.arange(t.size // 3).reshape(-1, 3))
            meshes.record(uid, src)
            plans.shape(shapely.orient_polygons(fp, exterior_cw=True).__geo_interface__)
            plans.record(uid)
    for year in ["first", "second"]:
        with rasterio.open(
            root / f"{year}.tif",
            "w",
            driver="GTiff",
            crs="EPSG:6348",
            transform=rasterio.transform.from_origin(327000, 4692060, 0.15, 0.15),
            width=400,
            height=400,
            count=3,
            dtype="uint8",
        ) as f:
            a = np.full((3, 400, 400), 80, np.uint8)
            for x in [14, 38]:
                a[:, 240:333, int((x + 1) / 0.15) : int((x + 13) / 0.15)] = 200
            f.write(a)


@unittest.skipUnless(available, "Optional texture dependencies")
class TextureTests(unittest.TestCase):
    def test_frame(self):
        center = [327750.0, 4692750.0]
        frame = Frame(6348, center, -28.4)
        np.testing.assert_allclose(
            frame.enu(np.array([[*center, 10.0], [*center, 0.0]])),
            [[0, 0, 10], [0, 0, 0]],
            atol=1e-6,
        )
        rotation = np.array(frame.transform()).reshape(4, 4).T[:3, :3]
        self.assertAlmostEqual(np.linalg.det(rotation), 1.0)

    def test_bays(self):
        t = np.array([[[0.0, 0, 0, -0.3, 1], [10, 0, 0, 3.7, 1], [10, 0, 5, 3.7, 0]]])
        pieces = unwrap(t)
        self.assertTrue(((pieces[:, :, 3] >= 0) & (pieces[:, :, 3] <= 1)).all())
        self.assertAlmostEqual(
            np.cross(
                pieces[:, 1, :3] - pieces[:, 0, :3], pieces[:, 2, :3] - pieces[:, 0, :3]
            )[:, 1].sum(),
            -50.0,
        )

    def test_lean(self):
        poly = shapely.box(20, 20, 50, 50)
        roof, walls = prism(poly, 0, 10)
        rgb = np.zeros((3, 700, 700), np.uint8)
        rgb[:, 200:500, 210:510] = 200
        r = estimate(
            [({"PARENT_ID": "test"}, np.concatenate([roof, walls]))],
            rgb,
            rasterio.transform.from_origin(0, 70, 0.1, 0.1),
        )
        self.assertEqual(r["test"]["choice"], "own")
        np.testing.assert_allclose(r["test"]["k_used"], [0.1, 0], atol=0.01)

    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            out = root / "out"
            args = [
                str(root),
                str(root / "first.tif"),
                str(root / "second.tif"),
                "--out",
                str(out),
                "--cell",
                "30",
                "--geoid",
                "-28.4",
                "--compression",
                "jpeg",
            ]
            if shutil.which("ogr2ogr") and shutil.which("ogrinfo"):
                args.append("--gdb")
            main(args)
            records = json.loads((out / "facades.json").read_text())
            self.assertEqual(records["first"]["geometry"], "mesh")
            self.assertEqual(records["b2345678"]["geometry"], "blocks")
            self.assertEqual(records["first"]["floors"], 3)
            self.assertEqual(len(records["first"]["lean"]), 2)
            self.assertEqual(len({r["tile"] for r in records.values()}), 2)
            ts = json.loads((out / "tileset.json").read_text())
            self.assertEqual(ts["asset"]["version"], "1.1")
            ids = []
            for group in ts["root"]["children"]:
                self.assertGreater(group["geometricError"], 0)
                for child in group["children"]:
                    self.assertEqual(child["geometricError"], 0)
                    path = out / child["content"]["uri"]
                    stage(path, root / "atlas.glb")
                    blob = path.read_bytes()
                    n = struct.unpack_from("<I", blob, 12)[0]
                    doc = json.loads(blob[20 : 20 + n])
                    ids.extend(node["extras"]["parent_id"] for node in doc["nodes"])
                    self.assertTrue(doc["images"])
            self.assertCountEqual(ids, records.keys())
            self.assertEqual(verify(root, out)["detail"], 2)
            write_table(out / "facades.json", out / "facades.csv")
            with (out / "facades.csv").open(newline="") as f:
                table = {r["PARENT_ID"]: r for r in csv.DictReader(f)}
            self.assertEqual(table.keys(), records.keys())
            self.assertEqual(
                table["first"]["WALL_SOURCE"], records["first"]["sources"]["wall"]
            )
            del records["first"]
            (out / "facades.json").write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, "Parent IDs"):
                verify(root, out)
            with self.assertRaises(FileExistsError):
                main(args)
