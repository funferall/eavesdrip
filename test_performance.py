"""Equivalence checks for the bounded worker and raster paths."""

from pathlib import Path
import tempfile
import unittest
import numpy as np
from ordered import run_jobs, volume_lines
from hybrid_finish import fingerprints
from roofer_score import face_triangles, batch_faces
from terrain import aggregate, grid_dem, interpolate
from tiles import Mosaic
from test_roofer import block
from test_terrain import Survey


class SameResults(unittest.TestCase):
    def test_spawning(self):
        jobs = [-10, 4, -1, 3, -9, 1] * 5
        self.assertEqual(list(run_jobs(abs, iter(jobs), 2)), list(map(abs, jobs)))
        with self.assertRaises(ValueError):
            list(run_jobs(abs, [], 0))
        with self.assertRaises(TypeError):
            list(run_jobs(abs, [None], 2))

    def test_repeat_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "volumes.jsonl").write_text('{"PARENT_ID":"test"}\n' * 2)
            with self.assertRaises(ValueError):
                volume_lines(p)

    def test_reference_catches_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "grids").mkdir()
            f = p / "grids" / "a"
            f.write_bytes(b"AA")
            before = fingerprints(p, ["grids"])
            f.write_bytes(b"AB")
            self.assertNotEqual(before, fingerprints(p, ["grids"]))

    def test_face_order_and_bad_geometry(self):
        obj, v = block()
        faces = obj["CityObjects"]["a"]["geometry"][0]["boundaries"][0]
        faces.extend([[[0, 1, 2]]] * 5)
        self.assertEqual(
            list(batch_faces(v, faces)), [face_triangles(v, f) for f in faces]
        )
        faces.append([[0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "degenerate_polygon"):
            list(batch_faces(v, faces))

    def test_interpolation_crosses_four_blocks(self):
        g = np.random.default_rng(31).normal(41, 4, (710, 715)).astype("f4")
        g[610:675, 601:690] = np.nan
        g[10:130, 560:705] = np.nan
        for got, want in zip(grid_dem(g, 3), interpolate(g)):
            np.testing.assert_array_equal(got, want)

    def test_mm_bins_negative_and_edge(self):
        # One cache block in X and five in Y, with points on cell and
        # strip edges, including the excluded east and north bounds.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            meta = dict(
                tile="tile",
                schema=2,
                bounds=[-2, 0, 12, 70],
                origin=[-3, -1],
                size=[1, 5],
            )
            folder = p / "tile"
            folder.mkdir()
            points = np.array(
                [
                    [1000, 1000, -456, 2, 4],
                    [1500, 1000, 890, 2, 3],
                    [1499, 1499, 102, 2, 7],
                    [1850, 33000, 285, 2, 1],
                    [1850, 33000, 911, 6, 1],
                    [1850, 33000, 1305, 5, 1],
                    [15000, 34000, 300, 6, 1],
                    [1000, 71000, 1000, 6, 1],
                ],
                dtype=np.int32,
            )
            np.save(folder / "points.npy", points)
            np.save(folder / "offsets.npy", [0, 3, 3, 7, 7, 8])
            b = meta["bounds"]
            m = Mosaic(p, [meta], b)
            q = m.query(b, facade=True)
            expected = aggregate(Survey(q), b)
            for got, want in zip(aggregate(m, b, 3), expected):
                np.testing.assert_array_equal(got, want)
            z, d, r = aggregate(m, b, 2, need_dsm=False)
            self.assertIsNone(d)
            np.testing.assert_array_equal(z, expected[0])
            np.testing.assert_array_equal(r, expected[2])


if __name__ == "__main__":
    unittest.main()
