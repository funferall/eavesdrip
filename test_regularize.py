"""Regression tests for geometry exchange and MultiPatch serialization."""

import unittest, tempfile, struct
import numpy as np
from pathlib import Path
import shapefile
from regularize import model, replace
from test_volumes import field
from partition import partition, validate
from reassemble import join, decode
from fast import Writer, put_mesh, unique_rows


class Detail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v, f, n, q, m = field(True)
        cls.host, cls.cap = partition(v, f, n, q)[0]
        for part in (cls.host, cls.cap):
            part["vol"] = validate(part["v"], part["f"])

    def test_supported_forms(self):
        for name in ["MONOPITCH", "GABLE"]:
            pts = np.random.default_rng(2).uniform([-2.7, -2.1], [2.7, 2.1], (2400, 2))
            x, y = pts.T
            z = (
                7
                + 0.16 * y
                + np.where(
                    (abs(x) < 2.1) & (abs(y) < 1.48),
                    1.1 if name == "MONOPITCH" else 1.9 - 0.56 * abs(x),
                    0.0,
                )
            )
            result = model(self.cap, np.c_[pts, z], {})
            self.assertIsInstance(result, dict)
            self.assertEqual(result["evidence"], name)
            patch = replace(self.host, self.cap, result)
            self.assertAlmostEqual(patch["vol"], self.host["vol"], places=4)
            v, f, _, pairs = join([(i["v"], i["f"]) for i in [patch, result]])
            self.assertEqual(pairs, result["nt"])
            self.assertAlmostEqual(
                validate(v, f), patch["vol"] + result["vol"], places=5
            )

    def test_insufficient(self):
        self.assertEqual(model(self.cap, np.empty((0, 3)), {}), "sparse")
        q = np.random.default_rng(8).uniform([-2, -1], [2, 1], (500, 2))
        self.assertEqual(
            model(self.cap, np.c_[q, 7 + 0.16 * q[:, 1]], {}), "no_supported_fit"
        )

    def test_fast_rows(self):
        a = np.random.default_rng(8).integers(-5, 6, (1000, 3))
        for x, y in zip(
            unique_rows(a),
            np.unique(
                a, return_index=True, return_inverse=True, return_counts=True, axis=0
            ),
        ):
            self.assertTrue(np.array_equal(x, y.reshape(x.shape)))

    def test_headers_and_index(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "example"
            with Writer(str(path), shapeType=31) as w:
                w.field("NAME", "C", 20)
                for i in [self.host, self.cap]:
                    put_mesh(w, i["v"], i["f"])
                    w.record(i["kind"])
            vs = np.vstack([self.host["v"], self.cap["v"]])
            for ext in [".shp", ".shx"]:
                with path.with_suffix(ext).open("rb") as stream:
                    stream.seek(68)
                    self.assertEqual(
                        struct.unpack("<dd", stream.read(16)),
                        (vs[:, 2].min(), vs[:, 2].max()),
                    )
            with shapefile.Reader(str(path)) as r:
                for k, it in enumerate([self.host, self.cap]):
                    a, b = decode(r.shape(k))
                    self.assertTrue(np.array_equal(a[b], it["v"][it["f"]]))


if __name__ == "__main__":
    unittest.main()
