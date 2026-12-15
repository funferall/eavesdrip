"""Round-trip a small solid at a real UTM offset and a synthetic LAZ."""

from pathlib import Path
import tempfile, unittest, json
import laspy, numpy as np, shapefile
from export_open import models, check_model, dump
from fast import Writer, put_mesh
from reassemble import join
from roofer_pair import expand, pair
from roofer_score import parse
from test_roofer import block


class Delivery(unittest.TestCase):
    def test_city(self):
        obj, v = block()
        f = parse(obj, v)[0]
        v += np.array([695000.0000001, 4687500.1234567, 39.2])
        digest = join([(v, f)])[2]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            parents = {}
            for layer in ("parents", "pieces"):
                with Writer(
                    str(d / (layer + ".shp")), shapeType=shapefile.MULTIPATCH
                ) as w:
                    for name in (
                        "PARENT_ID",
                        "PIECE_ID",
                        "HOST_ID",
                        "GROUP_KEY",
                        "SHELL_HASH",
                    ):
                        w.field(name, "C", 35)
                    w.field("N_PIECES", "N", 6)
                    w.field("VOL_M3", "N", 20, 7)
                    put_mesh(w, v, f)
                    w.record("building", "part", "", "group", digest, 1, 80.0)
                out = d / (layer + ".city.json")
                doc = models(d, layer, parents, 6347)
                out.write_text(dump(doc))
                result = check_model(out, parents, layer == "pieces")
                self.assertEqual(result["matched_parent_hashes"], 1)
                self.assertEqual(result["solids"], 1)
                if layer == "pieces":
                    doc["CityObjects"]["part"]["attributes"]["HOST_ID"] = "missing"
                    out.write_text(dump(doc))
                    with self.assertRaisesRegex(ValueError, "host"):
                        check_model(out, parents, True)
                else:
                    doc["vertices"][0][2] += 1
                    out.write_text(dump(doc))
                    with self.assertRaises(ValueError):
                        check_model(out, parents, False)

    def test_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            q = laspy.LasData(laspy.LasHeader(point_format=6, version="1.4"))
            q.X = np.arange(20, dtype=np.int32)
            q.classification = np.array([2, 6] * 10)
            q.point_source_id = np.arange(20, dtype=np.uint16)
            q.withheld[2] = 1
            q.write(d / "a.laz")
            b = laspy.read(expand(d / "a.laz", d / "b.las"))
            self.assertEqual(q.points.array.tobytes(), b.points.array.tobytes())
            with self.assertRaisesRegex(ValueError, "duplicate"):
                pair(d, d, [d / "a.laz"] * 2, d / "out")


if __name__ == "__main__":
    unittest.main()
