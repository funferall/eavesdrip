"""Batch scheduling must not change results. Synthetic 4 x 4 inventory, a few seconds."""

import hashlib
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import laspy
import numpy as np
from pyproj import CRS

from test_pipeline import scene


def inventory(folder):
    kinds = ["gable", "hip", "plane", "court"]
    for i in range(4):
        for j in range(4):
            q = scene(kinds[(i + j) % 4], rotate=0.2 * i + 0.1 * j)
            q = q[(abs(q[:, 0]) < 25) & (abs(q[:, 1]) < 25)]
            hdr = laspy.LasHeader(point_format=6, version="1.4")
            hdr.add_crs(CRS.from_epsg(6347))
            hdr.offsets = [695000, 4688000, 0]
            hdr.scales = [0.001, 0.001, 0.001]
            d = laspy.LasData(hdr)
            d.x = q[:, 0] + 695025 + 50 * i
            d.y = q[:, 1] + 4688025 + 50 * j
            d.z = q[:, 2]
            d.classification = q[:, 3].astype("u1")
            d.point_source_id = np.full(len(q), 7 + i, "u2")
            d.write(folder / f"T{i}{j}.laz")


def digest(root):
    h = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name not in ("batch.json", "summary.json", "audit.json"):
            h[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return h


class Batch(unittest.TestCase):
    def test_cache_budget_does_not_change_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "in").mkdir()
            inventory(tmp / "in")
            logs = {}
            for cap in (9, 32):
                out = tmp / f"out{cap}"
                cmd = [
                    sys.executable,
                    str(Path(__file__).with_name("batch.py")),
                    str(tmp / "in"),
                    "--scratch",
                    str(tmp / f"scratch{cap}"),
                    "--out",
                    str(out),
                    "--workers",
                    "2",
                    "--stage-workers",
                    "1",
                    "--halo",
                    "12",
                    "--cache-tiles",
                    str(cap),
                    "--contacts",
                ]
                logs[cap] = subprocess.run(
                    cmd, check=True, capture_output=True, text=True
                ).stdout
                self.assertEqual(len(list(out.glob("*/summary.json"))), 16)
                self.assertEqual(list((tmp / f"scratch{cap}").iterdir()), [])
            # stage_one reports "<stem> {'<class>': <count>, ...}" per decode.
            staged = {
                cap: len(re.findall(r"^T\d\d \{'\d+': ", log, re.M))
                for cap, log in logs.items()
            }
            # The small budget forces tiles out and back in. Results stay identical.
            self.assertEqual(staged[32], 16)
            self.assertGreater(staged[9], 16)
            self.assertEqual(digest(tmp / "out9"), digest(tmp / "out32"))
            # A repeated command resumes and finds nothing left to do.
            again = subprocess.run(
                cmd, check=True, capture_output=True, text=True
            ).stdout
            self.assertIn("0 owners remaining", again)


if __name__ == "__main__":
    unittest.main()
