"""Device routing, GPU vote fallback, benchmark comparisons and optional CUDA test."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import build
import numpy as np
import benchmark
import gpu_score
import roofs


def inputs(n=1025, m=129):
    rng = np.random.default_rng(20)
    xy = rng.uniform(-30, 30, (n, 2))
    A = roofs.design(xy)
    planes = rng.uniform(-1, 1, (m, 3))
    planes[:, 2] += 90
    z = A @ planes[3] + rng.normal(0, 0.05, n)
    return A, z, planes


class DeviceTests(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(build.device_plan(None, 3), [])
        self.assertEqual(build.device_plan([0], 2), [0, 0])
        self.assertEqual(build.device_plan([2, 0], 1), [2, 0])
        self.assertEqual(build.device_plan([2, 0], 5), [2, 0, 2, 0, 2])
        for devices, n in [([1, 1], 2), ([-1], 1), (None, 0)]:
            with self.assertRaises(ValueError):
                build.device_plan(devices, n)

    def test_small_cpu_and_close_votes(self):
        with patch("gpu_score.votes") as votes:
            self.assertEqual(roofs.score(*inputs(80), object()), 3)
            votes.assert_not_called()
            scores = np.zeros(129, np.float32)
            scores[:2] = [100, 99.99]
            votes.return_value = scores
            self.assertEqual(roofs.score(*inputs(), object()), 3)
            votes.assert_called_once()
            scores[0] = 200
            self.assertEqual(roofs.score(*inputs(), object()), 0)
            votes.side_effect = MemoryError("device")
            with self.assertRaises(MemoryError):
                roofs.score(*inputs(), object())

    def test_packed_kernel_inputs(self):
        A, z, planes = inputs(777)
        z = np.column_stack((A, z))[:, 3]

        class Output(np.ndarray):
            def get(self):
                return np.asarray(self)

        class Device:
            float32 = np.float32
            asarray = np.asarray

            @staticmethod
            def empty(*args, **kwargs):
                return np.empty(*args, **kwargs).view(Output)

        def launch(grid, block, args):
            buf, n, scores = args
            self.assertEqual((grid, block), ((len(planes),), (256,)))
            self.assertIsInstance(n, np.int32)
            self.assertTrue(buf.flags.c_contiguous)
            self.assertEqual(buf.dtype, np.float32)
            xyz = buf[: 3 * n].reshape(3, n).T
            coeffs = buf[3 * n :].reshape(len(planes), 3)
            np.testing.assert_array_equal(xyz, np.c_[A[:, :2], z].astype("f4"))
            np.testing.assert_array_equal(coeffs, planes.astype("f4"))
            scores[:] = np.arange(len(planes))

        with patch("gpu_score.kernel", return_value=launch):
            self.assertEqual(gpu_score.winner(A, z, planes, Device), len(planes) - 1)

    def test_cuda_votes(self):
        try:
            import cupy as cp
        except ImportError:
            self.skipTest("CuPy unavailable")
        if not cp.cuda.runtime.getDeviceCount():
            self.skipTest("CUDA device unavailable")
        for n in (17, 256, 4097, 16000):
            A, z, planes = inputs(n)
            # Include non-contiguous inputs from point tables like q[:, 2].
            z = np.column_stack((A, z))[:, 3]
            scores = gpu_score.votes(A, z, planes, cp)
            diff = np.abs(A @ planes.T - z[:, None])
            ref = np.maximum(0, 1 - diff / 0.24).sum(0)
            np.testing.assert_allclose(scores, ref, atol=0.00005*n)
            self.assertEqual(int(scores.argmax()), roofs.score(A, z, planes, np))


class BenchmarkTests(unittest.TestCase):
    def test_equal_workers_and_geometry_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "timings"
            args = ["benchmark.py", "cache", "test", str(out), "--city",
                    "--workers", "2", "--gpus", "0", "--repeat", "2"]

            def fake_run(cmd, check):
                self.assertEqual(cmd[cmd.index("--workers") + 1], "2")
                path = Path(cmd[cmd.index("--out") + 1])
                path.mkdir(parents=True)
                if path.name == "pilot7":
                    self.assertIn("--contacts", cmd)
                    self.assertNotIn("--smooth", cmd)
                    data = "changed" if path.parent.name == "gpu-1" else "same"
                    (path / "meshes.jsonl").write_text(data)
                else:
                    self.assertIn("--smooth", cmd)
                    self.assertNotIn("--gpus", cmd)
                    (path / "parents.csv").write_text(
                        "GROUP_KEY,SHELL_HASH,N_PIECES,STATUS,TOTAL_M3\na,b,1,OK,100\n"
                    )

            with patch.object(sys, "argv", args), patch("benchmark.subprocess.run", fake_run):
                with self.assertRaisesRegex(SystemExit, "Outputs differ"):
                    benchmark.main()
            report = json.loads((out / "benchmark.json").read_text())
            self.assertFalse(report["outputs_match"])
            self.assertGreater(report["cpu_over_gpu"], 0)
            self.assertEqual([r["device"] for r in report["runs"]], ["cpu", "gpu", "gpu", "cpu"])
            self.assertEqual(report["runs"][1]["different_files"], ["pilot7/meshes.jsonl"])


if __name__ == "__main__":
    unittest.main()
