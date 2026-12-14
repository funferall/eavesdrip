"""Shared per-building jobs must keep order, surface errors and not change results."""

import multiprocessing as mp
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import share
from test_batch import inventory, digest

BUILD = str(Path(__file__).with_name("build.py"))


def square(x):
    # Uneven durations so jobs finish out of order.
    time.sleep(0.002 * (x % 5))
    if x == 37:
        raise ValueError("bad item 37")
    return x * x


def window(n):
    return list(share.imap(square, range(100 * n, 100 * n + 30)))


def failing():
    return list(share.imap(square, range(30, 45)))


class Share(unittest.TestCase):
    def test_order_and_errors_across_workers(self):
        ctx = mp.get_context("spawn")
        n = 3
        ids = ctx.Queue()
        for i in range(n):
            ids.put(i)
        shared = (ctx.Queue(), [ctx.Queue() for _ in range(n)], ids, ctx.Event())
        with ctx.Pool(n, initializer=share.setup, initargs=shared) as pool:
            windows = [pool.apply_async(window, (k,)) for k in range(1, 5)]
            bad = pool.apply_async(failing)
            helpers = [pool.apply_async(share.serve) for _ in range(n)]
            for k, w in enumerate(windows, 1):
                self.assertEqual(
                    w.get(60), [x * x for x in range(100 * k, 100 * k + 30)]
                )
            with self.assertRaisesRegex(ValueError, "bad item 37"):
                bad.get(60)
            shared[3].set()
            for h in helpers:
                h.get(10)

    def test_worker_count_does_not_change_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "in").mkdir()
            inventory(tmp / "in")
            cache = str(tmp / "cache")
            subprocess.run(
                [sys.executable, BUILD, "stage", str(tmp / "in"), "--cache", cache],
                check=True,
                capture_output=True,
            )
            for n in (1, 3):
                subprocess.run(
                    [
                        sys.executable,
                        BUILD,
                        "run",
                        "--cache",
                        cache,
                        "--out",
                        str(tmp / f"out{n}"),
                        "--workers",
                        str(n),
                        "--halo",
                        "12",
                        "--planes",
                        "--regularize",
                    ],
                    check=True,
                    capture_output=True,
                )
            self.assertEqual(len(list((tmp / "out3").glob("*/summary.json"))), 16)
            self.assertEqual(digest(tmp / "out1"), digest(tmp / "out3"))


if __name__ == "__main__":
    unittest.main()
