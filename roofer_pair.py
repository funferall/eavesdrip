"""Run two native Roofer candidates, optionally sharing a temporary LAS on local storage."""

import argparse, json, shutil, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import laspy
import numpy as np
from roofer_trial import native


def expand(src, dest):
    with laspy.open(src) as reader:
        h = reader.header
        if h.point_format.id in (4, 5, 9, 10) or any(
            v.user_id.lower() == "copc" for v in h.vlrs
        ):
            raise ValueError("Waveform and COPC files require the direct path")
        if (
            shutil.disk_usage(dest.parent).free
            < h.point_count * h.point_format.size + 64 * 1024**2
        ):
            raise ValueError("Insufficient temporary storage for LAS")
        with laspy.open(dest, mode="w", header=h) as writer:
            for points in reader.chunk_iterator(1000000):
                writer.write_points(points)
            if h.evlrs:
                writer.write_evlrs(h.evlrs)
        with laspy.open(dest) as check:
            b = check.header
            if (
                h.point_count != b.point_count
                or h.point_format != b.point_format
                or h.parse_crs() != b.parse_crs()
                or any(
                    not np.array_equal(getattr(h, k), getattr(b, k))
                    for k in ["scales", "offsets", "mins", "maxs"]
                )
            ):
                raise ValueError("LAS header did not round-trip")
    return dest


def pair(root, exe, cloud, out, jobs=4, cache_las=False, serial=False, scratch=None):
    if jobs < 1 or not cloud:
        raise ValueError("Supply positive jobs and input clouds")
    files = [p.resolve(strict=True) for p in cloud]
    if len(set(files)) != len(files):
        raise ValueError("duplicate input path")
    out.mkdir(exist_ok=False, parents=True)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=scratch or out) as tmp:
        inputs = [
            (
                expand(p, Path(tmp) / f"{i:05d}.las")
                if cache_las and p.suffix.lower() == ".laz"
                else p
            )
            for i, p in enumerate(files)
        ]
        prep = time.perf_counter() - start

        def run(name):
            native(
                SimpleNamespace(
                    root=root,
                    exe=exe,
                    cloud=inputs,
                    out=out / name,
                    jobs=jobs,
                    retry=True,
                    precise=True,
                    keep_outline=True,
                )
            )
            if not any((out / name).rglob("*.city.jsonl")):
                raise ValueError("missing Roofer output")

        with ThreadPoolExecutor(1 if serial else 2) as pool:
            list(pool.map(run, ["first", "second"]))
    stats = dict(
        sources=list(map(str, files)),
        cache_las=cache_las,
        serial=serial,
        jobs_per_run=jobs,
        prepare_s=prep,
        elapsed_s=time.perf_counter() - start,
    )
    (out / "pair.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "exe", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("cloud", nargs="+", type=Path)
    p.add_argument("--jobs", type=int, default=4, help="CPU jobs per native process")
    p.add_argument(
        "--serial", action="store_true", help="Run one native process at a time"
    )
    p.add_argument(
        "--cache-las",
        action="store_true",
        help="Decode regular LAZ once. Needs local space for uncompressed points.",
    )
    p.add_argument(
        "--scratch", type=Path, help="Existing directory for temporary files"
    )
    print(pair(**vars(p.parse_args())))
