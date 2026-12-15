"""Finish an owner batch from two retained Roofer runs, with optional byte checks."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def fingerprints(root, folders):
    result = {}
    for name in folders:
        folder = root / name
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                with p.open("rb") as fp:
                    result[p.relative_to(root).as_posix()] = hashlib.file_digest(
                        fp, "sha256"
                    ).hexdigest()
    return result


def finish(
    cache,
    root,
    eaves,
    first,
    second,
    out,
    bounds,
    workers,
    reference=None,
    policy="roofer-first",
):
    if workers < 1:
        raise ValueError("workers must be positive")
    if first.samefile(second):
        raise ValueError("Supply two distinct native runs")
    out.mkdir(parents=True, exist_ok=False)
    jobs = [
        ("roofer_score", root, cache, eaves, first, out / "scores"),
        (
            "roofer_hybrid",
            root,
            eaves,
            first,
            out / "scores",
            out / "hybrid",
            "--repeat",
            second,
            "--policy",
            policy,
        ),
        (
            "hybrid_gis",
            cache,
            root,
            eaves,
            out / "hybrid",
            out / "scores",
            out / "buildings",
            *bounds,
            "--keep-parts",
            "--grids-out",
            out / "grids",
        ),
    ]
    timings = {}
    for name, *args in jobs:
        start = time.perf_counter()
        # Each stage releases its point maps before the next opens them.
        cmd = [
            sys.executable,
            str(Path(__file__).with_name(name + ".py")),
            *map(str, args),
            "--workers",
            str(workers),
        ]
        subprocess.run(cmd, check=True)
        timings[name] = time.perf_counter() - start
    folders = ["scores", "hybrid", "buildings", "grids"]
    hashes = fingerprints(out, folders)
    report = dict(
        workers=workers,
        policy=policy,
        stage_seconds=timings,
        seconds=sum(timings.values()),
        sha256=hashes,
    )
    if reference:
        old = fingerprints(reference, folders)
        report["differences"] = sorted(
            k for k in old.keys() | hashes.keys() if old.get(k) != hashes.get(k)
        )
    (out / "performance.json").write_text(json.dumps(report, indent=2))
    if report.get("differences"):
        raise ValueError(
            "Files differ from reference: " + ", ".join(report["differences"])
        )
    print(f"Completed {len(hashes)} files in {report['seconds']:.2f} s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["cache", "root", "eaves", "first", "second", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("bounds", type=float, nargs=4)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--reference",
        type=Path,
        help="Compare all output bytes against matching stage folders",
    )
    p.add_argument(
        "--policy", choices=["strict", "roofer-first"], default="roofer-first"
    )
    finish(**vars(p.parse_args()))
