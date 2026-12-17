"""Time one cached owner with regularization. Preserve all outputs and flag device differences."""

import argparse, csv, hashlib, json, statistics, subprocess, sys, time
from pathlib import Path


def signatures(root):
    """Compare the primary candidates and meshes as well as final linked geometry."""
    result = {}
    for name in ("candidates.csv", "meshes.jsonl", "volumes.jsonl"):
        for path in sorted(root.rglob(name)):
            with path.open("rb") as stream:
                result[path.relative_to(root).as_posix()] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return result


def records(root, city=False):
    data = {}
    for p in root.glob("smooth7/parents.csv" if city else "*/architecture/parents.csv"):
        with p.open() as stream:
            for r in csv.DictReader(stream):
                key = r["GROUP_KEY"]
                if key in data:
                    raise ValueError("duplicate parent " + key)
                data[key] = r
    if not data:
        raise ValueError("Empty benchmark. Select an owner containing buildings.")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("owner", help="tile stem")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--grid", type=int, default=2)
    p.add_argument("--halo", type=int, default=250)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--smooth", action="store_true")
    p.add_argument("--arrange", action="store_true")
    p.add_argument(
        "--city", action="store_true",
        help="Time contacts and consolidated smooth volumes as in city/run_city.py (before Roofer)",
    )
    p.add_argument("--gpus", nargs="+", type=int)
    a = p.parse_args()
    if a.city and (a.arrange or a.smooth):
        p.error("--city already includes consolidated smoothing")
    if a.workers < 1 or (a.gpus and a.workers < len(a.gpus)):
        p.error("specify at least one worker per device for an equal comparison")
    if a.gpus and (len(a.gpus) != len(set(a.gpus)) or min(a.gpus) < 0):
        p.error("GPU IDs must be distinct and nonnegative")
    if a.repeat < 1:
        p.error("repeat must be positive")
    a.out.mkdir(parents=True, exist_ok=False)
    mode = "--smooth" if a.smooth else "--arrange" if a.arrange else "--regularize"
    flags = ["--contacts"] if a.city else [mode, "--planes"]
    jobs = [("cpu", [])]
    if a.gpus:
        jobs.append(("gpu", ["--gpus", *map(str, a.gpus)]))
    results = []
    ref = None
    for index in range(a.repeat):
        for device, options in jobs[:: (-1 if index % 2 else 1)]:
            target = a.out / (device + "-" + str(index + 1))
            pilot = target / "pilot7" if a.city else target
            cmd = [
                sys.executable,
                str(Path(__file__).with_name("build.py")),
                "run",
                "--cache",
                str(a.cache),
                "--tiles",
                a.owner,
                "--out",
                str(pilot),
                "--grid",
                str(a.grid),
                "--halo",
                str(a.halo),
                "--workers",
                str(a.workers),
                *flags,
                *options,
            ]
            t = time.perf_counter()
            subprocess.run(cmd, check=True)
            build_seconds = time.perf_counter() - t
            if a.city:
                subprocess.run([
                    sys.executable, str(Path(__file__).with_name("volumes.py")),
                    str(pilot), "--cache", str(a.cache), "--out", str(target / "smooth7"),
                    "--smooth", "--workers", str(a.workers),
                ], check=True)
            elapsed = time.perf_counter() - t
            data = records(target, a.city)
            hashes = signatures(target)
            if ref is None:
                ref = data
                reference_files = hashes
            common = ref.keys() & data.keys()
            delta = [
                abs(float(data[k]["TOTAL_M3"]) / float(ref[k]["TOTAL_M3"]) - 1) * 100
                for k in common
            ]
            rows = dict(
                device=device,
                run=index + 1,
                seconds=elapsed,
                build_seconds=build_seconds,
                different_files=sorted(
                    key for key in hashes.keys() | reference_files.keys()
                    if hashes.get(key) != reference_files.get(key)
                ),
                parents=len(data),
                missing=sorted(ref.keys() - data.keys()),
                extra=sorted(data.keys() - ref.keys()),
                different_hashes=sum(
                    ref[k]["SHELL_HASH"] != data[k]["SHELL_HASH"] for k in common
                ),
                changed_piece_counts=sum(
                    ref[k]["N_PIECES"] != data[k]["N_PIECES"] for k in common
                ),
                changed_status=sum(
                    ref[k]["STATUS"] != data[k]["STATUS"] for k in common
                ),
                max_volume_difference_pct=max(delta, default=None),
            )
            results.append(rows)
            report = dict(
                reference="cpu-1",
                workers=a.workers,
                gpus=a.gpus,
                mode="city" if a.city else mode[2:],
                owner=a.owner,
                grid=a.grid,
                halo=a.halo,
                runs=results,
                median_seconds={
                    k: statistics.median(
                        r["seconds"] for r in results if r["device"] == k
                    )
                    for k in sorted(set(r["device"] for r in results))
                },
            )
            if a.gpus and len(results) == 2 * a.repeat:
                medians = report["median_seconds"]
                report["cpu_over_gpu"] = medians["cpu"] / medians["gpu"]
                report["outputs_match"] = all(
                    not (r["different_files"] or r["missing"] or r["extra"]
                         or r["different_hashes"] or r["changed_piece_counts"]
                         or r["changed_status"] or r["max_volume_difference_pct"])
                    for r in results
                )
            (a.out / "benchmark.json").write_text(json.dumps(report, indent=2))
            print(rows, flush=True)
    print(report["median_seconds"])
    if a.gpus:
        print(f"CPU / GPU time = {report['cpu_over_gpu']:.3f}x")
        if not report["outputs_match"]:
            raise SystemExit("Outputs differ. Inspect benchmark.json before using GPU results.")


if __name__ == "__main__":
    main()
