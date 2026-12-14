"""Time one cached owner with regularization. Preserve all outputs and flag device differences."""

import argparse, csv, json, statistics, subprocess, sys, time
from pathlib import Path


def records(root):
    data = {}
    for p in root.glob("*/architecture/parents.csv"):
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
    p.add_argument("--gpus", nargs="+", type=int)
    a = p.parse_args()
    if a.repeat < 1:
        p.error("repeat must be positive")
    a.out.mkdir(parents=True, exist_ok=False)
    jobs = [("cpu", ["--workers", str(a.workers)])]
    if a.gpus:
        jobs.append(("gpu", ["--gpus", *map(str, a.gpus)]))
    results = []
    ref = None
    for index in range(a.repeat):
        for device, options in jobs[:: (-1 if index % 2 else 1)]:
            target = a.out / (device + "-" + str(index + 1))
            cmd = [
                sys.executable,
                str(Path(__file__).with_name("build.py")),
                "run",
                "--cache",
                str(a.cache),
                "--tiles",
                a.owner,
                "--out",
                str(target),
                "--grid",
                str(a.grid),
                "--halo",
                str(a.halo),
                (
                    "--smooth"
                    if a.smooth
                    else "--arrange" if a.arrange else "--regularize"
                ),
                "--planes",
                *options,
            ]
            t = time.perf_counter()
            subprocess.run(cmd, check=True)
            elapsed = time.perf_counter() - t
            data = records(target)
            if ref is None:
                ref = data
            common = ref.keys() & data.keys()
            delta = [
                abs(float(data[k]["TOTAL_M3"]) / float(ref[k]["TOTAL_M3"]) - 1) * 100
                for k in common
            ]
            rows = dict(
                device=device,
                run=index + 1,
                seconds=elapsed,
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
                runs=results,
                median_seconds={
                    k: statistics.median(
                        r["seconds"] for r in results if r["device"] == k
                    )
                    for k in sorted(set(r["device"] for r in results))
                },
            )
            (a.out / "benchmark.json").write_text(json.dumps(report, indent=2))
            print(rows, flush=True)
    print(report["median_seconds"])


if __name__ == "__main__":
    main()
