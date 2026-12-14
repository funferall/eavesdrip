"""Reproduce the Northampton strip split test, comparing every mesh without tolerance."""

import build
from pathlib import Path
import json, csv, laspy, subprocess, sys, tempfile


def run(path):
    here = Path(__file__).resolve().parent

    def invoke(script, *args):
        subprocess.run(
            [sys.executable, str(here / script), *map(str, args)], check=True
        )

    def meshes(root):
        result = {}
        for file in root.glob("*/meshes.jsonl"):
            for line in file.open():
                row = json.loads(line)
                if row["id"] in result:
                    raise ValueError("duplicate")
                result[row["id"]] = row
        return result

    with tempfile.TemporaryDirectory() as temp:
        d = Path(temp)
        (d / "whole").mkdir()
        (d / "parts").mkdir()
        x = [694500, 695000, 695500, 696000.01]
        for i, (a, b) in enumerate([(x[0], x[-1]), *zip(x, x[1:])]):
            target = (
                (d / "whole" / "strip.laz") if i == 0 else d / "parts" / f"sub{i}.laz"
            )
            with laspy.open(path) as src, laspy.open(
                target, mode="w", header=src.header
            ) as out:
                for q in src.chunk_iterator(1000000):
                    take = (q.x >= a) & (q.x < b) & (q.y >= 4688848) & (q.y < 4689000)
                    if take.any():
                        out.write_points(q[take])
                if src.header.evlrs:
                    out.write_evlrs(src.header.evlrs)
        for name in ["whole", "parts"]:
            invoke(
                "build.py",
                "stage",
                d / name,
                "--cache",
                d / (name + "Cache"),
                "--workers",
                2,
            )
            invoke(
                "build.py",
                "run",
                "--cache",
                d / (name + "Cache"),
                "--out",
                d / (name + "Results"),
                "--workers",
                3,
                "--walls",
                "--regularize",
                "--contacts",
            )
            invoke("verify.py", d / (name + "Results"))
        whole = meshes(d / "wholeResults")
        parts = meshes(d / "partsResults")
        if not whole or whole != parts:
            raise ValueError("failed equality check")
        from compare import hashes, keyed

        for name, reader in [
            ("scenario_meshes.jsonl", hashes),
            ("edges.csv", keyed),
            ("part_meshes.jsonl", hashes),
            ("steps.csv", keyed),
        ]:
            a, b = [reader(d / f, name) for f in ["wholeResults", "partsResults"]]
            if a != b or (not a and name in ("scenario_meshes.jsonl", "edges.csv")):
                raise ValueError("failed comparison " + name)
            print(name, len(a), "identical records")

        def pieces(root):
            out = {}
            for path in root.rglob("volumes.jsonl"):
                for group in map(json.loads, path.open()):
                    key = group["GROUP_KEY"]
                    if key in out:
                        raise ValueError("duplicate parent")
                    out[key] = group
            return out

        A = pieces(d / "wholeResults")
        B = pieces(d / "partsResults")
        if len(A) != len(whole) or A != B:
            raise ValueError("architectural piece mismatch")
        print("identical architectural pieces", sum(g["N_PIECES"] for g in A.values()))
        rows = csv.DictReader((d / "wholeResults" / "strip" / "candidates.csv").open())
        crosses = sum(
            r["id"] in whole
            and any(float(r["xmin"]) < j < float(r["xmax"]) for j in x[1:-1])
            for r in rows
        )
        print(len(whole), "identical meshes,", crosses, "with bounds crossing a cut")
        if crosses < 1:
            raise ValueError("no crossing in fixture")


if __name__ == "__main__":
    run(sys.argv[1])
