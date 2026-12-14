"""Export ridges and valleys from the final linked solids, omitting interior faces."""

from pathlib import Path
from collections import Counter
import argparse, json, shutil
import shapefile
import numpy as np
from planes import groups


def key(t):
    return tuple(sorted(map(tuple, t)))


def run(folder):
    dest = folder / "roof_lines"
    if dest.with_suffix(".shp").exists():
        raise FileExistsError(dest)
    tally = Counter()
    with shapefile.Writer(str(dest), shapeType=shapefile.POLYLINEZ) as w, (
        folder / "volumes.jsonl"
    ).open() as stream:
        for field, n in [
            ("GROUP_KEY", 36),
            ("PARENT_ID", 25),
            ("PIECE_ID", 30),
            ("KIND", 10),
            ("FIT", 16),
        ]:
            w.field(field, "C", n)
        w.field("FOLD_DEG", "N", 14, 5)
        w.field("LENGTH_M", "N", 15, 5)
        for obj in map(json.loads, stream):
            pieces = obj["pieces"]
            # Original and revised caps have a mirrored backing after their roof.
            hidden = set()
            for piece in pieces:
                attrs = piece["attributes"]
                if attrs["KIND"] == "RAISED":
                    n = attrs["ROOF_N"]
                    base = np.array(piece["xyz"])[np.array(piece["faces"][n : 2 * n])]
                    hidden.update(map(key, base))
            for piece in pieces:
                attrs = piece["attributes"]
                v = np.array(piece["xyz"])
                t = np.array(piece["faces"][: attrs["ROOF_N"]])
                if hidden and attrs["KIND"] != "RAISED":
                    t = t[[key(tri) not in hidden for tri in v[t]]]
                if len(t) < 2:
                    continue
                origin = np.r_[np.floor(v[:, :2].min(0)), 0.0]
                _, lines = groups(v - origin, t, min_area=1.0)
                for seg, kind, angle, _, _ in lines:
                    w.linez([(seg + origin).tolist()])
                    w.record(
                        attrs["GROUP_KEY"],
                        attrs["PARENT_ID"],
                        attrs["PIECE_ID"],
                        kind,
                        attrs["EVIDENCE"],
                        angle,
                        np.linalg.norm(seg[1] - seg[0]),
                    )
                    tally[kind] += 1
    for suffix in [".prj", ".cpg"]:
        shutil.copyfile(folder / ("parents" + suffix), dest.with_suffix(suffix))
    print(tally)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
