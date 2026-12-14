"""Join raised_qa.csv into a new copy of the three GIS layers.
Never alters source geometry, attributes or topology."""

import argparse, csv, shutil
from pathlib import Path
from collections import defaultdict, Counter
import shapefile
from reassemble import rebuild


def run(root, out):
    with (root / "raised_qa.csv").open() as f:
        tests = {a["PIECE_ID"]: a for a in csv.DictReader(f)}
    counts = defaultdict(Counter)
    with shapefile.Reader(str(root / "pieces.shp")) as reader:
        for r in reader.iterRecords():
            counts[r.GROUP_KEY][r.KIND] += 1
            if r.KIND == "RAISED":
                t = tests[r.PIECE_ID]
                if t["PARENT_ID"] != r.PARENT_ID:
                    raise ValueError("mismatched raised QA")
                counts[r.GROUP_KEY][t["TEST"]] += 1
    out.mkdir(parents=True, exist_ok=False)
    for layer in ["parents", "pieces", "piece_plans"]:
        for ext in [".cpg", ".shp", ".shx", ".prj"]:
            shutil.copyfile(root / (layer + ext), out / (layer + ext))
        with shapefile.Reader(str(root / (layer + ".shp"))) as src, shapefile.Writer(
            dbf=str(out / (layer + ".dbf"))
        ) as w:
            for spec in src.fields[1:]:
                w.field(*spec)
            if layer == "parents":
                for name in ("N_SECTION", "N_RAISED", "N_REPEAT"):
                    w.field(name, "N", 8)
                w.field("LOD_GOAL", "C", 6)
                w.field("OVERHANG", "C", 12)
            else:
                w.field("RAISE_TEST", "C", 16)
                w.field("RAISE_IOU", "N", 10, 6)
            for r in src.iterRecords():
                if layer == "parents":
                    c = counts[r.GROUP_KEY]
                    w.record(
                        *r, c["SECTION"], c["RAISED"], c["REPEATED"], "2.2", "UNMODELED"
                    )
                else:
                    a = tests.get(r.PIECE_ID)
                    w.record(
                        *r, a["TEST"] if a else "N/A", float(a["IOU"]) if a else None
                    )
    for f in root.glob("joins.*"):
        shutil.copyfile(f, out / f.name)
    print(rebuild(out / "pieces.shp"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.folder, args.out)
