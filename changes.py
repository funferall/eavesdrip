"""Write a polygon index of accepted edits with the audit results for map review."""

import argparse, csv, shutil
from pathlib import Path
import shapefile


def run(folder, arrange=False):
    dest = folder / ("arranged" if arrange else "changes")
    if dest.with_suffix(".shp").exists():
        raise FileExistsError(dest)

    def edits(name, key):
        with (folder / name).open() as fh:
            return {
                r[key]: r for r in csv.DictReader(fh) if r.get("decision") == "accepted"
            }

    main = edits("roof_qa.csv", "PARENT_ID")
    caps = edits("features_qa.csv", "PIECE_ID")
    if arrange:
        main = edits("arrangement_qa.csv", "PARENT_ID")
        caps = {}
        for row in main.values():
            row["form"] = row["strategy"].upper()
    with shapefile.Reader(str(folder / "piece_plans")) as src, shapefile.Writer(
        str(dest), shapeType=5
    ) as w:
        for k, n in [
            ("GROUP_KEY", 36),
            ("PARENT_ID", 25),
            ("PIECE_ID", 30),
            ("HOST_ID", 30),
            ("FORM", 12),
            ("AUDIT", 10),
        ]:
            w.field(k, "C", n)
        for k in ("N_PTS", "TRI_OLD", "TRI_NEW"):
            w.field(k, "N", 10)
        for k in ("BEFORE_CM", "AFTER_CM", "GAIN_CM", "DELTA_M3"):
            w.field(k, "N", 18, 6)
        for item in src.iterShapeRecords():
            a = item.record
            row = caps.get(a.PIECE_ID) if a.KIND == "RAISED" else main.get(a.PARENT_ID)
            if not row:
                continue
            old, new = (float(row["audit_" + k]) * 100 for k in ["old", "new"])
            w.shape(item.shape)
            w.record(
                a.GROUP_KEY,
                a.PARENT_ID,
                a.PIECE_ID,
                a.HOST_ID,
                row.get("form", "MAIN"),
                "WORSE" if new > old else ("BETTER" if new < old else "EQUAL"),
                int(row["audit"]),
                int(row["old_n"]),
                int(row["new_n"]),
                old,
                new,
                old - new,
                float(row["delta_m3"]),
            )
    for ext in (".prj", ".cpg"):
        shutil.copyfile(folder / ("piece_plans" + ext), dest.with_suffix(ext))
    with shapefile.Reader(str(dest)) as q:
        if len(q) != len(main) + len(caps):
            raise ValueError("unmatched edit")
        print(len(q), "edits indexed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--arrange", action="store_true")
    run(**vars(p.parse_args()))
