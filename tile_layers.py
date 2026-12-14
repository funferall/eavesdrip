"""Combine the shapefiles of a small group of ownership windows for GIS review.
Use for one metric tile with --grid, not for the statewide inventory."""

import argparse, json, csv, shapefile, shutil
from pathlib import Path
import numpy as np


def combine(root, out):
    folders = sorted(f.parent for f in root.rglob("summary.json"))
    metadata = [json.loads((d / "summary.json").read_text()) for d in folders]
    if not folders or len({r["owner"]["epsg"] for r in metadata}) != 1:
        raise ValueError("Supply one tile in a common CRS")
    tests = {
        r["id"]: r
        for f in root.glob("step_holdout.csv")
        for r in csv.DictReader(f.open())
    }
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for layer in [
        "solids",
        "outlines",
        "planes/roof_planes",
        "planes/creases",
        "contacts/steps",
        "contacts/part_solids",
        "contacts/part_outlines",
    ]:
        paths = [
            f / (layer + ".shp") for f in folders if (f / (layer + ".shp")).exists()
        ]
        if not paths:
            continue
        if sum(f.stat().st_size for f in paths) > 1900000000:
            raise ValueError("Use a smaller group")
        name = paths[0].stem
        dest = out / name
        audit = name in ["steps", "part_outlines", "part_solids"]
        seen = set()
        with shapefile.Reader(str(paths[0])) as src, shapefile.Writer(
            str(dest), shapeType=src.shapeType
        ) as w:
            for fld in src.fields[1:]:
                w.field(*fld)
            if audit:
                w.field("PARENT_ID", "C", 35)
                w.field("MASK_TEST", "C", 18)
                for field in ["ONE_MAE_M", "TWO_MAE_M", "SHIFT_M"]:
                    w.field(field, "N", 14, 5)
            for f in paths:
                with shapefile.Reader(str(f)) as reader:
                    if reader.fields != src.fields:
                        raise ValueError("inconsistent fields")
                    for rec in reader.iterShapeRecords():
                        uid = rec.record.BID
                        if name not in ("creases", "roof_planes") and uid in seen:
                            raise ValueError("duplicate " + uid)
                        seen.add(uid)
                        w.shape(rec.shape)
                        attrs = list(rec.record)
                        if audit:
                            parent = uid if name == "steps" else uid.rsplit("_", 1)[0]
                            t = tests.get(parent, {})
                            label = t.get("status", "UNTESTED")
                            if label == "OK":
                                label = (
                                    "LOWER_ERROR"
                                    if float(t["change_m"]) < 0
                                    else "HIGHER_ERROR"
                                )
                            attrs.extend(
                                [
                                    parent,
                                    label,
                                    *[
                                        float(t[k]) if t.get(k) else None
                                        for k in [
                                            "single_mae",
                                            "split_mae",
                                            "hausdorff_m",
                                        ]
                                    ],
                                ]
                            )
                        w.record(*attrs)
        for ext in [".prj", ".cpg"]:
            shutil.copyfile(paths[0].with_suffix(ext), dest.with_suffix(ext))
        with shapefile.Reader(str(dest)) as reader:
            summary[name] = len(reader)
            if len(reader) != sum(count(p) for p in paths):
                raise ValueError("length mismatch")
            if name in ("roof_planes", "creases"):
                for feature in reader.iterShapeRecords():
                    assert (
                        len(feature.shape.z) == len(feature.shape.points)
                        and np.isfinite(feature.shape.z).all()
                    )
    print(summary)
    if "solids" in summary:
        import verify

        # Verify the merged multipatches against their attribute volumes.
        verify.audit(out, set(), count_override=summary["solids"])
        if "part_solids" in summary:
            with (out / "parts.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["id", "volume_m3", "parent", "mask_test"])
                with shapefile.Reader(str(out / "part_solids")) as src:
                    for r in src.iterRecords():
                        writer.writerow([r.BID, r.VOL_M3, r.PARENT_ID, r.MASK_TEST])
            verify.audit(out, set(), parts=True)
    (out / "counts.json").write_text(json.dumps(summary, indent=2))


def count(p):
    with shapefile.Reader(str(p)) as reader:
        return len(reader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    combine(args.folder, args.out)
