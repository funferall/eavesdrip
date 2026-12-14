"""Create a fresh ArcGIS Pro file geodatabase with explicit group relationships.
Run using ArcGIS Pro's propy.bat. The input shapefiles stay unchanged."""

from pathlib import Path
from collections import Counter
import argparse


def run(folder, gdb):
    import arcpy

    if gdb.suffix.lower() != ".gdb" or gdb.exists() or arcpy.Exists(str(gdb)):
        raise ValueError("Choose a new .gdb path in an existing directory")
    for name in ("parents", "pieces", "piece_plans"):
        if not (folder / (name + ".shp")).is_file():
            raise FileNotFoundError(name)
    arcpy.management.CreateFileGDB(str(gdb.parent), gdb.name)
    for name in ("parents", "pieces", "piece_plans", "joins"):
        path = folder / (name + ".shp")
        if not path.is_file():
            continue
        src = str(path)
        dst = str(gdb / name)
        arcpy.management.CopyFeatures(src, dst)
        if int(arcpy.management.GetCount(src)[0]) != int(
            arcpy.management.GetCount(dst)[0]
        ):
            raise ValueError("count mismatch " + name)
        arcpy.management.AddIndex(dst, "GROUP_KEY", "ix_" + name + "_group")
        if name in ("pieces", "piece_plans"):
            arcpy.management.AddIndex(dst, "PIECE_ID", "ix_" + name + "_piece")
    parents = str(gdb / "parents")
    pieces = str(gdb / "pieces")
    plans = str(gdb / "piece_plans")
    with arcpy.da.SearchCursor(parents, ["GROUP_KEY", "N_PIECES"]) as rows:
        counts = dict(rows)
    if len(counts) != int(arcpy.management.GetCount(parents)[0]):
        raise ValueError("duplicate parent")
    with arcpy.da.SearchCursor(pieces, ["GROUP_KEY", "PIECE_ID", "HOST_ID"]) as rows:
        records = list(rows)
    if Counter(k for k, i, h in records) != counts:
        raise ValueError("group count mismatch")
    keys = {i: k for k, i, h in records}
    if len(keys) != len(records) or any(
        h and h.strip() and keys.get(h) != k for k, i, h in records
    ):
        raise ValueError("broken part links")
    with arcpy.da.SearchCursor(plans, ["PIECE_ID", "GROUP_KEY"]) as rows:
        if dict(rows) != keys:
            raise ValueError("piece and plan keys differ")
    arcpy.management.CreateRelationshipClass(
        parents,
        pieces,
        str(gdb / "ParentPieces"),
        "SIMPLE",
        "Architectural pieces",
        "Whole structure",
        "NONE",
        "ONE_TO_MANY",
        "NONE",
        "GROUP_KEY",
        "GROUP_KEY",
    )
    arcpy.management.CreateRelationshipClass(
        pieces,
        plans,
        str(gdb / "PiecePlans"),
        "SIMPLE",
        "Plan projection",
        "Volume",
        "NONE",
        "ONE_TO_ONE",
        "NONE",
        "PIECE_ID",
        "PIECE_ID",
    )
    print(len(counts), "parents and", len(records), "related pieces in", gdb)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("new_gdb", type=Path)
    a = parser.parse_args()
    run(a.folder, a.new_gdb)
