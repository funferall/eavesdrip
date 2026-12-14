"""Optional ArcGIS Pro Python follow-up, requiring 3D Analyst. Uses a new output feature class."""

import sys, arcpy
from collections import Counter

src, dst = sys.argv[1:]
if arcpy.Exists(dst):
    raise FileExistsError(dst)
if arcpy.CheckExtension("3D") != "Available":
    raise RuntimeError("3D Analyst license required")
arcpy.CheckOutExtension("3D")
try:
    arcpy.management.CopyFeatures(src, dst)
    if arcpy.Describe(dst).shapeType.lower() != "multipatch":
        raise TypeError("Expected multipatch")
    arcpy.ddd.IsClosed3D(dst)
    with arcpy.da.SearchCursor(dst, ["IsClosed"]) as rows:
        print("IsClosed values", Counter(r[0] for r in rows))
finally:
    arcpy.CheckInExtension("3D")
