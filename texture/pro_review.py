"""Optional desktop review using ArcGIS Pro's Python. The input project is never saved."""

import argparse
import gzip
import json
import math
from pathlib import Path
from zipfile import ZipFile


def camera_positions(package):
    """Frame a compact site in WGS84 with one oblique overview and one detail."""
    with ZipFile(package) as archive:
        layer = json.loads(gzip.decompress(archive.read("3dSceneLayer.json.gz")))
        if layer["spatialReference"]["wkid"] != 4326 or layer["layerType"] != "3DObject":
            raise ValueError("Expected the geographic 3D Object export")
        west, south, east, north = layer["store"]["extent"][:4]
        nodes = []
        for path in archive.namelist():
            if path.startswith("nodepages/") and path.endswith(".json.gz"):
                page = json.loads(gzip.decompress(archive.read(path)))
                nodes.extend(n for n in page["nodes"] if "mesh" in n and not n.get("children"))
    lon, lat = (west + east) / 2, (south + north) / 2
    width = (east - west) * 111320 * math.cos(math.radians(lat))
    span = max(width, (north - south) * 111132)
    if not 0 < span < 50000 or not nodes:
        raise ValueError("Expected a populated tile-scale scene")
    # Look north from the south. Choose the detail cell with the highest top.
    box = max((n["obb"] for n in nodes), key=lambda b: b["center"][2] + b["halfSize"][2])
    x, y, z = box["center"]
    radius = max(100, math.hypot(*box["halfSize"][:2]))
    return {
        "overview": (lon, lat - span / 111132, span * 1.8 + z, -61.0),
        "detail": (x, y - 1.8 * radius / 111132, z + 0.9 * radius, -26.565),
    }


def review(project_path, package, gdb, out):
    import arcpy

    buildings = str(gdb.resolve() / "Buildings")
    desc = arcpy.Describe(buildings)
    if desc.shapeType.lower() != "multipatch" or not desc.hasZ:
        raise ValueError("Expected a Z-enabled Buildings multipatch class")
    count = int(arcpy.management.GetCount(buildings)[0])
    with arcpy.da.SearchCursor(buildings, ["PARENT_ID", "SHAPE@"]) as cursor:
        ids = set()
        for uid, shape in cursor:
            if not uid or uid in ids or shape is None or not shape.pointCount:
                raise ValueError(f"Invalid parent {uid}")
            ids.add(uid)
    if not count or count != len(ids):
        raise ValueError("Unexpected feature count")

    cameras = camera_positions(package)
    project = arcpy.mp.ArcGISProject(str(project_path.resolve()))
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "pro_version": arcpy.GetInstallInfo()["Version"],
        "parents": count,
        "reference": desc.spatialReference.name,
        "exports": [],
    }
    rect = arcpy.Polygon(arcpy.Array([
        arcpy.Point(x, y) for x, y in [(0, 0), (0, 6), (10, 6), (10, 0), (0, 0)]
    ]))
    for name, src in [("I3S", str(package.resolve())), ("Multipatch", buildings)]:
        scene = project.createMap("Eavesdrip " + name, "GLOBE")
        for layer in scene.listLayers():
            if layer.isBasemapLayer:
                layer.visible = False
        layer = scene.addDataFromPath(src)
        if layer is None or layer.isBroken:
            raise RuntimeError(f"Pro could not open {src}")
        layout = project.createLayout(10, 6, "INCH", "Review " + name)
        frame = layout.createMapFrame(rect, scene, name)
        camera = frame.camera
        if camera.mode != "GLOBAL" or scene.spatialReference.factoryCode != 4326:
            raise RuntimeError("Expected a WGS84 global scene")
        for view, (x, y, z, pitch) in cameras.items():
            camera.X, camera.Y, camera.Z = x, y, z
            camera.heading, camera.pitch, camera.roll = 0.0, pitch, 0.0
            path = out / f"{name}-{view}.png"
            frame.exportToPNG(str(path.resolve()), resolution=180)
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"No image at {path}")
            report["exports"].append(path.name)
    (out / "review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "slpk", "gdb", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    review(args.project, args.slpk, args.gdb, args.out)
