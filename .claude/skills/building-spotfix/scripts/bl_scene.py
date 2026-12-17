"""Run inside Blender: blender -b --factory-startup -P bl_scene.py -- scene.json
Renders scene["frames"]: each frame is a list of (obj path, colour) plus shared context."""

import json, math, sys

import bpy
from mathutils import Vector

spec = json.loads(open(sys.argv[sys.argv.index("--") + 1]).read())


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def material(name, rgb, rough=0.8):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    return m


def load(path, mat):
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z")
    for o in set(bpy.data.objects) - before:
        o.data.materials.clear()
        o.data.materials.append(mat)
        for p in o.data.polygons:
            p.use_smooth = False


for frame in spec["frames"]:
    clear()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = spec.get("samples", 48)
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = spec.get("size", [1280, 900])
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.80, 0.83, 0.87, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.9
    white = material("context", (0.85, 0.85, 0.86))
    load(spec["context"], white)
    for i, (path, rgb) in enumerate(frame["objects"]):
        load(path, material(f"m{i}", rgb, 0.6))
    bpy.ops.mesh.primitive_plane_add(size=spec["ground"], location=(0, 0, spec["ground_z"]))
    bpy.context.object.data.materials.append(material("ground", (0.93, 0.93, 0.92)))
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 3.2
    sun.angle = math.radians(4)
    so = bpy.data.objects.new("sun", sun)
    so.rotation_euler = (math.radians(42), 0, math.radians(spec.get("sun_az", 150)))
    scene.collection.objects.link(so)
    cam = bpy.data.cameras.new("cam")
    cam.lens = spec.get("lens", 40)
    cam.clip_end = 5000
    co = bpy.data.objects.new("cam", cam)
    scene.collection.objects.link(co)
    co.location = Vector(spec["cam"])
    d = Vector(spec["target"]) - co.location
    co.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    scene.camera = co
    scene.render.filepath = frame["out"]
    bpy.ops.render.render(write_still=True)
