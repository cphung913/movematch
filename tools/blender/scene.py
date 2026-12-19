"""Builds the insertion scene from cameras.json and renders transparent PNGs.

blender -b --python tools/blender/scene.py -- work/clipA/cameras.json work/clipA/render \
    [--save scene.blend] [--frames 0 100] [--size 0.12] [--model thing.blend]

Every camera field is copied from cameras.json; none is computed here. Frame i is Blender frame
i + 1 and is written as <i>.png. tools/video.py puts the PNGs over the footage.
"""

import argparse
import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix


def parse_args():
    parser = argparse.ArgumentParser(prog="scene.py", description=__doc__)
    parser.add_argument("cameras", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--save", type=Path, help="also save the .blend")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "LAST"))
    parser.add_argument("--model", type=Path, help=".blend whose objects replace the default")
    parser.add_argument("--size", type=float, default=0.12, help="object height, scene units")
    parser.add_argument("--location", type=float, nargs=3, help="overrides object_location")
    parser.add_argument(
        "--sun",
        type=float,
        nargs=2,
        default=(45, 30),
        metavar=("FROM_VERTICAL", "AZIMUTH"),
        help="degrees",
    )
    parser.add_argument("--sun-strength", type=float, default=3.0)
    parser.add_argument("--ambient", type=float, default=0.6)
    parser.add_argument("--samples", type=int, default=64)
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def add_camera(scene, data):
    lens = bpy.data.cameras.new("tracked")
    camera = bpy.data.objects.new("tracked", lens)
    scene.collection.objects.link(camera)
    scene.camera = camera
    lens.sensor_fit = "HORIZONTAL"
    lens.clip_start, lens.clip_end = 0.001, 1000
    camera.rotation_mode = "QUATERNION"
    for frame in data["frames"]:
        number = frame["i"] + 1
        camera.matrix_world = Matrix(frame["matrix_world"])
        camera.keyframe_insert("location", frame=number)
        camera.keyframe_insert("rotation_quaternion", frame=number)
        for field in ("lens", "sensor_width", "shift_x", "shift_y"):
            setattr(lens, field, frame[field])
            lens.keyframe_insert(field, frame=number)
    return camera


def add_object(scene, args, location):
    if args.model:
        with bpy.data.libraries.load(str(args.model.resolve())) as (source, target):
            target.objects = source.objects
        root = bpy.data.objects.new("inserted", None)
        scene.collection.objects.link(root)
        for obj in target.objects:
            if obj.type in {"CAMERA", "LIGHT"}:
                continue
            scene.collection.objects.link(obj)
            if obj.parent is None:
                obj.parent = root
        root.location = location
        return
    bpy.ops.mesh.primitive_monkey_add(size=args.size, location=location)
    monkey = bpy.context.object
    lowest = min(v.co.z for v in monkey.data.vertices)
    monkey.location.z -= lowest
    bpy.ops.object.shade_smooth()
    monkey.modifiers.new("smooth", "SUBSURF").render_levels = 2
    material = bpy.data.materials.new("inserted")
    if material.node_tree is None:
        material.use_nodes = True
    shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (0.9, 0.25, 0.05, 1)
    shader.inputs["Roughness"].default_value = 0.35
    monkey.data.materials.append(material)


def add_light_and_floor(scene, args, location):
    from math import radians

    bpy.ops.mesh.primitive_plane_add(size=args.size * 20, location=location)
    bpy.context.object.is_shadow_catcher = True
    tilt, azimuth = map(radians, args.sun)
    bpy.ops.object.light_add(type="SUN", rotation=(tilt, 0, azimuth))
    bpy.context.object.data.energy = args.sun_strength
    bpy.context.object.data.angle = radians(3)
    world = bpy.data.worlds.new("ambient")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs["Strength"].default_value = args.ambient
    background.inputs["Color"].default_value = (1, 1, 1, 1)


def setup_render(scene, data, samples):
    render = scene.render
    render.engine = "CYCLES"
    render.resolution_x, render.resolution_y = data["width"], data["height"]
    render.resolution_percentage = 100
    render.film_transparent = True
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"  # no tone curve over the footage
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    preferences = bpy.context.preferences.addons["cycles"].preferences
    try:
        preferences.compute_device_type = "METAL"
        preferences.refresh_devices()
        for device in preferences.devices:
            device.use = True
        scene.cycles.device = "GPU"
    except TypeError:
        print("no Metal GPU, rendering on the CPU")


def main():
    args = parse_args()
    data = json.loads(args.cameras.read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    numbers = [f["i"] for f in data["frames"]]
    scene.frame_start, scene.frame_end = min(numbers) + 1, max(numbers) + 1
    scene.render.fps = round(data["fps"])
    scene.render.fps_base = scene.render.fps / data["fps"]

    location = args.location or data.get("object_location", [0, 0, 0])
    add_camera(scene, data)
    add_object(scene, args, location)
    add_light_and_floor(scene, args, location)
    setup_render(scene, data, args.samples)
    if args.save:
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save.resolve()))
    if args.no_render:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    first, last = args.frames or (min(numbers), max(numbers))
    for i in numbers:
        if first <= i <= last:
            scene.frame_set(i + 1)
            scene.render.filepath = str(args.out.resolve() / f"{i:06d}.png")
            bpy.ops.render.render(write_still=True)


main()
