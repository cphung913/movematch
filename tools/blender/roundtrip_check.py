"""Checks the C++ core's pixels against Blender's own projection.

blender -b --python-exit-code 1 --python tools/blender/roundtrip_check.py -- roundtrip.json
"""

import json
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

LIMIT = 0.01  # px


def main():
    data = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    scene = bpy.context.scene
    width, height = data["width"], data["height"]
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    lens = bpy.data.cameras.new("check")
    camera = bpy.data.objects.new("check", lens)
    scene.collection.objects.link(camera)
    lens.sensor_fit = "HORIZONTAL"

    worst, count = 0.0, 0
    for fields in data["cameras"]:
        camera.matrix_world = Matrix(fields["matrix_world"])
        for name in ("lens", "sensor_width", "shift_x", "shift_y"):
            setattr(lens, name, fields[name])
        bpy.context.view_layer.update()
        for point, (u, v) in zip(fields["points"], fields["pixels"], strict=True):
            x, y, depth = world_to_camera_view(scene, camera, Vector(point))
            if depth <= 0:
                raise SystemExit(f"point {point} is behind the camera in Blender")
            # (0, 0) is the bottom-left corner of the image, (1, 1) the top-right
            error = max(abs(x * width - 0.5 - u), abs((1 - y) * height - 0.5 - v))
            worst, count = max(worst, error), count + 1
    print(f"roundtrip: {count} points, worst error {worst:.5f} px")
    if count == 0 or worst > LIMIT:
        raise SystemExit(f"roundtrip failed: limit is {LIMIT} px")


main()
