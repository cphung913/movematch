"""Solves a clip with Blender's own tracker, automatically, for comparison.

blender -b --python-exit-code 1 --python tools/blender/blender_auto.py -- \
    work/clipA work/clipA/blender_cameras.json

Same undistorted frames, same K, zero distortion, refinement off. Markers inside the board mask
are deleted by this script before solving; nothing is cleaned up by hand. Score the output with
tools/score.py clip.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import bpy


def parse_args():
    parser = argparse.ArgumentParser(prog="blender_auto.py", description=__doc__)
    parser.add_argument("clip", type=Path, help="holds frames/, calibration.json, board.json")
    parser.add_argument("out", type=Path)
    parser.add_argument("--every", type=int, default=30, help="detect new features this often")
    parser.add_argument("--count", type=int, help="only the first n frames")
    parser.add_argument("--keyframes", type=int, nargs=2, help="default: Blender picks them")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def inside(polygon, x, y):
    """Even-odd test."""
    hit = False
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            hit = not hit
    return hit


def link_sequence(clip, frames, folder):
    """Blender wants one folder of consecutively numbered files."""
    for number, frame in enumerate(frames, 1):
        source = (clip / "frames" / frame["file"]).resolve()
        os.symlink(source, Path(folder) / f"{number:06d}{source.suffix}")


def drop_crowded(tracks, known, number, width, height, spacing):
    """Deletes new tracks (names not in known) that sit next to one already being tracked."""
    old, new = [], []
    for track in tracks:
        marker = track.markers.find_frame(number)
        if marker and not marker.mute:
            place = (marker.co[0] * width, marker.co[1] * height)
            (old if track.name in known else new).append((track, place))
    for track in tracks:
        track.select = False
    for track, (x, y) in new:
        track.select = any((x - a) ** 2 + (y - b) ** 2 < spacing**2 for _, (a, b) in old)
    if any(track.select for track, _ in new):
        bpy.ops.clip.delete_track()
    for track in tracks:
        track.select = True


def main():
    args = parse_args()
    meta = json.loads((args.clip / "frames/frames.json").read_text())
    calib = json.loads((args.clip / "calibration.json").read_text())
    frames = meta["frames"][: args.count]
    width, height = meta["width"], meta["height"]
    masks = {}
    if (args.clip / "board.json").exists():
        rows = json.loads((args.clip / "board.json").read_text())["frames"]
        masks = {row["i"]: row["mask"] for row in rows if row["mask"]}

    folder = tempfile.TemporaryDirectory()
    link_sequence(args.clip, frames, folder.name)
    first_file = sorted(os.listdir(folder.name))[0]
    clip = bpy.data.movieclips.load(os.path.join(folder.name, first_file))
    if tuple(clip.size) != (width, height) or clip.frame_duration != len(frames):
        raise SystemExit(f"Blender read {tuple(clip.size)}, {clip.frame_duration} frames")
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, len(frames)

    tracking = clip.tracking
    camera = tracking.camera
    camera.sensor_width = 36.0
    camera.pixel_aspect = calib["fy"] / calib["fx"]
    camera.units = "PIXELS"
    camera.focal_length_pixels = calib["fx"]
    # Blender measures from the bottom-left corner of the image
    camera.principal_point_pixels = (calib["cx"] + 0.5, height - (calib["cy"] + 0.5))
    camera.distortion_model = "POLYNOMIAL"
    camera.k1 = camera.k2 = camera.k3 = 0.0
    settings = tracking.settings
    settings.refine_intrinsics_focal_length = False
    settings.refine_intrinsics_principal_point = False
    settings.refine_intrinsics_radial_distortion = False
    settings.refine_intrinsics_tangential_distortion = False
    settings.use_tripod_solver = False
    settings.default_correlation_min = 0.75

    window = bpy.context.window_manager.windows[0]
    area = window.screen.areas[0]
    area.type = "CLIP_EDITOR"
    space = area.spaces.active
    space.clip = clip
    space.mode = "TRACKING"
    region = next(r for r in area.regions if r.type == "WINDOW")

    spacing = max(20, width // 24)
    with bpy.context.temp_override(window=window, area=area, region=region, space_data=space):
        for start in range(1, len(frames) + 1, args.every):
            scene.frame_set(start)
            space.clip_user.frame_current = start  # not synced to the scene in -b mode
            known = {track.name for track in tracking.tracks}
            bpy.ops.clip.detect_features(
                placement="FRAME", margin=16, threshold=0.1, min_distance=spacing
            )
            drop_crowded(tracking.tracks, known, start, width, height, spacing)
            bpy.ops.clip.track_markers(backwards=False, sequence=True)
            print(f"frame {start}: {len(tracking.tracks)} tracks", flush=True)

        removed = 0
        for track in tracking.tracks:
            for number in [m.frame for m in track.markers if not m.mute]:
                mask = masks.get(frames[number - 1]["i"]) if number <= len(frames) else None
                marker = track.markers.find_frame(number)
                x, y = marker.co[0] * width - 0.5, (1 - marker.co[1]) * height - 0.5
                if mask and inside(mask, x, y):
                    track.markers.delete_frame(number)
                    removed += 1
        print(f"deleted {removed} markers inside the board mask")

        if args.keyframes:
            settings.use_keyframe_selection = False
            tracking.objects.active.keyframe_a, tracking.objects.active.keyframe_b = args.keyframes
        else:
            settings.use_keyframe_selection = True
        print("solving", flush=True)
        bpy.ops.clip.solve_camera()

    reconstruction = tracking.reconstruction
    if not reconstruction.is_valid:
        raise SystemExit("Blender's solve failed")
    cameras = [
        {"i": frames[c.frame - 1]["i"], "matrix_world": [list(row) for row in c.matrix]}
        for c in reconstruction.cameras
    ]
    args.out.write_text(
        json.dumps(
            {
                "blender": bpy.app.version_string,
                "solve_error_px": reconstruction.average_error,
                "tracks": len(tracking.tracks),
                "frames": cameras,
            },
            indent=1,
        )
    )
    print(
        f"solved {len(cameras)}/{len(frames)} cameras, error "
        f"{reconstruction.average_error:.3f} px, wrote {args.out}"
    )


main()
