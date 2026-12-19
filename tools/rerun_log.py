"""Logs a run's dump files to a rerun recording.

uv run --project tools tools/rerun_log.py work/clipA run --out run/clipA.rrd
uv run --project tools rerun run/clipA.rrd

The run directory needs traj.txt; points.ply and tracks.csv are logged when present.
"""

import argparse
from pathlib import Path

import numpy as np
import rerun as rr

from formats import camera_matrix, load_frames, load_json, load_ply, poses_by_frame

GRAY, BLUE = [140, 140, 140], [37, 125, 224]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("clip", type=Path, help="holds frames/ and calibration.json")
    parser.add_argument("run", type=Path, help="holds the tracker's output")
    parser.add_argument("--out", type=Path, required=True, help=".rrd file")
    parser.add_argument("--image-step", type=int, default=2, help="log every n-th image")
    args = parser.parse_args()

    meta, frames = load_frames(args.clip / "frames")
    k = camera_matrix(load_json(args.clip / "calibration.json"))
    poses = poses_by_frame(args.run / "traj.txt", frames)
    centers = np.array([poses[i][1] for i in sorted(poses)])
    extent = float(np.ptp(centers, axis=0).max())

    rr.init("movematch")
    rr.save(args.out)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    if (args.run / "points.ply").exists():
        xyz, rgb = load_ply(args.run / "points.ply")
        rr.log("world/points", rr.Points3D(xyz, colors=GRAY if rgb is None else rgb), static=True)
    rr.log("world/path", rr.LineStrips3D([centers], colors=GRAY), static=True)
    tracks = {}
    if (args.run / "tracks.csv").exists():
        rows = np.loadtxt(args.run / "tracks.csv", delimiter=",", skiprows=1, ndmin=2)
        tracks = {int(i): rows[rows[:, 0] == i] for i in np.unique(rows[:, 0])}

    start = frames[0]["t"]
    for frame in frames:
        i = frame["i"]
        rr.set_time("frame", sequence=i)
        rr.set_time("time", duration=frame["t"] - start)
        if i in poses:
            rotation, center = poses[i]
            rr.log("world/camera", rr.Transform3D(translation=center, mat3x3=rotation))
            rr.log(
                "world/camera/image",
                rr.Pinhole(
                    image_from_camera=k,
                    resolution=[meta["width"], meta["height"]],
                    image_plane_distance=extent * 0.15,
                ),
            )
        else:
            rr.log("world/camera", rr.Clear(recursive=True))
        if i % args.image_step == 0:
            rr.log("world/camera/image", rr.EncodedImage(path=frame["path"]))
        if i in tracks:
            rows = tracks[i]
            rr.log(
                "world/camera/image/tracks",
                rr.Points2D(rows[:, 2:4], class_ids=None, colors=BLUE, radii=2.0),
            )
    print(f"wrote {args.out}: {len(poses)}/{len(frames)} cameras")


if __name__ == "__main__":
    main()
