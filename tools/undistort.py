"""Undistorts every frame once with OpenCV, keeping the same camera matrix.

uv run --project tools tools/undistort.py work/clipA/raw work/calibration.json work/clipA/frames
"""

import argparse
from pathlib import Path

import cv2

from calibrate import undistort_maps
from formats import camera_matrix, check_size, die, load_frames, load_json, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames")
    parser.add_argument("calibration")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    meta, frames = load_frames(args.frames)
    calib = load_json(args.calibration)
    if meta["undistorted"]:
        die("these frames are already undistorted")
    check_size("frames", meta, calib)
    args.out.mkdir(parents=True, exist_ok=True)
    map_x, map_y = undistort_maps(
        camera_matrix(calib), calib["dist"], calib["width"], calib["height"]
    )
    for frame in frames:
        image = cv2.imread(str(frame["path"]))
        frame["file"] = f"{frame['i']:06d}.png"
        cv2.imwrite(str(args.out / frame["file"]), cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR))
        del frame["path"]
    save_json(args.out / "frames.json", {**meta, "undistorted": True})


if __name__ == "__main__":
    main()
