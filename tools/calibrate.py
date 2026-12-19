"""Calibrates a pinhole + k1, k2 camera from raw frames of the ChArUco board.

uv run --project tools tools/calibrate.py work/calib/raw work/calibration.json --board board.json
"""

import argparse

import cv2
import numpy as np

from board import detect, load_spec, make_board
from formats import die, load_frames, save_json


def valid_region(width, height, map_x, map_y):
    """Polygons around the pixels that an undistorted frame fills from inside the source."""
    slack = 1e-3  # px, for rounding in the maps
    inside = (map_x >= -slack) & (map_x <= width - 1 + slack)
    inside &= (map_y >= -slack) & (map_y <= height - 1 + slack)
    contours, _ = cv2.findContours(
        inside.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return [c.reshape(-1, 2).tolist() for c in contours if len(c) >= 3]


def undistort_maps(calib_k, dist, width, height):
    return cv2.initUndistortRectifyMap(
        calib_k, np.asarray(dist, float), None, calib_k, (width, height), cv2.CV_32FC1
    )


def calibration_dict(width, height, k, dist, **extra):
    map_x, map_y = undistort_maps(k, dist, width, height)
    return {
        "width": width,
        "height": height,
        "fx": k[0, 0],
        "fy": k[1, 1],
        "cx": k[0, 2],
        "cy": k[1, 2],
        "k1": dist[0],
        "k2": dist[1],
        "dist": list(dist),
        "valid_region": valid_region(width, height, map_x, map_y),
        **extra,
    }


def pick_views(views, count):
    """Greedy farthest-point choice over board position, size and tilt in the image."""
    features = []
    for _, _, corners, _ in views:
        center, spread = corners.mean(0), corners.std(0)
        features.append([*center, *(2 * spread), 2 * np.cov(corners.T)[0, 1] / spread.max()])
    features = np.array(features)
    chosen = [int(np.argmax([len(v[1]) for v in views]))]
    distance = np.full(len(views), np.inf)
    while len(chosen) < min(count, len(views)):
        distance = np.minimum(distance, np.linalg.norm(features - features[chosen[-1]], axis=1))
        distance[chosen] = -1
        chosen.append(int(np.argmax(distance)))
    return [views[k] for k in sorted(chosen)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", help="directory of raw frames from decode.py")
    parser.add_argument("out")
    parser.add_argument("--board", help="board.json from board.py with the measured square size")
    parser.add_argument("--step", type=int, default=5, help="look at every n-th frame")
    parser.add_argument("--views", type=int, default=50, help="most views to calibrate on")
    parser.add_argument("--max-rms", type=float, default=1.0)
    args = parser.parse_args()

    meta, frames = load_frames(args.frames)
    if meta["undistorted"]:
        die("calibrate on raw frames, not undistorted ones")
    width, height = meta["width"], meta["height"]
    board = make_board(load_spec(args.board))
    detector = cv2.aruco.CharucoDetector(board)
    object_points = np.asarray(board.getChessboardCorners())
    minimum = max(8, len(object_points) // 3)

    views = []
    for frame in frames[:: args.step]:
        gray = cv2.imread(str(frame["path"]), cv2.IMREAD_GRAYSCALE)
        ids, corners = detect(detector, gray)
        if len(ids) >= minimum and np.linalg.matrix_rank(np.diff(object_points[ids], axis=0)) >= 2:
            views.append((frame["i"], ids, corners, cv2.Laplacian(gray, cv2.CV_64F).var()))
    if len(views) < 10:
        die(f"the board was found in only {len(views)} frames; need at least 10")
    sharp = np.percentile([v[3] for v in views], 25)
    if len(views) > args.views:
        views = [v for v in views if v[3] >= sharp]
    views = pick_views(views, args.views)

    flags = cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    objects = [object_points[v[1]].astype(np.float32) for v in views]
    images = [v[2].astype(np.float32) for v in views]
    for attempt in range(2):
        rms, k, dist, _, _, _, _, errors = cv2.calibrateCameraExtended(
            objects, images, (width, height), np.eye(3), np.zeros(5), flags=flags
        )
        errors = errors.ravel()
        keep = errors <= max(3 * np.median(errors), 0.5)
        if attempt or keep.all() or keep.sum() < 10:
            break
        print(f"dropping {(~keep).sum()} outlier views and solving again")
        objects = [o for o, ok in zip(objects, keep, strict=True) if ok]
        images = [c for c, ok in zip(images, keep, strict=True) if ok]

    covered = np.zeros((6, 8), bool)
    cells = np.concatenate(images) / [width / 8, height / 6]
    covered[cells[:, 1].astype(int).clip(0, 5), cells[:, 0].astype(int).clip(0, 7)] = True
    dist = [float(d) for d in dist.ravel()[:5]]
    save_json(
        args.out,
        calibration_dict(
            width,
            height,
            k,
            dist,
            rms_px=rms,
            views=len(images),
            image_coverage=float(covered.mean()),
            opencv=cv2.__version__,
        ),
    )
    print(f"rms {rms:.3f} px over {len(images)} views, worst view {errors.max():.3f} px")
    print(
        f"fx {k[0, 0]:.2f}  fy {k[1, 1]:.2f}  cx {k[0, 2]:.2f}  cy {k[1, 2]:.2f}  "
        f"k1 {dist[0]:.5f}  k2 {dist[1]:.5f}"
    )
    if covered.mean() < 0.7:
        print(f"warning: corners cover only {covered.mean():.0%} of the image")
    if rms > args.max_rms:
        die(f"rms is over {args.max_rms} px")


if __name__ == "__main__":
    main()
