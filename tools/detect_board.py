"""Finds the ChArUco corners and the board mask on every undistorted frame.

uv run --project tools tools/detect_board.py work/clipA/frames work/clipA/board.json \
    --board board.json
"""

import argparse

import cv2
import numpy as np

from board import detect, load_spec, make_board
from formats import die, load_frames, save_json


def outline(ids, corners, points, rect):
    """Image positions of the board rectangle's four corners, or None if not trustworthy."""
    if len(ids) < 6 or np.linalg.matrix_rank(np.diff(points[ids, :2], axis=0)) < 2:
        return None
    homography, inliers = cv2.findHomography(points[ids, :2], corners, cv2.RANSAC, 3.0)
    if homography is None or inliers.sum() < 6:
        return None
    projected = np.c_[rect, np.ones(4)] @ homography.T
    seen = np.c_[points[ids, :2], np.ones(len(ids))] @ homography.T
    if (np.sign(projected[:, 2]) != np.sign(seen[0, 2])).any():
        return None
    return projected[:, :2] / projected[:, 2:]


def clip_to_image(quad, width, height):
    image = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    hull = cv2.convexHull(quad.astype(np.float32))
    area, polygon = cv2.intersectConvexConvex(hull, image)
    return polygon.reshape(-1, 2).tolist() if area > 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames")
    parser.add_argument("out")
    parser.add_argument("--board", help="board.json from board.py with the measured square size")
    parser.add_argument(
        "--margin-mm",
        type=float,
        default=25.0,
        help="paper and foam board around the pattern to mask as well",
    )
    parser.add_argument(
        "--max-gap",
        type=int,
        default=15,
        help="longest run of missed frames to interpolate the mask over",
    )
    args = parser.parse_args()

    meta, frames = load_frames(args.frames)
    if not meta["undistorted"]:
        die("run this on undistorted frames, the ones the tracker sees")
    width, height = meta["width"], meta["height"]
    spec = load_spec(args.board)
    board = make_board(spec)
    detector = cv2.aruco.CharucoDetector(board)
    points = np.asarray(board.getChessboardCorners(), float)
    margin = args.margin_mm / 1000
    far = np.array([spec["squares_x"], spec["squares_y"]]) * spec["square_m"] + margin
    rect = np.array([[-margin, -margin], [far[0], -margin], far, [-margin, far[1]]])

    rows, quads = [], []
    for frame in frames:
        gray = cv2.imread(str(frame["path"]), cv2.IMREAD_GRAYSCALE)
        ids, corners = detect(detector, gray)
        rows.append({"i": frame["i"], "ids": ids.tolist(), "corners": corners.tolist()})
        quads.append(outline(ids, corners, points, rect))

    found = [k for k, quad in enumerate(quads) if quad is not None]
    for k, row in enumerate(rows):
        quad, source = quads[k], "detected"
        if quad is None:
            before = max((f for f in found if f < k), default=None)
            after = min((f for f in found if f > k), default=None)
            source = "none"
            if before is not None and after is not None and after - before - 1 <= args.max_gap:
                a = (k - before) / (after - before)
                quad, source = (1 - a) * quads[before] + a * quads[after], "interpolated"
        row["mask"] = None if quad is None else clip_to_image(quad, width, height)
        row["mask_source"] = source

    save_json(
        args.out,
        {
            "width": width,
            "height": height,
            "board_points": points.tolist(),
            "center": [*(far - margin) / 2, 0.0],
            "frames": rows,
        },
    )
    counts = {s: sum(r["mask_source"] == s for r in rows) for s in ("interpolated", "none")}
    print(
        f"board found in {len(found)}/{len(rows)} frames, mask interpolated in "
        f"{counts['interpolated']}, no mask in {counts['none']}"
    )


if __name__ == "__main__":
    main()
