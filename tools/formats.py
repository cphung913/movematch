"""Files shared by the Python tools and the C++ tracker, and the code that reads them.

Pixel (0, 0) is the center of the top-left pixel. Frame i is the i-th decoded frame, from 0.
Distances are metres, times are seconds. T_wc is camera-to-world (x right, y down, z forward).

frames.json       {"width", "height", "undistorted": bool,
                   "frames": [{"i", "t", "file"}]}          file is relative to frames.json
calibration.json  {"width", "height", "fx", "fy", "cx", "cy", "k1", "k2", "dist": [k1,k2,p1,p2,k3],
                   "valid_region": [[[x, y], ...], ...]}    polygons, boundary pixels included
board.json        {"width", "height", "board_points": [[x, y, z], ...],   indexed by corner id
                   "center": [x, y, 0],
                   "frames": [{"i", "ids": [...], "corners": [[u, v], ...],
                               "mask": [[x, y], ...] or null,
                               "mask_source": "detected" | "interpolated" | "none"}]}
floor.json        {"i", "polygon": [[x, y], ...]}
plane.json        {"normal": [x, y, z], "point": [x, y, z]}  world frame
traj.txt          TUM: "t tx ty tz qx qy qz qw" per line, T_wc; t copied from frames.json
points.ply        map points, ascii or binary, x y z and optional red green blue
tracks.csv        header "i,track,u,v", one row per tracked point per frame
observations.csv  header "i,point,u,v", the solve's inliers; point indexes points.ply
cameras.json      {"width", "height", "fps", "frames": [{"i", "matrix_world": 4x4 rows, "lens",
                   "sensor_width", "shift_x", "shift_y"}], "object_location": [x, y, z] optional}
roundtrip.json    {"width", "height", "cameras": [{the five camera fields above,
                   "points": [[x, y, z], ...], "pixels": [[u, v], ...]}]}
"""

import json
import sys
from pathlib import Path

import numpy as np


def die(message):
    sys.exit(f"error: {message}")


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        die(f"{path} does not exist")


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {path}")


def load_frames(path):
    """Returns (metadata, frames), each frame with an absolute "path"."""
    path = Path(path)
    if path.is_dir():
        path = path / "frames.json"
    meta = load_json(path)
    for frame in meta["frames"]:
        frame["path"] = (path.parent / frame["file"]).resolve()
    return meta, meta["frames"]


def camera_matrix(calib):
    return np.array(
        [[calib["fx"], 0, calib["cx"]], [0, calib["fy"], calib["cy"]], [0, 0, 1]], dtype=float
    )


def check_size(name, a, b):
    if (a["width"], a["height"]) != (b["width"], b["height"]):
        die(
            f"{name}: {a['width']}x{a['height']} does not match calibration "
            f"{b['width']}x{b['height']}"
        )


def quat_to_matrix(q):
    """(N, 4) x y z w to (N, 3, 3)."""
    q = np.asarray(q, dtype=float)
    x, y, z, w = (q / np.linalg.norm(q, axis=-1, keepdims=True)).T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def load_trajectory(path):
    """Returns times (N,), rotations R_wc (N, 3, 3) and centers (N, 3)."""
    rows = np.loadtxt(path, ndmin=2, comments="#")
    if rows.size == 0 or rows.shape[1] != 8:
        die(f"{path} is not a TUM trajectory")
    if not np.allclose(np.linalg.norm(rows[:, 4:], axis=1), 1, atol=1e-3):
        die(f"{path} has quaternions that are not unit length")
    return rows[:, 0], quat_to_matrix(rows[:, 4:]), rows[:, 1:4]


def poses_by_frame(path, frames):
    """Maps frame index to (R_wc, center), matching timestamps to the nearest frame."""
    times, rotations, centers = load_trajectory(path)
    frame_times = np.array([f["t"] for f in frames])
    tolerance = 0.25 * np.median(np.diff(frame_times))
    poses = {}
    for t, rotation, center in zip(times, rotations, centers, strict=True):
        k = int(np.argmin(np.abs(frame_times - t)))
        if abs(frame_times[k] - t) > tolerance:
            die(f"{path}: timestamp {t} matches no frame")
        if frames[k]["i"] in poses:
            die(f"{path}: two poses for frame {frames[k]['i']}")
        poses[frames[k]["i"]] = (rotation, center)
    return poses


def load_ply(path):
    """Returns vertex positions (N, 3) and colors (N, 3) uint8 or None."""
    kinds = {
        "char": "i1",
        "uchar": "u1",
        "short": "i2",
        "ushort": "u2",
        "int": "i4",
        "uint": "u4",
        "float": "f4",
        "double": "f8",
        "int8": "i1",
        "uint8": "u1",
        "int16": "i2",
        "uint16": "u2",
        "int32": "i4",
        "uint32": "u4",
        "float32": "f4",
        "float64": "f8",
    }
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            die(f"{path} is not a PLY file")
        layout, count, fields, element = None, 0, [], None
        while (line := f.readline().decode().split()) != ["end_header"]:
            if not line:
                die(f"{path} has no end_header")
            if line[0] == "format":
                layout = line[1]
            elif line[0] == "element":
                element = line[1]
                count = int(line[2]) if element == "vertex" else count
            elif line[0] == "property" and element == "vertex":
                fields.append((line[2], "<" + kinds[line[1]]))
        if layout == "ascii":
            rows = np.loadtxt(f, max_rows=count, ndmin=2) if count else np.zeros((0, len(fields)))
            data = {name: rows[:, k] for k, (name, _) in enumerate(fields)}
        elif layout == "binary_little_endian":
            data = np.frombuffer(f.read(count * np.dtype(fields).itemsize), np.dtype(fields))
        else:
            die(f"{path}: unsupported PLY format {layout}")
    names = [name for name, _ in fields]
    xyz = np.stack([data[c] for c in "xyz"], -1).astype(float)
    rgb = ("red", "green", "blue")
    has_color = set(rgb) <= set(names)
    return xyz, np.stack([data[c] for c in rgb], -1).astype(np.uint8) if has_color else None


def umeyama(source, target):
    """Sim(3) with target ~ s R source + t."""
    mu_s, mu_t = source.mean(0), target.mean(0)
    cov = (target - mu_t).T @ (source - mu_s) / len(source)
    u, d, vt = np.linalg.svd(cov)
    sign = np.diag([1, 1, np.sign(np.linalg.det(u) * np.linalg.det(vt))])
    rotation = u @ sign @ vt
    scale = np.trace(np.diag(d) @ sign) / ((source - mu_s) ** 2).sum(1).mean()
    return scale, rotation, mu_t - scale * rotation @ mu_s
