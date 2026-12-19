"""Scores trajectories from files. Nothing here comes from the C++ tracker.

TUM, one trajectory per seed:
  uv run --project tools tools/score.py tum work/fr3_structure_texture_far run*/traj.txt \
      --out results/fr3.json
Own clip, from a traj.txt or from blender_auto.py's JSON:
  uv run --project tools tools/score.py clip work/clipA work/clipA/traj.txt \
      --window 5 10 --out results/clipA.json --csv results/clipA_drift.csv
"""

import argparse
import copy
import csv
from pathlib import Path

import cv2
import numpy as np
from evo.core import metrics, sync
from evo.main_ape import ape
from evo.main_rpe import rpe
from evo.tools import file_interface

from formats import (
    camera_matrix,
    check_size,
    die,
    load_frames,
    load_json,
    load_ply,
    poses_by_frame,
    save_json,
    umeyama,
)

# ---------------------------------------------------------------- shared


def load_poses(path, frames):
    """Frame index to (R_wc, center) from a TUM file or a Blender camera JSON."""
    if Path(path).suffix != ".json":
        return poses_by_frame(path, frames)
    poses = {}
    for camera in load_json(path)["frames"]:
        matrix = np.array(camera["matrix_world"])
        poses[camera["i"]] = (matrix[:3, :3] @ np.diag([1, -1, -1]), matrix[:3, 3])
    return poses


def project(k, rotation_wc, center, points):
    camera = (points - center) @ rotation_wc
    return camera[:, :2] / camera[:, 2:] * [k[0, 0], k[1, 1]] + k[:2, 2], camera[:, 2]


def spread(values):
    values = np.asarray(values, float)
    if len(values) == 0:
        return None
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
        "count": len(values),
    }


def reprojection(folder, k, poses):
    """Error of the solve's own inliers: self-consistency, not accuracy."""
    points, _ = load_ply(folder / "points.ply")
    rows = np.loadtxt(folder / "observations.csv", delimiter=",", skiprows=1, ndmin=2)
    errors = []
    for i in np.unique(rows[:, 0]).astype(int):
        if i not in poses:
            die(f"observations.csv has frame {i}, which has no pose")
        seen = rows[rows[:, 0] == i]
        uv, _ = project(k, *poses[i], points[seen[:, 1].astype(int)])
        errors.append(np.linalg.norm(uv - seen[:, 2:], axis=1))
    errors = np.concatenate(errors)
    return {
        "median_px": float(np.median(errors)),
        "rmse_px": float(np.sqrt((errors**2).mean())),
        "count": len(errors),
    }


# ---------------------------------------------------------------- TUM


def score_tum_run(gt_path, est_path, frames):
    registered = len(poses_by_frame(est_path, frames))
    gt, est = sync.associate_trajectories(
        file_interface.read_tum_trajectory_file(str(gt_path)),
        file_interface.read_tum_trajectory_file(str(est_path)),
    )

    def run(metric, *args, **kwargs):
        pair = copy.deepcopy(gt), copy.deepcopy(est)
        result = metric(*pair, *args, align=True, correct_scale=True, **kwargs)
        return float(result.stats["rmse"])

    relation = metrics.PoseRelation
    gap = {"delta": 30, "delta_unit": metrics.Unit.frames}
    ate = run(ape, relation.translation_part)
    scale, rotation, t = umeyama(est.positions_xyz, gt.positions_xyz)
    residual = scale * est.positions_xyz @ rotation.T + t - gt.positions_xyz
    own_ate = float(np.sqrt((residual**2).sum(1).mean()))
    if abs(own_ate - ate) > 1e-4:
        die(f"ATE cross-check failed: evo {ate:.6f} m, own Umeyama {own_ate:.6f} m")
    return {
        "file": str(est_path),
        "registered": registered,
        "completeness": registered / len(frames),
        "pairs": est.num_poses,
        "ate_rmse_m": ate,
        "rpe30_trans_rmse_m": run(rpe, relation.translation_part, **gap),
        "rpe30_rot_rmse_deg": run(rpe, relation.rotation_angle_deg, **gap),
    }, (gt, est)


def command_tum(args):
    _, frames = load_frames(args.clip / "frames")
    runs = []
    for path in args.trajectories:
        run, (gt, est) = score_tum_run(args.clip / "groundtruth.txt", path, frames)
        if args.reprojection:
            calib = load_json(args.clip / "calibration.json")
            poses = load_poses(path, frames)
            run["reprojection"] = reprojection(path.parent, camera_matrix(calib), poses)
        runs.append(run)
        label = "ATE" if run["completeness"] >= 0.9 else f"ATE ({run['completeness']:.0%})"
        print(
            f"{path}: {label} {run['ate_rmse_m'] * 100:.2f} cm, "
            f"RPE30 {run['rpe30_trans_rmse_m'] * 100:.2f} cm "
            f"{run['rpe30_rot_rmse_deg']:.2f} deg, registered {run['completeness']:.1%}"
        )
    if args.dump_pairs:
        table = np.c_[est.timestamps, est.positions_xyz, gt.positions_xyz]
        np.savetxt(args.dump_pairs, table, fmt="%.9f", header="t est_xyz gt_xyz")
        print(f"wrote {args.dump_pairs}: the pairs of the last run, ATE {run['ate_rmse_m']:.9f} m")
    summary = {}
    for key in ("ate_rmse_m", "rpe30_trans_rmse_m", "rpe30_rot_rmse_deg", "completeness"):
        values = [r[key] for r in runs]
        summary[key] = {"median": float(np.median(values)), "min": min(values), "max": max(values)}
    if len(runs) > 1:
        ate = summary["ate_rmse_m"]
        print(
            f"median ATE {ate['median'] * 100:.2f} cm, range {ate['min'] * 100:.2f} to "
            f"{ate['max'] * 100:.2f} cm over {len(runs)} runs"
        )
    if args.out:
        save_json(
            args.out,
            {"sequence": args.clip.name, "label": args.label, "summary": summary, "runs": runs},
        )


# ---------------------------------------------------------------- own clips


def triangulate(k, views):
    """Multi-view DLT, then Gauss-Newton on reprojection error. views: [(R_wc, center, uv)]."""
    rotations = np.array([v[0] for v in views]).transpose(0, 2, 1)
    centers = np.array([v[1] for v in views])
    uv = np.array([v[2] for v in views])
    origin, size = centers.mean(0), np.ptp(centers, axis=0).max()
    translations = -np.einsum("nij,nj->ni", rotations, (centers - origin) / size)
    x, y = ((uv - k[:2, 2]) / [k[0, 0], k[1, 1]]).T
    p = np.concatenate([rotations, translations[:, :, None]], axis=2)
    rows = np.concatenate([x[:, None] * p[:, 2] - p[:, 0], y[:, None] * p[:, 2] - p[:, 1]])
    homogeneous = np.linalg.svd(rows, full_matrices=False)[2][-1]
    point = homogeneous[:3] / homogeneous[3]
    focal = np.array([k[0, 0], k[1, 1]])
    for _ in range(20):
        camera = rotations @ point + translations
        z = camera[:, 2:]
        residual = (camera[:, :2] / z - np.c_[x, y]) * focal
        jacobian = (
            rotations[:, :2] / z[:, None]
            - camera[:, :2, None] / z[:, None] ** 2 * (rotations[:, 2:])
        )
        jacobian = (jacobian * focal[:, None]).reshape(-1, 3)
        step = np.linalg.lstsq(jacobian, -residual.ravel(), rcond=None)[0]
        point = point + step
        if np.linalg.norm(step) < 1e-12 * max(1, np.linalg.norm(point)):
            break
    return point * size + origin


def widest_angle(point, centers):
    rays = centers - point
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(rays @ rays[0], -1, 1).min()))


def anchor_drift(k, poses, detections, min_angle):
    """Per-frame list of (corner id, reprojection error in px)."""
    anchors = {}
    for corner in sorted({c for seen in detections.values() for c in seen}):
        views = [
            (*poses[i], seen[corner])
            for i, seen in detections.items()
            if i in poses and corner in seen
        ]
        if len(views) < 3:
            continue
        point = triangulate(k, views)
        if widest_angle(point, np.array([v[1] for v in views])) >= min_angle:
            anchors[corner] = point
    if not anchors:
        die("no board corner could be triangulated; is there enough camera motion?")
    errors = {}
    for i, seen in detections.items():
        corners = [c for c in seen if c in anchors]
        if i in poses and corners:
            uv, depth = project(k, *poses[i], np.array([anchors[c] for c in corners]))
            error = np.linalg.norm(uv - np.array([seen[c] for c in corners]), axis=1)
            errors[i] = np.where(depth > 0, error, np.inf)
    return anchors, errors


def hold_frames(frames, seconds, trim):
    """Frame indices inside the opening and closing still holds."""
    first, last = frames[0]["t"], frames[-1]["t"]
    start = {f["i"] for f in frames if first + trim <= f["t"] <= first + seconds - trim}
    end = {f["i"] for f in frames if last - seconds + trim <= f["t"] <= last - trim}
    return start, end


def noise_floor(detections, holds):
    """Distance of each detected corner from its own median position during a hold."""
    jitter = []
    for hold in holds:
        tracks = {}
        for i in hold:
            for corner, uv in detections.get(i, {}).items():
                tracks.setdefault(corner, []).append(uv)
        for track in tracks.values():
            if len(track) >= 10:
                track = np.array(track)
                jitter.extend(np.linalg.norm(track - np.median(track, axis=0), axis=1))
    return jitter


def board_poses(k, board, detections):
    """Camera poses in the board frame from PnP on the board alone."""
    points, poses = np.array(board["board_points"], float), {}
    for i, seen in detections.items():
        if len(seen) < 8:
            continue
        ids, uv = list(seen), np.array(list(seen.values()))
        ok, rvec, tvec = cv2.solvePnP(points[ids], uv, k, None, flags=cv2.SOLVEPNP_IPPE)
        if ok:
            rvec, tvec = cv2.solvePnPRefineLM(points[ids], uv, k, None, rvec, tvec)
            rotation = cv2.Rodrigues(rvec)[0]
            poses[i] = (rotation.T, -rotation.T @ tvec.ravel())
    return poses


def secondary(k, poses, board, detections, holds, plane):
    truth = board_poses(k, board, detections)
    common = sorted(set(truth) & set(poses))
    if len(common) < 10:
        die("too few frames have both a solved pose and a board pose")
    solved = np.array([poses[i][1] for i in common])
    target = np.array([truth[i][1] for i in common])
    scale, rotation, t = umeyama(solved, target)
    errors = np.linalg.norm(scale * solved @ rotation.T + t - target, axis=1)
    angles = [
        np.degrees(np.linalg.norm(cv2.Rodrigues(truth[i][0].T @ rotation @ poses[i][0])[0]))
        for i in common
    ]
    result = {
        "frames": len(common),
        "metres_per_unit": float(scale),
        "center_rmse_mm": float(np.sqrt((errors**2).mean()) * 1000),
        "rotation_median_deg": float(np.median(angles)),
    }
    ends = [[poses[i][1] for i in hold if i in poses] for hold in holds]
    if all(ends):
        gap = np.linalg.norm(np.mean(ends[0], axis=0) - np.mean(ends[1], axis=0))
        result["hold_to_hold_mm"] = float(gap * scale * 1000)
    if plane:
        normal = rotation @ np.array(load_json(plane)["normal"], float)
        cosine = abs(normal[2]) / np.linalg.norm(normal)
        result["plane_vs_board_normal_deg"] = float(np.degrees(np.arccos(min(1.0, cosine))))
    return result


def command_clip(args):
    meta, frames = load_frames(args.clip / "frames")
    calib = load_json(args.clip / "calibration.json")
    board = load_json(args.clip / "board.json")
    check_size("frames", meta, calib)
    check_size("board.json", board, calib)
    k = camera_matrix(calib)
    to_1080p = 1080 / min(meta["width"], meta["height"])
    poses = load_poses(args.trajectory, frames)
    detections = {
        row["i"]: dict(zip(row["ids"], row["corners"], strict=True))
        for row in board["frames"]
        if row["ids"]
    }

    registered = [f["i"] in poses for f in frames]
    result = {
        "clip": args.clip.name,
        "label": args.label,
        "file": str(args.trajectory),
        "registered": sum(registered),
        "completeness": sum(registered) / len(frames),
        "missing_frames": [f["i"] for f, ok in zip(frames, registered, strict=True) if not ok],
    }
    print(f"registered {result['completeness']:.1%} of {len(frames)} frames")

    if detections:
        anchors, errors = anchor_drift(k, poses, detections, args.min_angle)
        errors = {i: e * to_1080p for i, e in errors.items()}
        holds = hold_frames(frames, args.hold, args.hold_trim)
        result["anchors"] = len(anchors)
        result["drift_px_1080p"] = spread(np.concatenate(list(errors.values())))
        if args.window:
            begin = frames[0]["t"] + args.window[0]
            inside = [f["i"] for f in frames if begin <= f["t"] <= begin + args.window[1]]
            seen = [errors[i] for i in inside if i in errors]
            if not seen:
                die("no board corners were scored inside --window")
            result["drift_window"] = {
                "start_s": args.window[0],
                "seconds": args.window[1],
                "registered": sum(i in poses for i in inside) / len(inside),
                **spread(np.concatenate(seen)),
            }
        jitter = np.array(noise_floor(detections, holds)) * to_1080p
        result["noise_floor_px_1080p"] = spread(jitter)
        for key in ("drift_px_1080p", "drift_window", "noise_floor_px_1080p"):
            if value := result.get(key):
                print(
                    f"{key}: median {value['median']:.3f}  p95 {value['p95']:.3f}  "
                    f"max {value['max']:.3f}"
                )
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with open(args.csv, "w", newline="") as out:
                writer = csv.writer(out, lineterminator="\n")
                writer.writerow(["i", "seconds", "median_px", "max_px", "corners"])
                for f in frames:
                    e = errors.get(f["i"])
                    row = ["", "", 0] if e is None else [np.median(e), e.max(), len(e)]
                    writer.writerow([f["i"], f["t"] - frames[0]["t"], *row])
            print(f"wrote {args.csv}")
        if args.secondary:
            result["secondary"] = secondary(k, poses, board, detections, holds, args.plane)
            print("\n".join(f"{key}: {v:.3f}" for key, v in result["secondary"].items()))
    if args.reprojection:
        result["reprojection_training_error"] = reprojection(args.trajectory.parent, k, poses)
        print(f"in-solve reprojection: {result['reprojection_training_error']}")
    if args.out:
        save_json(args.out, result)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)

    tum = commands.add_parser("tum")
    tum.add_argument("clip", type=Path, help="work/<sequence> from tum.py")
    tum.add_argument("trajectories", type=Path, nargs="+")
    tum.add_argument("--dump-pairs", type=Path, help="associated positions, for the C++ Umeyama")
    tum.set_defaults(run=command_tum)

    clip = commands.add_parser("clip")
    clip.add_argument("clip", type=Path, help="holds frames/, calibration.json, board.json")
    clip.add_argument("trajectory", type=Path, help="traj.txt, or blender_auto.py's .json")
    clip.add_argument("--window", type=float, nargs=2, metavar=("START_S", "SECONDS"))
    clip.add_argument("--hold", type=float, default=2.0, help="length of each still hold, s")
    clip.add_argument("--hold-trim", type=float, default=0.3, help="ignored at each hold end, s")
    clip.add_argument("--min-angle", type=float, default=1.5, help="triangulation angle, degrees")
    clip.add_argument("--csv", type=Path, help="per-frame drift")
    clip.add_argument("--secondary", action="store_true", help="board pose, hold-to-hold, normal")
    clip.add_argument("--plane", type=Path, help="plane.json, with --secondary")
    clip.set_defaults(run=command_clip)

    for command in (tum, clip):
        command.add_argument("--out", type=Path, help="results JSON")
        command.add_argument("--label", default="", help="e.g. 'BA on' or 'BA off'")
        command.add_argument(
            "--reprojection",
            action="store_true",
            help="also score points.ply and observations.csv next to the trajectory",
        )
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
