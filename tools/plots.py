"""Figures for results/.

uv run --project tools tools/plots.py drift results/clipA_drift.csv results/clipA_drift.png \
    --noise results/clipA.json
uv run --project tools tools/plots.py topdown work/fr3_structure_texture_far run/traj.txt \
    results/fr3_topdown.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
from evo.core import sync
from evo.tools import file_interface

from formats import load_json, umeyama

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "lines.linewidth": 1.6,
    }
)


def save(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200, bbox_inches="tight")
    print(f"wrote {path}")


def command_drift(args):
    data = np.genfromtxt(args.csv, delimiter=",", names=True)
    figure, axes = plt.subplots(figsize=(8, 3.4))
    axes.plot(data["seconds"], data["max_px"], color=ORANGE, label="worst corner")
    axes.plot(data["seconds"], data["median_px"], color=BLUE, label="median corner")
    if args.noise:
        floor = load_json(args.noise)["noise_floor_px_1080p"]
        if floor:
            axes.axhline(
                floor["p95"],
                color=MUTED,
                linewidth=1,
                linestyle=(0, (4, 3)),
                label="detector noise, p95",
            )
    axes.set(xlabel="time (s)", ylabel="px at 1080p")
    axes.set_ylim(bottom=0)
    axes.margins(x=0)
    axes.set_title("Anchor drift per frame", pad=24)
    axes.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=3, borderaxespad=0.2)
    save(figure, args.out)


def command_topdown(args):
    gt = file_interface.read_tum_trajectory_file(str(args.clip / "groundtruth.txt"))
    est = file_interface.read_tum_trajectory_file(str(args.trajectory))
    gt_pairs, est_pairs = sync.associate_trajectories(gt, est)
    scale, rotation, t = umeyama(est_pairs.positions_xyz, gt_pairs.positions_xyz)
    aligned = scale * est_pairs.positions_xyz @ rotation.T + t
    error = np.sqrt(((aligned - gt_pairs.positions_xyz) ** 2).sum(1).mean())
    figure, axes = plt.subplots(figsize=(6, 5))
    truth = gt.positions_xyz
    axes.plot(truth[:, 0], truth[:, 1], color=MUTED, label="ground truth")
    axes.plot(aligned[:, 0], aligned[:, 1], color=BLUE, label="estimate, Sim(3)-aligned")
    axes.plot(*aligned[0, :2], "o", color=BLUE, markersize=8, markeredgecolor="white")
    axes.annotate("start", aligned[0, :2], xytext=(8, 6), textcoords="offset points", color=MUTED)
    axes.set_aspect("equal", adjustable="datalim")
    axes.set(xlabel="x (m)", ylabel="y (m)")
    axes.set_title(f"{args.clip.name}, seen from above: ATE {error * 100:.2f} cm", pad=24)
    axes.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, borderaxespad=0.2)
    save(figure, args.out)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)
    drift = commands.add_parser("drift")
    drift.add_argument("csv", type=Path, help="from score.py clip --csv")
    drift.add_argument("out", type=Path)
    drift.add_argument("--noise", type=Path, help="score.py clip's JSON, for the noise floor")
    drift.set_defaults(run=command_drift)
    topdown = commands.add_parser("topdown")
    topdown.add_argument("clip", type=Path)
    topdown.add_argument("trajectory", type=Path)
    topdown.add_argument("out", type=Path)
    topdown.set_defaults(run=command_topdown)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
