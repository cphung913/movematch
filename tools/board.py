"""The ChArUco board: the printable PDF, and detection in one image.

uv run --project tools tools/board.py board.pdf                  write the PDF to print
uv run --project tools tools/board.py --square-mm 29.8 board.json   record the measured size
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from formats import die, load_json, save_json

SPEC = {
    "squares_x": 8,
    "squares_y": 6,
    "square_m": 0.030,
    "marker_m": 0.022,
    "dictionary": "DICT_5X5_100",
}


def make_board(spec):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    size = (spec["squares_x"], spec["squares_y"])
    return cv2.aruco.CharucoBoard(size, spec["square_m"], spec["marker_m"], dictionary)


def load_spec(path):
    return {**SPEC, **load_json(path)} if path else SPEC


def detect(detector, gray):
    """Returns corner ids (N,) and sub-pixel corners (N, 2)."""
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) == 0:
        return np.zeros(0, int), np.zeros((0, 2))
    return ids.reshape(-1).astype(int), corners.reshape(-1, 2).astype(float)


def write_pdf(path, spec):
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt

    page = np.array([11.0, 8.5]) * 25.4
    size = np.array([spec["squares_x"], spec["squares_y"]]) * spec["square_m"] * 1000
    if (size > page - 10).any():
        die(f"a {size[0]:.0f}x{size[1]:.0f} mm board does not fit on US Letter")
    pixels = make_board(spec).generateImage(
        (spec["squares_x"] * 300, spec["squares_y"] * 300), marginSize=0
    )
    figure = plt.figure(figsize=page / 25.4)
    left, bottom = (page - size) / 2
    axes = figure.add_axes([left / page[0], bottom / page[1], size[0] / page[0], size[1] / page[1]])
    axes.imshow(pixels, cmap="gray", interpolation="none", aspect="auto")
    axes.axis("off")
    figure.add_artist(
        plt.Line2D([left / page[0], (left + 100) / page[0]], [7 / page[1]] * 2, color="black", lw=1)
    )
    label = "line = 100 mm; print at 100%"
    figure.text((left + 104) / page[0], 7 / page[1], label, size=8, va="center")
    figure.savefig(path)
    print(f"wrote {path}: {size[0]:.0f}x{size[1]:.0f} mm on US Letter landscape")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path, help="a .pdf to print, or a .json to record a size")
    parser.add_argument("--square-mm", type=float, help="square side measured on the print")
    args = parser.parse_args()
    spec = dict(SPEC)
    if args.square_mm:
        spec["marker_m"] *= args.square_mm / 1000 / spec["square_m"]
        spec["square_m"] = args.square_mm / 1000
    if args.out.suffix == ".pdf":
        write_pdf(args.out, spec)
    elif args.out.suffix == ".json":
        save_json(args.out, spec)
    else:
        die("the output must end in .pdf or .json")


if __name__ == "__main__":
    main()
