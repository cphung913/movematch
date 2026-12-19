"""Draws the floor polygon in one frame: click the corners, close the shape, then close the window.

uv run --project tools tools/draw_floor.py work/clipA/frames 120 work/clipA/floor.json
"""

import argparse

import matplotlib.pyplot as plt
from matplotlib.widgets import PolygonSelector

from formats import die, load_frames, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames")
    parser.add_argument("i", type=int, help="frame index")
    parser.add_argument("out")
    args = parser.parse_args()
    frame = next((f for f in load_frames(args.frames)[1] if f["i"] == args.i), None)
    if frame is None:
        die(f"there is no frame {args.i}")

    figure, axes = plt.subplots(figsize=(12, 7))
    axes.imshow(plt.imread(frame["path"]))
    axes.set_title("click the floor's corners, then click the first one again")
    shapes = []
    selector = PolygonSelector(axes, shapes.append, props={"color": "#f47230", "linewidth": 2})
    plt.show()
    selector.disconnect_events()
    if not shapes:
        die("no closed polygon was drawn")
    save_json(args.out, {"i": args.i, "polygon": [[float(x), float(y)] for x, y in shapes[-1]]})


if __name__ == "__main__":
    main()
