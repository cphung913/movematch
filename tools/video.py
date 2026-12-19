"""Encodes a frame sequence to mp4 or gif, optionally with Blender's transparent render on top.

uv run --project tools tools/video.py work/clipA/frames out.mp4 --over work/clipA/render
uv run --project tools tools/video.py work/clipA/frames demo.gif --over work/clipA/render \
    --start 100 --count 120 --width 640
"""

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from formats import die, load_frames


def blend(image, overlay):
    alpha = overlay[:, :, 3:].astype(np.float32) / 255
    return np.rint(overlay[:, :, :3] * alpha + image * (1 - alpha)).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("frames", help="directory with frames.json, or any numbered PNGs")
    parser.add_argument("out", type=Path)
    parser.add_argument("--over", type=Path, help="RGBA PNGs named like the frames")
    parser.add_argument("--fps", type=float, help="default: from the timestamps, else 30")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int)
    parser.add_argument("--width", type=int, help="scale to this width")
    args = parser.parse_args()

    fps = args.fps or 30
    if (Path(args.frames) / "frames.json").exists():
        frames = load_frames(args.frames)[1]
        files = [(f["i"], f["path"]) for f in frames]
        if not args.fps and len(frames) > 1:
            fps = (len(frames) - 1) / (frames[-1]["t"] - frames[0]["t"])
    else:
        files = [(int(p.stem), p) for p in sorted(Path(args.frames).glob("*.png"))]
    files = files[args.start :][: args.count]
    if not files:
        die("no frames to encode")

    width = args.width or cv2.imread(str(files[0][1])).shape[1]
    scale = f"scale={width // 2 * 2}:-2:flags=lanczos"
    if args.out.suffix == ".gif":
        codec = ["-vf", f"fps=15,{scale},split[a][b];[a]palettegen[p];[b][p]paletteuse"]
    else:
        # bt709 tags and 4:2:0, which is what browsers, X and LinkedIn expect
        codec = [
            "-vf",
            f"{scale}:out_color_matrix=bt709,format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-movflags",
            "+faststart",
        ]
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-c:v",
            "bmp",
            "-framerate",
            f"{fps:.6f}",
            "-i",
            "-",
            *codec,
            str(args.out),
        ],
        stdin=subprocess.PIPE,
    )
    missing = 0
    for i, path in files:
        image = cv2.imread(str(path))
        if args.over:
            overlay = cv2.imread(str(args.over / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
            if overlay is None:
                missing += 1
            else:
                image = blend(image, overlay)
        encoder.stdin.write(cv2.imencode(".bmp", image)[1].tobytes())
    encoder.stdin.close()
    if encoder.wait():
        die("ffmpeg failed")
    print(f"wrote {args.out}: {len(files)} frames at {fps:.3f} fps")
    if missing:
        print(f"warning: {missing} frames had no overlay")


if __name__ == "__main__":
    main()
