"""Decodes a clip once to a PNG sequence, keeping every frame and its timestamp.

uv run --project tools tools/decode.py clipA.mov work/clipA/raw
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2

from formats import die, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=int, default=0, help="first source frame to keep")
    parser.add_argument("--count", type=int, help="number of frames to keep")
    args = parser.parse_args()
    if not args.video.exists():
        die(f"{args.video} does not exist")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.glob("*.png")):
        die(f"{args.out} already holds frames; delete it to decode again")

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-of",
            "json",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            str(args.video),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    times = [float(f["best_effort_timestamp_time"]) for f in json.loads(probe.stdout)["frames"]]
    stop = len(times) if args.count is None else min(len(times), args.start + args.count)
    times = times[args.start : stop]
    if not times:
        die("no frames in that range")

    # passthrough: no frame is dropped, duplicated or retimed.
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(args.video),
            "-map",
            "0:v:0",
            "-vf",
            f"trim=start_frame={args.start}:end_frame={stop}",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-start_number",
            "0",
            str(args.out / "%06d.png"),
        ],
        check=True,
    )
    files = sorted(args.out.glob("*.png"))
    if len(files) != len(times):
        die(f"ffmpeg wrote {len(files)} frames but ffprobe listed {len(times)}")
    if any(b <= a for a, b in zip(times, times[1:], strict=False)):
        die("timestamps are not increasing")

    height, width = cv2.imread(str(files[0])).shape[:2]
    save_json(
        args.out / "frames.json",
        {
            "width": width,
            "height": height,
            "undistorted": False,
            "source": args.video.name,
            "frames": [
                {"i": i, "t": t, "file": f.name}
                for i, (t, f) in enumerate(zip(times, files, strict=True))
            ],
        },
    )
    print(f"{len(files)} frames, {width}x{height}, {times[-1] - times[0]:.2f} s")


if __name__ == "__main__":
    main()
