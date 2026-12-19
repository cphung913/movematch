"""Downloads TUM RGB-D sequences and lays them out like a clip.

uv run --project tools tools/tum.py fr3_structure_texture_far

Writes work/<name>/frames/frames.json, work/<name>/calibration.json and groundtruth.txt.
fr3 images are already undistorted; fr1 and fr2 go through undistort.py's OpenCV path with TUM's
published coefficients.
"""

import argparse
import os
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from calibrate import calibration_dict, undistort_maps
from formats import die, save_json

ROOT = Path(__file__).resolve().parent.parent
URL = "https://cvg.cit.tum.de/rgbd/dataset/freiburg{n}/{folder}.tgz"
SEQUENCES = {
    "fr3_structure_texture_far": "rgbd_dataset_freiburg3_structure_texture_far",
    "fr3_long_office_household": "rgbd_dataset_freiburg3_long_office_household",
    "fr1_xyz": "rgbd_dataset_freiburg1_xyz",
    "fr2_xyz": "rgbd_dataset_freiburg2_xyz",
}
# https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats (RGB camera)
INTRINSICS = {
    "1": ([517.3, 516.5, 318.6, 255.3], [0.2624, -0.9531, -0.0054, 0.0026, 1.1633]),
    "2": ([520.9, 521.0, 325.1, 249.7], [0.2312, -0.7849, -0.0033, -0.0001, 0.9172]),
    "3": ([535.4, 539.2, 320.1, 247.6], [0.0, 0.0, 0.0, 0.0, 0.0]),
}


def fetch(name, data):
    folder = SEQUENCES[name]
    if (data / folder / "rgb.txt").exists():
        return data / folder
    data.mkdir(parents=True, exist_ok=True)
    archive = data / f"{folder}.tgz"
    if not archive.exists():
        url = URL.format(n=name[2], folder=folder)
        print(f"downloading {url}")
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(url) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
        partial.rename(archive)
    with tarfile.open(archive) as tar:
        tar.extractall(data, filter="data")
    return data / folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", choices=SEQUENCES)
    parser.add_argument("--data", type=Path, default=ROOT / "data/tum")
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    args = parser.parse_args()

    source = fetch(args.sequence, args.data)
    out = args.work / args.sequence
    (out / "frames").mkdir(parents=True, exist_ok=True)
    rows = [r.split() for r in (source / "rgb.txt").read_text().splitlines() if r[:1] != "#"]
    images = [(float(t), source / f) for t, f in rows]
    if not images:
        die(f"{source}/rgb.txt lists no images")
    height, width = cv2.imread(str(images[0][1])).shape[:2]

    (fx, fy, cx, cy), dist = INTRINSICS[args.sequence[2]]
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    frames = []
    maps = undistort_maps(k, dist, width, height) if any(dist) else None
    for i, (t, path) in enumerate(images):
        if maps:
            file = f"{i:06d}.png"
            image = cv2.remap(cv2.imread(str(path)), *maps, cv2.INTER_LINEAR)
            cv2.imwrite(str(out / "frames" / file), image)
        else:
            file = os.path.relpath(path, out / "frames")
        frames.append({"i": i, "t": t, "file": file})
    save_json(
        out / "frames/frames.json",
        {
            "width": width,
            "height": height,
            "undistorted": True,
            "source": args.sequence,
            "frames": frames,
        },
    )
    save_json(
        out / "calibration.json", calibration_dict(width, height, k, dist, source="TUM published")
    )
    shutil.copy(source / "groundtruth.txt", out / "groundtruth.txt")
    subprocess.run(["evo_traj", "tum", str(out / "groundtruth.txt")], check=True)
    print(f"{len(frames)} frames in {out}")


if __name__ == "__main__":
    main()
