#!/usr/bin/env python3
"""Checks which library each part of the C++ tree touches. Standard library only.

1. Includes: files under a target-named directory (core, io, export, ba_ceres, frontend)
   may include only that target's libraries. Anything in include/ or src/ outside such a
   directory gets core's rule.
2. OpenCV geometry: non-test code may call a cv:: geometry function only if
   opencv_geometry_allowlist.txt lists that file and function.

--strict also fails on allowlist entries that no code uses.
"""

import argparse
import re
import sys
from pathlib import Path

FORBIDDEN = {
    "core": {"opencv2", "ceres", "nlohmann"},
    "export": {"opencv2", "ceres", "nlohmann"},
    "io": {"opencv2", "ceres"},
    "ba_ceres": {"opencv2"},
    "frontend": {"ceres"},
    "apps": set(),
}
SUFFIXES = {".h", ".hpp", ".cpp", ".cc", ".inl"}
GEOMETRY = """
    Rodrigues calibrateCamera calibrateCameraExtended calibrateCameraRO composeRT
    computeCorrespondEpilines correctMatches decomposeEssentialMat decomposeHomographyMat
    decomposeProjectionMatrix estimateAffine2D estimateAffine3D estimateAffinePartial2D
    estimateTranslation2D estimateTranslation3D filterHomographyDecompByVisibleRefpoints
    findEssentialMat findFundamentalMat findHomography getOptimalNewCameraMatrix
    initCameraMatrix2D initUndistortRectifyMap projectPoints recoverPose sampsonDistance
    solveP3P solvePnP solvePnPGeneric solvePnPRansac solvePnPRefineLM solvePnPRefineVVS
    stereoCalibrate stereoRectify triangulatePoints undistort undistortImagePoints
    undistortPoints
""".split()
COMMENT_OR_STRING = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"', re.S)
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.M)


def strip(text):
    """Blanks out comments and strings, keeping line numbers."""
    return COMMENT_OR_STRING.sub(lambda m: "\n" * m.group().count("\n") or " ", text)


def line_of(text, pos):
    return text.count("\n", 0, pos) + 1


def target_of(path):
    return next((p for p in path.parts[:-1] if p in FORBIDDEN), "core")


def geometry_calls(code):
    names = "|".join(GEOMETRY)
    yield from re.finditer(rf"\bcv\s*::\s*({names})\b", code)
    if re.search(r"\busing\s+namespace\s+cv\b", code):
        yield from re.finditer(rf"(?<![\w:.>])({names})\s*\(", code)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    entries = (args.root / "tools/opencv_geometry_allowlist.txt").read_text().splitlines()
    allowed = {tuple(e.split("#")[0].split()) for e in entries if e.split("#")[0].strip()}
    used, errors, count = set(), [], 0

    for top in ("include", "src", "apps"):
        for path in sorted((args.root / top).rglob("*")):
            if path.suffix not in SUFFIXES:
                continue
            count += 1
            rel, text = path.relative_to(args.root), path.read_text()
            target = target_of(rel)
            commentless = re.sub(r"//[^\n]*", "", text)
            for m in INCLUDE.finditer(commentless):
                library = m.group(1).split("/")[0]
                if library in FORBIDDEN[target]:
                    line = line_of(commentless, m.start(1))
                    errors.append(f"{rel}:{line}: {target} code may not include {library}")
            code = strip(text)
            for m in geometry_calls(code):
                key = (path.name, m.group(1))
                used.add(key)
                if key not in allowed:
                    line = line_of(code, m.start())
                    errors.append(f"{rel}:{line}: cv::{m.group(1)} is not on the allowlist")

    if args.strict:
        errors += [f"allowlist: {f} {n} is unused" for f, n in sorted(allowed - used)]
    print("\n".join(errors) if errors else f"boundaries ok ({count} C++ files)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
