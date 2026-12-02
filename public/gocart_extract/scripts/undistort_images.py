"""Undistort left/right camera images using intrinsics parsed from ZED camera_info CSVs."""
import csv
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent.parent / "allnew"
LIMIT = 1530  # test batch size

CAMERAS = {
    "left": BASE / "zed_left" / "zed_lean_camera_node" / "rgb" / "camera_info" / "data.csv",
    "right": BASE / "zed_right" / "zed_lean_camera_node" / "rgb" / "camera_info" / "data.csv",
}


def parse_camera_info(csv_path: Path):
    """Read the first camera_info row and extract K, D, R, P."""
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        row = next(reader)
    msg = json.loads(row["message_json"])
    k = np.array([float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", msg["k"])]).reshape(3, 3)
    d = np.array([float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", msg["d"])], dtype=np.float64)
    r = np.array([float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", msg["r"])]).reshape(3, 3)
    p = np.array([float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", msg["p"])])
    return msg["height"], msg["width"], k, d, r, p


def main():
    for side, csv_path in CAMERAS.items():
        if not csv_path.exists():
            print(f"[WARN] missing camera_info for {side}: {csv_path}")
            continue
        h, w, K, D, R, P = parse_camera_info(csv_path)
        out_dir = BASE / "images" / "undistorted" / side
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{side}] {w}x{h}")
        print(f"[{side}] K=\n{K}")
        print(f"[{side}] D={D}")

        map1, map2 = cv2.initUndistortRectifyMap(K, D, R, K, (w, h), cv2.CV_32FC1)

        in_dir = BASE / "images" / side
        files = sorted(in_dir.glob("*.png"))[:LIMIT]
        for f in files:
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if img is None:
                print(f"[WARN] failed to read {f.name}")
                continue
            und = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
            cv2.imwrite(str(out_dir / f.name), und)
        print(f"[{side}] saved {len(files)} undistorted images to {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
