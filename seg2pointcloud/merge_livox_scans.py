#!/usr/bin/env python3
"""Register extracted Livox PCD scans into one odometry-frame map.

The PCD files are ASCII and contain per-point epoch timestamps. Each point is
transformed from livox_frame -> base_link (static TF) -> odom (interpolated
wheel/visual odometry). IMU angular velocity is loaded and reported as a
coverage/synchronization check; the odometry orientation is used for mapping
because it is already a fused pose estimate. This script does not perform
per-point inertial deskew.

Usage from repository root:
  python seg2pointcloud/merge_livox_scans.py
  python seg2pointcloud/merge_livox_scans.py --voxel-size 0.05
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXTRACT = ROOT / "public" / "gocart_extract" / "allnew"
DEFAULT_OUTPUT = ROOT / "seg2pointcloud" / "outputs" / "allnew_global_odom_covered.pcd"


def quat_to_rot(q):
    x, y, z, w = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm([x, y, z, w])
    if n == 0:
        raise ValueError("zero quaternion")
    x, y, z, w = np.asarray([x, y, z, w]) / n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def load_odom(path):
    records = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                msg = json.loads(row["message_json"])
                pose = msg["pose"]["pose"]
                p, q = pose["position"], pose["orientation"]
                records.append((int(row["timestamp_ns"]),
                                [p["x"], p["y"], p["z"]],
                                [q["x"], q["y"], q["z"], q["w"]]))
            except (ValueError, KeyError, TypeError):
                continue
    records.sort(key=lambda r: r[0])
    if len(records) < 2:
        raise RuntimeError(f"Need at least two valid odometry poses in {path}")
    return (np.array([r[0] for r in records], dtype=np.int64),
            np.array([r[1] for r in records], dtype=np.float64),
            np.array([r[2] for r in records], dtype=np.float64))


def load_imu_range(path):
    """Read timestamps and gyro values for coverage reporting."""
    times = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                msg = json.loads(row["message_json"])
                msg["angular_velocity"]
                times.append(int(row["timestamp_ns"]))
            except (ValueError, KeyError, TypeError):
                continue
    return (min(times), max(times), len(times)) if times else (None, None, 0)


def pose_at(t, times, positions, quats, max_gap_ns):
    i = bisect.bisect_left(times, t)
    if i == 0 or i == len(times):
        return None
    t0, t1 = int(times[i-1]), int(times[i])
    if t1 - t0 > max_gap_ns:
        return None
    a = (t - t0) / (t1 - t0)
    p = positions[i-1] * (1-a) + positions[i] * a
    q0, q1 = quats[i-1].copy(), quats[i].copy()
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + a * (q1-q0)
        q /= np.linalg.norm(q)
    else:
        theta = np.arccos(np.clip(dot, -1, 1))
        q = (np.sin((1-a)*theta)*q0 + np.sin(a*theta)*q1) / np.sin(theta)
    return p, q


def load_livox_extrinsic(path):
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                msg = json.loads(row["message_json"])
            except ValueError:
                continue
            for tr in msg.get("transforms", []):
                if tr.get("child_frame_id") == "livox_frame":
                    v, q = tr["transform"]["translation"], tr["transform"]["rotation"]
                    return quat_to_rot([q["x"], q["y"], q["z"], q["w"]]), np.array([v["x"], v["y"], v["z"]])
    raise RuntimeError("tf_static has no base_link -> livox_frame transform")


def read_ascii_pcd(path):
    with path.open("r", encoding="ascii") as f:
        fields = sizes = types = None
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Missing DATA header: {path}")
            parts = line.strip().split()
            if not parts:
                continue
            key = parts[0].upper()
            if key == "FIELDS": fields = parts[1:]
            elif key == "SIZE": sizes = [int(x) for x in parts[1:]]
            elif key == "TYPE": types = parts[1:]
            elif key == "DATA":
                if parts[1].lower() != "ascii":
                    raise ValueError(f"Only ASCII PCD is supported: {path}")
                break
        if not fields or not sizes or not types:
            raise ValueError(f"Incomplete PCD header: {path}")
        data = np.loadtxt(f, dtype=np.float64, ndmin=2)
    if data.shape[1] != len(fields):
        raise ValueError(f"PCD field count mismatch in {path}")
    return {name: data[:, i] for i, name in enumerate(fields)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, default=DEFAULT_EXTRACT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-odom-gap", type=float, default=0.25,
                        help="Discard points without bracketing odometry within this gap (seconds).")
    parser.add_argument("--voxel-size", type=float, default=0.05,
                        help="Map voxel size in meters; 0 disables voxel reduction.")
    args = parser.parse_args()
    extract = args.extract.resolve()
    times, positions, quats = load_odom(extract / "odom" / "data.csv")
    R_lb, t_lb = load_livox_extrinsic(extract / "tf_static" / "data.csv")
    imu = load_imu_range(extract / "livox" / "imu" / "data.csv")
    imu_start, imu_end, imu_count = imu

    # Voxel accumulators keep memory bounded and average point positions/intensity.
    sums, counts = {}, {}
    total, kept, skipped = 0, 0, 0
    cloud_files = sorted((extract / "pointclouds").glob("*.pcd"))
    if not cloud_files:
        raise FileNotFoundError(f"No PCD scans under {extract / 'pointclouds'}")
    max_gap_ns = int(args.max_odom_gap * 1e9)
    for scan in cloud_files:
        data = read_ascii_pcd(scan)
        needed = {"x", "y", "z", "timestamp"}
        if not needed.issubset(data):
            raise ValueError(f"{scan} needs fields x y z timestamp")
        pts = np.column_stack((data["x"], data["y"], data["z"])).astype(np.float64)
        stamps = np.rint(data["timestamp"]).astype(np.int64)
        valid = np.isfinite(pts).all(axis=1) & (np.linalg.norm(pts, axis=1) > 1e-5)
        total += len(pts)
        idxs = np.flatnonzero(valid)
        if not len(idxs):
            continue
        # The embedded Livox point timestamps provide the per-point acquisition time.
        point_times = stamps[idxs]
        right = np.searchsorted(times, point_times, side="left")
        inside = (right > 0) & (right < len(times))
        lo = np.clip(right - 1, 0, len(times)-1)
        hi = np.clip(right, 0, len(times)-1)
        gaps = times[hi] - times[lo]
        valid_pose = inside & (gaps > 0) & (gaps <= max_gap_ns)
        skipped += int((~valid_pose).sum())
        if not np.any(valid_pose):
            continue
        idxs = idxs[valid_pose]
        lo, hi = lo[valid_pose], hi[valid_pose]
        alpha = ((stamps[idxs] - times[lo]) / (times[hi] - times[lo])).astype(np.float64)
        q0, q1 = quats[lo].copy(), quats[hi].copy()
        dots = np.sum(q0*q1, axis=1)
        flip = dots < 0
        q1[flip] *= -1
        dots = np.abs(dots)
        near = dots > 0.9995
        qs = np.empty_like(q0)
        qs[near] = q0[near] + alpha[near, None] * (q1[near] - q0[near])
        far = ~near
        theta = np.arccos(np.clip(dots[far], -1, 1))
        qs[far] = (np.sin((1-alpha[far])*theta)[:, None]*q0[far] +
                   np.sin(alpha[far]*theta)[:, None]*q1[far]) / np.sin(theta)[:, None]
        qs /= np.linalg.norm(qs, axis=1)[:, None]
        # Vectorized quaternion rotation (xyzw), followed by the static Livox mount.
        p_base = pts[idxs] @ R_lb.T + t_lb
        qv, qw = qs[:, :3], qs[:, 3:4]
        uv = np.cross(qv, p_base)
        p_world = p_base + 2.0 * (qw * uv + np.cross(qv, uv))
        p_world += positions[lo] * (1-alpha[:, None]) + positions[hi] * alpha[:, None]
        intensity_all = data.get("intensity", np.zeros(len(pts)))
        vals = intensity_all[idxs]
        if args.voxel_size > 0:
            voxel_keys, inverse = np.unique(np.floor(p_world / args.voxel_size).astype(np.int64), axis=0, return_inverse=True)
        else:
            voxel_keys = np.arange(len(p_world))[:, None]
            inverse = np.arange(len(p_world))
        n = len(voxel_keys)
        grouped_xyz = np.zeros((n, 3), dtype=np.float64)
        grouped_intensity = np.zeros(n, dtype=np.float64)
        grouped_count = np.bincount(inverse, minlength=n)
        np.add.at(grouped_xyz, inverse, p_world)
        np.add.at(grouped_intensity, inverse, vals)
        for j, (xyz, intensity, count) in enumerate(zip(grouped_xyz, grouped_intensity, grouped_count)):
            key = tuple(voxel_keys[j])
            if key not in sums:
                sums[key] = [xyz, intensity, int(count)]
            else:
                sums[key][0] += xyz
                sums[key][1] += intensity
                sums[key][2] += int(count)
        kept += len(idxs)
        if len(cloud_files) < 100 or (len(sums) and len(sums) % 100 == 0):
            print(f"[{len(sums):,} map voxels] {scan.name}")

    if not sums:
        raise RuntimeError("No points had valid odometry. Check timestamps and odom coverage.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="ascii", newline="\n") as f:
        f.write("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n")
        f.write("FIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n")
        f.write(f"WIDTH {len(sums)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(sums)}\nDATA ascii\n")
        for xyz_sum, intensity_sum, count in sums.values():
            x, y, z = xyz_sum / count
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {intensity_sum/count:.4f}\n")
    print(f"Wrote {len(sums):,} points to {args.output}")
    print(f"Scans: {len(cloud_files):,}; raw points: {total:,}; unregistered points skipped: {skipped:,}")
    print(f"Odom samples: {len(times):,}; Livox IMU samples: {imu_count:,}; IMU time span: {imu_start} .. {imu_end}")
    print(f"Odom time span: {int(times[0])} .. {int(times[-1])} ns; scan filenames: {cloud_files[0].stem} .. {cloud_files[-1].stem}")
    if imu_end is not None and imu_end > int(times[-1]):
        print("WARNING: scans extend beyond odometry coverage. Those points were skipped; IMU alone cannot provide reliable global translation.")
    print("Output frame: odom. Odom orientation is used; IMU is reported for synchronization and is not separately integrated.")


if __name__ == "__main__":
    main()
