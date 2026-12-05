"""IPM BEV with segmentation + lidar: road mask, obstacles, combined mosaic.

Extends `ipm_map` with two data sources from the same extract:

- `images/segmented/left` road masks (1:1 with the images): each mask is IPM
  warped like the color frames and blended into a road-probability BEV.
- `pointclouds` Livox scans (no ZED depth stream in this extract): the scan
  nearest each frame is deskewed with the embedded per-point timestamps,
  transformed livox -> base -> odom, its ground datum estimated from a
  2-10 m ring, then split into ground cells and obstacle cells by height.

Outputs (in this folder): `bev_road_map.png`, `bev_obstacle_map.png`,
`bev_map_combined.png`.
"""

from __future__ import annotations

import argparse
import bisect
from pathlib import Path

import cv2
import numpy as np

import ipm_map as M

ROAD_PCT = 0.5          # road-probability threshold for the overlay
GROUND_BAND = 0.15      # |h| inside this band counts as ground
OBST_MIN_H = 0.20       # obstacles start above this height
OBST_MAX_H = 3.0        # and below this
PCD_RANGE_M = 30.0      # keep lidar points inside this horizontal radius
RING = (2.0, 10.0)      # ring used to estimate the per-scan ground datum
MAX_ODOM_GAP = 0.45     # per-point deskew bracketing limit (s; /odom is ~3.3 Hz)


def read_ascii_pcd(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="ascii") as f:
        fields = None
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"missing DATA header: {path}")
            parts = line.strip().split()
            if parts and parts[0].upper() == "FIELDS":
                fields = parts[1:]
            elif parts and parts[0].upper() == "DATA":
                if parts[1].lower() != "ascii":
                    raise ValueError(f"only ASCII PCD supported: {path}")
                break
        data = np.loadtxt(f, dtype=np.float64, ndmin=2)
    if data.shape[1] != len(fields):
        raise ValueError(f"PCD field count mismatch in {path}")
    return {name: data[:, i] for i, name in enumerate(fields)}


def slerp_vec(q0: np.ndarray, q1: np.ndarray, u: np.ndarray) -> np.ndarray:
    dot = np.sum(q0 * q1, axis=1)
    q1 = np.where((dot < 0.0)[:, None], -q1, q1)
    dot = np.abs(dot)
    th = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_th = np.sin(th)
    small = sin_th < 1e-6
    w0 = np.where(small, 1.0 - u, np.sin((1.0 - u) * th) / np.where(small, 1.0, sin_th))
    w1 = np.where(small, u, np.sin(u * th) / np.where(small, 1.0, sin_th))
    q = w0[:, None] * q0 + w1[:, None] * q1
    return q / np.linalg.norm(q, axis=1, keepdims=True)


class OdomVec(M.Odom):
    """Vectorized bracketing pose lookup for many timestamps (clamped)."""

    def at_many(self, lo: np.ndarray, hi: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xyz = (1 - u)[:, None] * self.xyz[lo] + u[:, None] * self.xyz[hi]
        quat = slerp_vec(self.quat[lo], self.quat[hi], u)
        return xyz, quat


def lidar_to_odom(
    path: Path,
    R_lb: np.ndarray,
    t_lb: np.ndarray,
    odom: OdomVec,
) -> np.ndarray | None:
    """Livox scan -> deskewed odom points (n, 3); None if no pose coverage."""
    d = read_ascii_pcd(path)
    pts = np.column_stack((d["x"], d["y"], d["z"])).astype(np.float64)
    stamps = np.rint(d["timestamp"]).astype(np.int64) * 1e-9
    ok = np.isfinite(pts).all(axis=1) & (np.linalg.norm(pts, axis=1) > 1e-5)
    ok &= (stamps >= odom.t[0]) & (stamps <= odom.t[-1])
    pts, stamps = pts[ok], stamps[ok]
    if len(pts) == 0:
        return None
    right = np.searchsorted(odom.t, stamps, side="left")
    inside = (right > 0) & (right < len(odom.t))
    lo = np.clip(right - 1, 0, len(odom.t) - 1)
    hi = np.clip(right, 0, len(odom.t) - 1)
    gap = odom.t[hi] - odom.t[lo]
    keep = inside & (gap > 0) & (gap <= MAX_ODOM_GAP)
    if not np.any(keep):
        return None
    pts, lo, hi = pts[keep], lo[keep], hi[keep]
    u = ((stamps[keep] - odom.t[lo]) / np.maximum(gap[keep], 1e-9)).astype(np.float64)
    xyz, quat = odom.at_many(lo, hi, u)
    R_ob = np.stack([M.quat_to_rot(*q) for q in quat])
    pb = (R_lb @ pts.T).T + t_lb
    return np.einsum("nij,nj->ni", R_ob, pb) + xyz


def stamp_pcd(
    po: np.ndarray,
    cart: np.ndarray,
    grid: M.Mosaic,
    obst_h: np.ndarray,
    obst_n: np.ndarray,
    ground_n: np.ndarray,
) -> None:
    """Classify odom points by height and rasterize ground/obstacle cells."""
    xy = po[:, :2] - cart[:2]
    r = np.linalg.norm(xy, axis=1)
    ring = (r > RING[0]) & (r < RING[1])
    if int(ring.sum()) < 50:
        return
    z_g = float(np.percentile(po[ring, 2], 10.0))
    h = po[:, 2] - z_g
    keep = (r < PCD_RANGE_M) & np.isfinite(h)
    rr, cc = grid.cell(po[:, 0], po[:, 1])
    inside = keep & (rr >= 0) & (rr < grid.n_rows) & (cc >= 0) & (cc < grid.n_cols)
    if not np.any(inside):
        return
    flat = (rr[inside] * grid.n_cols + cc[inside]).astype(np.int64)
    hh = h[inside]
    ground = np.abs(hh) < GROUND_BAND
    np.add.at(ground_n.reshape(-1), flat[ground], 1.0)
    obst = (hh >= OBST_MIN_H) & (hh <= OBST_MAX_H)
    if np.any(obst):
        np.maximum.at(obst_h.reshape(-1), flat[obst], hh[obst])
        np.add.at(obst_n.reshape(-1), flat[obst], 1.0)


def render(
    grid: M.Mosaic,
    road_hits: np.ndarray,
    obst_h: np.ndarray,
    obst_n: np.ndarray,
    ground_n: np.ndarray,
    args,
) -> None:
    count = grid.count
    obs = count > 0
    road = np.zeros((grid.n_rows, grid.n_cols), np.float32)
    valid = road_hits > 0
    road[valid] = road_hits[valid] / count[valid]
    obst = obst_n >= 2

    def crop(mask: np.ndarray) -> tuple[int, int, int, int]:
        rr, cc = np.nonzero(mask)
        for x, y in grid.path_xy:
            rr = np.append(rr, int(round((grid.xmax - x) / grid.res)))
            cc = np.append(cc, int(round((grid.ymax - y) / grid.res)))
        if rr.size == 0:
            return 0, grid.n_rows, 0, grid.n_cols
        pad = 20
        return (
            max(0, int(rr.min()) - pad), min(grid.n_rows, int(rr.max()) + pad),
            max(0, int(cc.min()) - pad), min(grid.n_cols, int(cc.max()) + pad),
        )

    hit_any = obs | valid | (ground_n > 0) | obst
    r0, r1, c0, c1 = crop(hit_any)
    scale = 2

    road_vis = np.zeros((grid.n_rows, grid.n_cols, 3), np.uint8)
    road_vis[obs, 1] = (road[obs] * 255).astype(np.uint8)
    road_vis = road_vis[r0:r1, c0:c1]
    cv2.imwrite(
        str(args.out / "bev_road_map.png"),
        cv2.resize(road_vis, ((c1 - c0) * scale, (r1 - r0) * scale), interpolation=cv2.INTER_NEAREST),
    )

    ob_vis = np.full((grid.n_rows, grid.n_cols, 3), 28, np.uint8)
    ob_vis[ground_n > 0] = (90, 90, 90)
    hh = np.clip(obst_h / OBST_MAX_H, 0.0, 1.0)
    turbo = cv2.applyColorMap((hh * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    ob_vis[obst] = turbo[obst]
    ob_vis = ob_vis[r0:r1, c0:c1]
    cv2.imwrite(
        str(args.out / "bev_obstacle_map.png"),
        cv2.resize(ob_vis, ((c1 - c0) * scale, (r1 - r0) * scale), interpolation=cv2.INTER_NEAREST),
    )

    bgr = np.zeros((grid.n_rows, grid.n_cols, 3), np.uint8)
    mean = grid.sum[obs] / count[obs][:, None]
    bgr[obs] = np.clip(mean, 0, 255).astype(np.uint8)
    bgr = bgr.astype(np.float32) * 0.55
    road_overlay = (road > ROAD_PCT) & obs
    bgr[road_overlay] = bgr[road_overlay] * 0.4 + np.float32([0, 140, 0]) * 0.6
    bgr[obst] = turbo[obst].astype(np.float32)
    bgr = bgr.astype(np.uint8)[r0:r1, c0:c1]
    vis = cv2.resize(bgr, ((c1 - c0) * scale, (r1 - r0) * scale), interpolation=cv2.INTER_NEAREST)
    for x, y in grid.path_xy:
        c = int(round((grid.ymax - y) / grid.res) - c0) * scale
        r = int(round((grid.xmax - x) / grid.res) - r0) * scale
        if 0 <= r < vis.shape[0] and 0 <= c < vis.shape[1]:
            cv2.circle(vis, (c, r), 2, (0, 255, 0), -1)
    cv2.imwrite(str(args.out / "bev_map_combined.png"), vis)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=M.DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--res", type=float, default=0.10)
    ap.add_argument("--fwd-min", type=float, default=0.3)
    ap.add_argument("--fwd-max", type=float, default=14.0)
    ap.add_argument("--lat", type=float, default=8.0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--pcd-tol", type=float, default=0.2, help="max image-scan time gap (s)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    root = args.root
    stems = sorted(p for p in (root / "images" / "left").iterdir() if p.suffix.lower() in M.IMAGE_SUFFIXES)
    mask_dir = root / "images" / "segmented" / "left"
    fx, fy, cx, cy, w, h = M.load_camera_info(
        root / "zed_left" / "zed_lean_camera_node" / "rgb" / "camera_info" / "data.csv"
    )
    tf = M.load_tf_static(root / "tf_static" / "data.csv")
    mount = tf.get("zedxgs_left_camera_link") or next(
        (v for k, v in tf.items() if "left_camera_link" in k), None
    )
    livox = tf.get("livox_frame")
    R_lb = M.quat_to_rot(*livox["q"])
    t_lb = np.asarray(livox["t"], dtype=np.float64)
    base = tf.get("base_link")
    base_h = float(base["t"][2]) if base is not None else 0.1
    R_bc = M.quat_to_rot(*mount["q"]) @ M._URDF_LINK_FLIP
    t_bc = np.asarray(mount["t"], dtype=np.float64)

    odom = OdomVec(root / "odom" / "data.csv")
    xy = odom.xyz[:, :2]
    margin_m = 5.0
    grid = M.Mosaic(
        args.res,
        xy[:, 0].min() - margin_m, xy[:, 0].max() + margin_m,
        xy[:, 1].min() - margin_m, xy[:, 1].max() + margin_m,
    )
    road_hits = np.zeros((grid.n_rows, grid.n_cols), np.float32)
    obst_h = np.zeros((grid.n_rows, grid.n_cols), np.float32)
    obst_n = np.zeros((grid.n_rows, grid.n_cols), np.float32)
    ground_n = np.zeros((grid.n_rows, grid.n_cols), np.float32)

    pcds = sorted((root / "pointclouds").glob("*.pcd"))
    pcd_t = np.array([M.stamp_seconds(p.stem) for p in pcds])
    print(
        f"{len(stems)} frames, {len(pcds)} scans, map {grid.n_rows}x{grid.n_cols} @ {args.res:.2f} m"
    )

    n = len(stems) if args.max_frames is None else min(len(stems), args.max_frames)
    scan_cache: tuple[float, np.ndarray | None] | None = None
    skipped = 0
    for idx in range(n):
        stem_path = stems[idx]
        t = M.stamp_seconds(stem_path.stem)
        if t > odom.t[-1] or t < odom.t[0]:
            skipped += 1
            continue
        xyz, quat, yaw = odom.at(t)
        R_ob = M.quat_to_rot(*quat)
        R_c = R_ob @ R_bc
        t_c = xyz + R_ob @ t_bc
        z_ground = float(xyz[2]) - base_h

        bgr = cv2.imread(str(stem_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        u, v, xw, yw, ok = M.project_window(
            float(xyz[0]), float(xyz[1]), z_ground, yaw, R_c, t_c,
            fx, fy, cx, cy, (args.fwd_min, args.fwd_max), args.lat, args.res, 8, 0.42,
            bgr.shape[:2],
        )
        map_x, map_y = u.astype(np.float32), v.astype(np.float32)
        patch = cv2.remap(bgr, map_x, map_y, cv2.INTER_NEAREST, borderValue=0)
        patch[~ok] = 0
        rr, cc = grid.cell(xw, yw)
        inside = ok & (rr >= 0) & (rr < grid.n_rows) & (cc >= 0) & (cc < grid.n_cols)
        flat_idx = (rr[inside] * grid.n_cols + cc[inside]).astype(np.int64)
        grid.add(patch, xw, yw, ok)
        grid.path_xy.append((float(xyz[0]), float(xyz[1])))

        mask = cv2.imread(str(mask_dir / f"{stem_path.stem}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is not None and mask.shape[:2] == bgr.shape[:2]:
            mpatch = (cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST, borderValue=0) > 0)
            np.add.at(road_hits.reshape(-1), flat_idx, mpatch[inside].astype(np.float32))

        if scan_cache is None or abs(t - scan_cache[0]) > args.pcd_tol:
            k = bisect.bisect_left(pcd_t, t)
            cand = [c for c in (k - 1, k) if 0 <= c < len(pcd_t)]
            best = min(cand, key=lambda c: abs(pcd_t[c] - t), default=None)
            if best is not None and abs(pcd_t[best] - t) <= args.pcd_tol:
                scan_cache = (pcd_t[best], lidar_to_odom(pcds[best], R_lb, t_lb, odom))
            else:
                scan_cache = (t, None)
        if scan_cache[1] is not None:
            stamp_pcd(scan_cache[1], xyz, grid, obst_h, obst_n, ground_n)

        if (idx + 1) % 100 == 0 or idx + 1 == n:
            print(f"[{idx + 1}/{n}] road cells {int((road_hits > 0).sum())}, "
                  f"obst cells {int((obst_n > 0).sum())}, ground cells {int((ground_n > 0).sum())}")

    render(grid, road_hits, obst_h, obst_n, ground_n, args)
    print(
        f"wrote bev_road_map.png, bev_obstacle_map.png, bev_map_combined.png "
        f"({skipped} frames skipped outside the /odom span)"
    )


if __name__ == "__main__":
    main()
