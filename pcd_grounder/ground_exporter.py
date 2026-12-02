#!/usr/bin/env python3
"""Estimate locally planar ground and conservative candidate drivable points in a PLY."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from plyfile import PlyData, PlyElement
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.ndimage import binary_closing
from scipy import ndimage


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('input', type=Path, help='Input PLY point cloud (never modified)')
    p.add_argument('--output-dir', type=Path, default=Path('./pcd_grounder/outputs'), help='Directory for new exports')
    p.add_argument('--up-axis', choices=('x', 'y', 'z'), default='z', help='Positive vertical coordinate')
    p.add_argument('--ground-distance', type=float, default=0.18, help='Maximum vertical distance from local ground plane, in input units')
    p.add_argument('--ground-max-slope', type=float, default=math.degrees(math.atan(.35)), help='Maximum ground plane slope in degrees')
    p.add_argument('--cell-size', type=float, default=1.0, help='Low elevation seed grid size in input units')
    p.add_argument('--tile-size', type=float, default=8.0, help='Local RANSAC tile width in input units')
    p.add_argument('--drive-cell-size', type=float, default=0.5, help='Candidate-drivability grid width in input units')
    p.add_argument('--drive-max-slope', type=float, default=10.0, help='Maximum candidate local slope in degrees')
    p.add_argument('--drive-max-roughness', type=float, default=0.08, help='Maximum standard deviation of plane residual in a cell, input units')
    p.add_argument('--drive-min-points', type=int, default=3, help='Minimum ground points per candidate cell')
    p.add_argument('--drive-max-height-jump', type=float, default=0.10, help='Maximum slope-adjusted height jump between adjacent populated cells, in input units; 0 disables')
    p.add_argument('--obstacle-clearance', type=float, default=0.75, help='Horizontal center-to-center obstacle-cell clearance in input units; 0 disables clearance (not a vehicle safety margin)')
    p.add_argument('--obstacle-min-height', type=float, default=0.25, help='Minimum obstacle height above nearby ground in input units')
    p.add_argument('--obstacle-max-height', type=float, default=2.0, help='Maximum obstacle height above nearby ground in input units')
    p.add_argument('--obstacle-min-points', type=int, default=3, help='Minimum non-ground points in an obstacle cell')
    p.add_argument('--png-resolution', type=int, default=2048, help='Pixels on the PNG longest side; aspect ratio is preserved')
    p.add_argument('--topdown-min-cluster', type=int, default=6, help='Minimum top-down cells per connected drivable region; smaller blobs are removed as outliers')
    p.add_argument('--topdown-close-cells', type=int, default=2, help='Top-down closing radius in cells; bridges nearby green regions and fills black stripes between them')
    p.add_argument('--topdown-max-hole', type=int, default=0, help='Maximum enclosed hole area in top-down cells to fill; 0 fills every hole fully enclosed by drivable cells')
    p.add_argument('--topdown-smooth-iterations', type=int, default=2, help='Boundary smoothing passes for the top-down PNG; 0 keeps blocky cell edges')
    p.add_argument('--preview-fill-radius', type=float, default=0, help='Optional gap closing radius in input units for a SEPARATE cosmetic preview only; never changes candidates')
    p.add_argument('--height-preview', action='store_true', help='Export a separate two-sided estimated-height visualization; inferred points are NOT drivable or collision geometry')
    p.add_argument('--height-preview-max-gap', type=float, default=2.0, help='Maximum missing-ground gap width for height-preview in input units')
    p.add_argument('--height-preview-max-jump', type=float, default=0.10, help='Maximum side-to-side and local support height difference for height-preview in input units')
    p.add_argument('--height-preview-max-slope', type=float, default=10.0, help='Maximum support and bridge slope for height-preview in degrees')
    p.add_argument('--height-preview-min-points', type=int, default=3, help='Minimum observed ground points in each preview support cell')
    p.add_argument('--height-preview-max-spread', type=float, default=0.08, help='Maximum ground height interquartile range in each preview support cell, input units')
    p.add_argument('--ego-mask-config', type=Path, default=None, help='Opt-in measured sensor-frame ego box for UNFUSED per-return PLY with sensor coordinates, per-point world poses and provenance fields; never for a fused XYZ map')
    p.add_argument('--seed', type=int, default=42, help='RANSAC random seed')
    return p


def validate(a):
    for name in ('ground_distance', 'cell_size', 'tile_size', 'drive_cell_size', 'drive_max_roughness'):
        if getattr(a, name) <= 0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    if not 0 <= a.drive_max_slope <= a.ground_max_slope < 89:
        raise ValueError('Require 0 <= drive-max-slope <= ground-max-slope < 89 degrees')
    if a.drive_max_height_jump < 0 or a.preview_fill_radius < 0 or a.preview_fill_radius > 20 * a.drive_cell_size:
        raise ValueError('Height jump and preview radius must be nonnegative; preview radius must be at most 20 cells')
    if a.topdown_min_cluster < 1 or a.topdown_close_cells < 0 or a.topdown_max_hole < 0 or a.topdown_smooth_iterations < 0:
        raise ValueError('Require topdown-min-cluster >= 1 and topdown-close-cells, topdown-max-hole, topdown-smooth-iterations >= 0')
    if a.height_preview and (not all(np.isfinite(x) for x in (a.height_preview_max_gap, a.height_preview_max_jump, a.height_preview_max_slope, a.height_preview_max_spread))
            or not 0 < a.height_preview_max_gap <= 20 * a.drive_cell_size
            or a.height_preview_max_jump <= 0 or a.height_preview_max_spread <= 0
            or not 0 <= a.height_preview_max_slope < 89 or a.height_preview_min_points < 1):
        raise ValueError('Invalid height-preview gap, jump, spread, slope or support; gap must be at most 20 cells')
    if a.obstacle_clearance < 0 or not 0 <= a.obstacle_min_height < a.obstacle_max_height:
        raise ValueError('Invalid obstacle clearance or height range')
    if min(a.drive_min_points, a.obstacle_min_points) < 1 or not 2 <= a.png_resolution <= 16384:
        raise ValueError('Point minimums must be >= 1 and PNG resolution must be between 2 and 16384')


def ego_return_mask(v, config_path):
    """Mask self returns only with explicit per-return provenance and measured bounds.

    PLY world xyz and sensor xyz must agree with each return's world-from-sensor
    pose. Config measurements and provenance are user attestations, not facts
    this check can independently establish. Fused/voxelized XYZ is not eligible.
    """
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise ValueError('Ego config must be a JSON object')
    if config.get('per_return_unfused') is not True or config.get('bounds_measured') is not True:
        raise ValueError('Ego filtering requires per_return_unfused=true and bounds_measured=true attestations')
    if not all(isinstance(config.get(k), str) and config[k].strip() for k in ('sensor_frame', 'world_frame')):
        raise ValueError('Ego config must name sensor_frame and world_frame')
    required = ('sensor_x', 'sensor_y', 'sensor_z', 'pose_x', 'pose_y', 'pose_z',
                'pose_qx', 'pose_qy', 'pose_qz', 'pose_qw', 'scan_id', 'timestamp')
    missing = [k for k in required if k not in v.dtype.names]
    if missing:
        raise ValueError('Ego filtering requires per-return provenance fields: ' + ', '.join(missing))
    try:
        lo = np.asarray(config['sensor_bounds_min'], dtype=np.float64)
        hi = np.asarray(config['sensor_bounds_max'], dtype=np.float64)
        tol = float(config['max_transform_error'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Ego config needs measured sensor_bounds_min/max and max_transform_error') from exc
    if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo >= hi):
        raise ValueError('Ego sensor bounds must be finite 3D min/max vectors with min < max')
    if not np.isfinite(tol) or not 0 < tol <= 0.05:
        raise ValueError('max_transform_error must be positive and at most 0.05 input units')
    mask = np.zeros(len(v), dtype=bool)
    max_error = 0.0
    for start in range(0, len(v), 250000):
        stop = min(start + 250000, len(v)); part = v[start:stop]
        sensor = np.column_stack([part[k] for k in required[:3]]).astype(np.float64)
        translation = np.column_stack([part[k] for k in required[3:6]]).astype(np.float64)
        q = np.column_stack([part[k] for k in required[6:10]]).astype(np.float64)
        provenance = np.column_stack([part['scan_id'], part['timestamp']]).astype(np.float64)
        world = np.column_stack([part[k] for k in ('x', 'y', 'z')]).astype(np.float64)
        if not all(np.isfinite(x).all() for x in (sensor, translation, q, provenance, world)):
            raise ValueError('Ego filtering requires finite per-return coordinates, poses and provenance')
        if np.any(provenance[:, 0] < 0) or np.any(provenance[:, 0] != np.floor(provenance[:, 0])) or np.any(provenance[:, 1] <= 0):
            raise ValueError('Ego filtering requires nonnegative integer scan_id and positive timestamp')
        norms = np.linalg.norm(q, axis=1)
        if np.any(np.abs(norms - 1) > 1e-3):
            raise ValueError('Ego filtering requires unit world-from-sensor pose quaternions')
        q = q / norms[:, None]; uv = np.cross(q[:, :3], sensor)
        reconstructed = sensor + 2 * (q[:, 3:4] * uv + np.cross(q[:, :3], uv)) + translation
        errors = np.linalg.norm(reconstructed - world, axis=1)
        max_error = max(max_error, float(errors.max(initial=0)))
        if np.any(errors > tol):
            raise ValueError('Sensor coordinates and per-return poses do not reproduce PLY world xyz within tolerance')
        mask[start:stop] = np.all((sensor >= lo) & (sensor <= hi), axis=1)
    return mask, {'enabled': True, 'sensor_frame': config['sensor_frame'], 'world_frame': config['world_frame'],
                  'removed_returns': int(mask.sum()), 'max_transform_error_observed': max_error,
                  'provenance_and_bounds': 'user-attested, not independently verified'}


def segment(xyz, a):
    n = len(xyz)
    grid = np.floor(xyz[:, :2] / a.cell_size).astype(np.int64)
    order = np.lexsort((xyz[:, 2], grid[:, 1], grid[:, 0]))
    g = grid[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.any(g[1:] != g[:-1], axis=1))]
    counts = np.diff(np.r_[starts, n]); valid = counts >= 5
    starts, counts = starts[valid], counts[valid]
    ids = order[starts + np.minimum(counts - 1, np.floor(counts * .10).astype(int))]
    seed = xyz[ids].astype(np.float64)
    del grid, order, g, ids
    if len(seed) < 18:
        raise ValueError('Not enough populated ground seed cells; try a smaller cell size or a denser cloud')
    tree = cKDTree(seed[:, :2]); tiles = np.unique(np.floor(seed[:, :2] / a.tile_size).astype(int), axis=0)
    rng = np.random.default_rng(a.seed); models = []
    max_grad = math.tan(math.radians(a.ground_max_slope))
    for tile in tiles:
        center = (tile + .5) * a.tile_size
        inds = tree.query_ball_point(center, .875 * a.tile_size, p=np.inf)
        pts = seed[inds]
        if len(pts) < 18: continue
        xy = pts[:, :2] - center; z = pts[:, 2]; m = len(pts)
        trip = rng.integers(0, m, (600, 3))
        A = xy[trip[:, 1]] - xy[trip[:, 0]]; B = xy[trip[:, 2]] - xy[trip[:, 0]]
        dz1 = z[trip[:, 1]] - z[trip[:, 0]]; dz2 = z[trip[:, 2]] - z[trip[:, 0]]
        det = A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]; ok = np.abs(det) > 2.0 * a.cell_size ** 2
        det = np.where(ok, det, 1.0); ax = (dz1 * B[:, 1] - dz2 * A[:, 1]) / det; by = (A[:, 0] * dz2 - B[:, 0] * dz1) / det
        ok &= (ax * ax + by * by) <= max_grad ** 2
        cz = z[trip[:, 0]] - ax * xy[trip[:, 0], 0] - by * xy[trip[:, 0], 1]
        ix = np.flatnonzero(ok)
        if not len(ix): continue
        diff = z[None, :] - (ax[ix, None] * xy[:, 0] + by[ix, None] * xy[:, 1] + cz[ix, None])
        scores = (np.abs(diff) < a.ground_distance * 1.11).sum(axis=1) - .45 * (diff < -a.ground_distance * 2.5).sum(axis=1)
        best = ix[np.argmax(scores)]
        mask = np.abs(z - (ax[best] * xy[:, 0] + by[best] * xy[:, 1] + cz[best])) < a.ground_distance * 1.11
        if mask.sum() < 12 or mask.sum() / m < .20: continue
        if np.ptp(xy[mask, 0]) < 2.5 * a.cell_size or np.ptp(xy[mask, 1]) < 2.5 * a.cell_size: continue
        fit = np.linalg.lstsq(np.column_stack([xy[mask], np.ones(mask.sum())]), z[mask], rcond=None)[0]
        mask = np.abs(z - (xy @ fit[:2] + fit[2])) < a.ground_distance * 1.22
        if np.linalg.norm(fit[:2]) > max_grad or mask.sum() < 12: continue
        models.append((int(tile[0]), int(tile[1]), *fit, int(mask.sum())))
    if not models: raise ValueError('No ground plane models found; adjust ground parameters or check the up axis and units')
    mods = np.array(models); pos = mods[:, :2].astype(int); lookup = {tuple(x): i for i, x in enumerate(pos)}
    rows, cols = [], []
    for i, (x, y) in enumerate(pos):
        for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1)]:
            j = lookup.get((x + dx, y + dy))
            if j is None: continue
            delta = np.array([dx, dy]) * a.tile_size / 2
            if abs((mods[i, 4] + mods[i, 2:4] @ delta) - (mods[j, 4] - mods[j, 2:4] @ delta)) < .65 * a.tile_size / 8:
                rows.extend([i, j]); cols.extend([j, i])
    graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(mods), len(mods)))
    _, labels = connected_components(graph, directed=False)
    weights = np.bincount(labels, weights=mods[:, 5]); mods = mods[labels == np.argmax(weights)]
    centers = (mods[:, :2] + .5) * a.tile_size; ctree = cKDTree(centers); elevated = np.zeros(len(mods), bool)
    for i, near in enumerate(ctree.query_ball_point(centers, 3 * a.tile_size)):
        d = np.linalg.norm(centers[near] - centers[i], axis=1)
        elevated[i] = np.max(mods[i, 4] - (mods[near, 4] + .10 * d + 1.15 * a.tile_size / 8)) > 0
    mods = mods[~elevated]
    if not len(mods): raise ValueError('No connected, non-elevated ground patches remain')
    lookup = {tuple(x): i for i, x in enumerate(mods[:, :2].astype(int))}
    smod = np.array([lookup.get(tuple(k), -1) for k in np.floor(seed[:, :2] / a.tile_size).astype(int)])
    idx = np.flatnonzero(smod >= 0); mm = mods[smod[idx]]; delta = seed[idx, :2] - (mm[:, :2] + .5) * a.tile_size
    res = seed[idx, 2] - (mm[:, 4] + np.sum(mm[:, 2:4] * delta, axis=1))
    good = idx[np.abs(res) < a.ground_distance * 1.56]
    if not len(good): raise ValueError('No supported ground seed points remain')
    support = cKDTree(seed[good, :2]); ground = np.zeros(n, dtype=bool)
    # Model index and plane residual let later stages assess slope and roughness.
    model_idx = np.full(n, -1, dtype=np.int32); residual = np.zeros(n, dtype=np.float32)
    for st in range(0, n, 500000):
        en = min(st + 500000, n); pts = xyz[st:en]
        cells = np.floor(pts[:, :2] / a.tile_size).astype(int); uniq, inv = np.unique(cells, axis=0, return_inverse=True)
        mi = np.array([lookup.get(tuple(k), -1) for k in uniq]); ai = mi[inv]; loc = np.flatnonzero(ai >= 0)
        if not len(loc): continue
        mm = mods[ai[loc]]; d = pts[loc, :2] - (mm[:, :2] + .5) * a.tile_size
        dz = pts[loc, 2] - (mm[:, 4] + np.sum(mm[:, 2:4] * d, axis=1))
        selected = np.abs(dz) <= a.ground_distance; candidate = loc[selected]
        dist, _ = support.query(pts[candidate, :2], distance_upper_bound=1.35 * a.cell_size, workers=-1)
        accepted = candidate[dist <= 1.35 * a.cell_size]
        ground[st + accepted] = True; model_idx[st + accepted] = ai[accepted]; residual[st + accepted] = dz[selected][dist <= 1.35 * a.cell_size]
    return ground, model_idx, residual, mods


def drivable(xyz, ground, model_idx, residual, mods, a):
    gi = np.flatnonzero(ground)
    if not len(gi): raise ValueError('No ground points classified')
    # Group only occupied cells: no huge dense grids for sparse or far-apart clouds.
    cells, inverse, counts = np.unique(np.floor(xyz[gi, :2] / a.drive_cell_size).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=residual[gi]); sq = np.bincount(inverse, weights=residual[gi].astype(np.float64) ** 2)
    rough = np.sqrt(np.maximum(0, sq / counts - (sums / counts) ** 2))
    slopes = np.degrees(np.arctan(np.linalg.norm(mods[model_idx[gi], 2:4], axis=1)))
    max_slope = np.zeros(len(cells)); np.maximum.at(max_slope, inverse, slopes)
    valid = (counts >= a.drive_min_points) & (rough <= a.drive_max_roughness) & (max_slope <= a.drive_max_slope)
    centers = (cells + .5) * a.drive_cell_size
    zsum = np.bincount(inverse, weights=xyz[gi, 2]); zmean = zsum / counts
    # Adjacent supported cells can be separate stair treads even when a large
    # RANSAC tile fits both. Remove both sides of abrupt slope-adjusted steps.
    jump_cells = np.zeros(len(cells), dtype=bool)
    if a.drive_max_height_jump > 0:
        gradients = np.column_stack([
            np.bincount(inverse, weights=mods[model_idx[gi], k]) / counts
            for k in (2, 3)
        ])
        lookup = {tuple(c): i for i, c in enumerate(cells)}
        for axis in (0, 1):
            pairs = [(i, lookup.get((int(c[0]) + (axis == 0), int(c[1]) + (axis == 1)), -1))
                     for i, c in enumerate(cells)]
            pairs = np.asarray(pairs, dtype=np.int64)
            i, j = pairs[:, 0], pairs[:, 1]
            supported = (j >= 0) & (counts[i] >= a.drive_min_points)
            i, j = i[supported], j[supported]
            supported = counts[j] >= a.drive_min_points
            i, j = i[supported], j[supported]
            expected = .5 * (gradients[i, axis] + gradients[j, axis]) * a.drive_cell_size
            jumps = np.abs(zmean[j] - zmean[i] - expected) > a.drive_max_height_jump
            jump_cells[i[jumps]] = True; jump_cells[j[jumps]] = True
        valid &= ~jump_cells
    obstacles = 0
    if a.obstacle_clearance > 0:
        tree = cKDTree(centers); occupied = []
        for st in range(0, len(xyz), 500000):
            en = min(st + 500000, len(xyz)); non = np.flatnonzero(~ground[st:en]) + st
            if not len(non): continue
            dist, near = tree.query(xyz[non, :2], distance_upper_bound=a.drive_cell_size * 1.5, workers=-1)
            ok = np.isfinite(dist); non = non[ok]; near = near[ok]
            height = xyz[non, 2] - zmean[near]
            non = non[(height >= a.obstacle_min_height) & (height <= a.obstacle_max_height)]
            if len(non): occupied.append(np.floor(xyz[non, :2] / a.drive_cell_size).astype(np.int64))
        if occupied:
            oc, occounts = np.unique(np.concatenate(occupied), axis=0, return_counts=True)
            oc = oc[occounts >= a.obstacle_min_points]; obstacles = len(oc)
            if obstacles:
                dist, _ = cKDTree((oc + .5) * a.drive_cell_size).query(centers, workers=-1)
                valid &= dist > a.obstacle_clearance
    mask = np.zeros(len(xyz), dtype=bool); mask[gi] = valid[inverse]
    return mask, {'candidate_cells': int(valid.sum()), 'obstacle_cells': int(obstacles),
                  'height_jump_cells': int(jump_cells.sum())}


def colored_vertices(v, mask):
    names = set(v.dtype.names); extra = [(name, 'u1') for name in ('red', 'green', 'blue') if name not in names]
    out = np.empty(len(v), dtype=v.dtype.descr + extra)
    for name in v.dtype.names: out[name] = v[name]
    out['red'] = 0; out['green'] = np.where(mask, 255, 0); out['blue'] = 0
    return out


def save_png(xy, resolution, path):
    if not len(xy): raise ValueError('No candidate drivable points; adjust thresholds before creating a PNG')
    lo = xy.min(axis=0); hi = xy.max(axis=0); span = hi - lo
    longest = float(span.max())
    if longest == 0: raise ValueError('Candidate points have no horizontal extent')
    scale = (resolution - 1) / longest
    dims = np.maximum(1, np.rint(span * scale).astype(int) + 1)
    pixels = np.rint((xy - lo) * scale).astype(int)
    im = np.zeros((dims[1], dims[0], 4), dtype=np.uint8)
    im[dims[1] - 1 - pixels[:, 1], pixels[:, 0]] = (0, 255, 0, 255)
    Image.fromarray(im, 'RGBA').save(path)
    return {'width': int(dims[0]), 'height': int(dims[1]), 'horizontal_bounds': [lo.tolist(), hi.tolist()], 'units_per_pixel': 1 / scale}


def save_topdown_png(xyz, drive, cell, resolution, path, fill_radius=0, min_cluster=1, close_cells=0, max_hole=0, smooth_iterations=0):
    if not drive.any(): raise ValueError('No candidate drivable points; adjust thresholds before creating a top-down PNG')
    lo = xyz[:, :2].min(axis=0); hi = xyz[:, :2].max(axis=0); span = hi - lo
    longest = float(span.max())
    if longest == 0: raise ValueError('Points have no horizontal extent')
    dims_cells = np.maximum(1, np.ceil(span / cell).astype(int) + 1)
    grid = np.zeros((dims_cells[1], dims_cells[0]), dtype=bool)
    cs = np.floor((xyz[drive, :2] - lo) / cell).astype(int)
    grid[cs[:, 1], cs[:, 0]] = True
    raw_cells = int(grid.sum())
    st3 = np.ones((3, 3), bool)
    pad = max(close_cells, 2) + 2
    big = np.zeros((dims_cells[1] + 2 * pad, dims_cells[0] + 2 * pad), dtype=bool)
    big[pad:-pad, pad:-pad] = grid
    # Display-only cleanup; this grid never feeds back into drivability or the PLYs.
    big = ndimage.binary_opening(big, structure=st3)
    opened = int(big[pad:-pad, pad:-pad].sum())
    if close_cells > 0:
        st = np.ones((2 * close_cells + 1, 2 * close_cells + 1), bool)
        big = ndimage.binary_closing(big, structure=st)
    if fill_radius > 0:
        radius = int(np.ceil(fill_radius / cell))
        yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
        disk = xx * xx + yy * yy <= (fill_radius / cell) ** 2
        big = binary_closing(big, structure=disk) | big
    lab, n = ndimage.label(big, structure=st3)
    if n:
        sizes = np.bincount(lab.ravel()); sizes[0] = 0
        big = np.isin(lab, np.flatnonzero(sizes >= max(1, min_cluster)))
    filled = 0
    if max_hole > 0:
        holes = ndimage.binary_fill_holes(big) & ~big
        hlab, hn = ndimage.label(holes, structure=st3)
        if hn:
            hsizes = np.bincount(hlab.ravel()); hsizes[0] = 0
            fill_mask = (hlab > 0) & (hsizes[hlab] <= max_hole)
            filled = int(fill_mask.sum()); big |= fill_mask
    else:
        before = int(big.sum())
        big = ndimage.binary_fill_holes(big)
        filled = int(big.sum()) - before
    # Round blocky stair-step corners: repeated Gaussian smoothing re-thresholding
    # behaves like curvature flow on the region boundary.
    for _ in range(max(0, smooth_iterations)):
        f = ndimage.gaussian_filter(big.astype(np.float32), 1.2)
        big = f > 0.5
    grid = big[pad:-pad, pad:-pad]
    edge = grid & ~ndimage.binary_erosion(grid, structure=st3)
    fill_im = Image.fromarray((grid * 255).astype(np.uint8)[::-1], 'L').resize((int(np.floor(dims_cells[0] * resolution / max(dims_cells))), int(np.floor(dims_cells[1] * resolution / max(dims_cells)))), Image.Resampling.LANCZOS)
    edge_im = Image.fromarray((edge * 255).astype(np.uint8)[::-1], 'L').resize(fill_im.size, Image.Resampling.LANCZOS)
    fa = np.asarray(fill_im); ea = np.asarray(edge_im)
    im = np.zeros((fa.shape[0], fa.shape[1], 4), dtype=np.uint8)
    im[..., 1] = np.where(ea > fa, 0, 255)
    im[..., 3] = np.maximum(fa, ea)
    Image.fromarray(im, 'RGBA').save(path)
    return {'width': int(im.shape[1]), 'height': int(im.shape[0]), 'horizontal_bounds': [lo.tolist(), hi.tolist()], 'cell_size': cell,
            'raw_cells': raw_cells, 'cleaned_cells': opened, 'green_cells': int(grid.sum()), 'edge_cells': int(edge.sum()), 'hole_cells_filled': filled}


def infer_preview_heights(xyz, ground, cell, max_gap, max_jump, max_slope, min_points, max_spread):
    """Estimate empty-cell heights for visualization only, never for navigation.

    Each bridge has two measured support cells on each side, bounded width,
    robust side heights, bounded slope and jumps. Non-ground or even unsupported
    ground returns in a gap prevent the whole bridge; nothing is identified as ego.
    """
    pts = xyz[ground]
    if not len(pts): return np.empty((0, 3)), {'measured_support_cells': 0, 'inferred_cells': 0}
    gc = np.floor(pts[:, :2] / cell).astype(np.int64)
    order = np.lexsort((pts[:, 2], gc[:, 1], gc[:, 0]))
    cells = gc[order]; z = pts[order, 2]
    starts = np.r_[0, 1 + np.flatnonzero(np.any(cells[1:] != cells[:-1], axis=1))]
    counts = np.diff(np.r_[starts, len(pts)])
    median = .5 * (z[starts + (counts - 1) // 2] + z[starts + counts // 2])
    spread = z[starts + ((counts - 1) * 3 // 4)] - z[starts + ((counts - 1) // 4)]
    unique = cells[starts]
    eligible = (counts >= min_points) & (spread <= max_spread)
    support = {tuple(c): float(h) for c, h in zip(unique[eligible], median[eligible])}
    all_ground = {tuple(c) for c in unique}
    other = np.unique(np.floor(xyz[~ground, :2] / cell).astype(np.int64), axis=0)
    blocked = {tuple(c) for c in other}
    proposals = {}; rejected_occupied = 0
    max_grade = math.tan(math.radians(max_slope))
    for (x, y), h0 in support.items():
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            step = cell * math.hypot(dx, dy)
            back = (x - dx, y - dy)
            if back not in support: continue
            hb = support[back]
            if abs(h0 - hb) > max_jump or abs(h0 - hb) > max_grade * step: continue
            max_missing = int(math.floor((max_gap + 1e-12) / step))
            for gap in range(1, max_missing + 1):
                pos = (x + dx * gap, y + dy * gap)
                if pos in all_ground or pos in blocked:
                    if pos in blocked and pos not in all_ground: rejected_occupied += 1
                    break
                end = (x + dx * (gap + 1), y + dy * (gap + 1))
                if end not in support: continue
                front = (end[0] + dx, end[1] + dy)
                if front not in support: continue
                h1, hf = support[end], support[front]
                if (abs(hf - h1) > max_jump or abs(hf - h1) > max_grade * step
                        or abs(h1 - h0) > max_jump or abs(h1 - h0) > max_grade * step * (gap + 1)
                        or abs((hb + h0) / 2 - (h1 + hf) / 2) > max_jump):
                    continue
                for i in range(1, gap + 1):
                    key = (x + dx * i, y + dy * i)
                    proposals.setdefault(key, []).append(h0 + (h1 - h0) * i / (gap + 1))
                break
    points = []
    conflicts = 0
    for (x, y), heights in proposals.items():
        if max(heights) - min(heights) > max_jump:
            conflicts += 1; continue
        points.append(((x + .5) * cell, (y + .5) * cell, float(np.median(heights))))
    return np.asarray(points, dtype=np.float64).reshape(-1, 3), {
        'measured_support_cells': int(len(support)), 'inferred_cells': int(len(points)),
        'conflicting_proposals_rejected': conflicts, 'occupied_gaps_rejected': rejected_occupied,
        'warning': 'Visualization only; inferred height is not observed ground or drivable space. Non-ground objects are omitted.'}


def save_height_preview(xyz, ground, inferred, horiz, up_axis, cell, resolution, png_path, ply_path):
    """Separate ground + magenta inference visualization, omitting non-ground."""
    pts = xyz[ground]
    # Keep this PLY strictly separate from original ground and candidate outputs.
    v = np.zeros(len(pts) + len(inferred), dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                  ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'), ('inferred', 'u1')])
    combined = np.vstack([pts, inferred])
    for j, name in enumerate((*horiz, up_axis)): v[name] = combined[:, j]
    v['green'][:len(pts)] = 255
    v['red'][len(pts):] = 255; v['blue'][len(pts):] = 255; v['inferred'][len(pts):] = 1
    comments = ['VISUALIZATION ONLY - NOT DRIVABLE OR COLLISION GEOMETRY',
                'Green=estimated measured ground; magenta=inferred missing-cell height',
                'Non-ground obstacles omitted; inferred cells are not observations']
    PlyData([PlyElement.describe(v, 'vertex')], text=False, comments=comments).write(str(ply_path))
    full_cells = np.floor(xyz[:, :2] / cell).astype(np.int64)
    lo = full_cells.min(axis=0); hi = full_cells.max(axis=0); dims = hi - lo + 1
    if int(dims[0]) * int(dims[1]) > 100_000_000:
        raise ValueError('Height preview grid too large; increase drive-cell-size')
    grid = np.zeros((int(dims[1]), int(dims[0]), 4), dtype=np.uint8)
    observed = np.floor(pts[:, :2] / cell).astype(np.int64) - lo
    grid[observed[:, 1], observed[:, 0]] = (0, 255, 0, 255)
    if len(inferred):
        inferred_cells = np.floor(inferred[:, :2] / cell).astype(np.int64) - lo
        grid[inferred_cells[:, 1], inferred_cells[:, 0]] = (255, 0, 255, 255)
    scale = resolution / max(dims)
    size = np.maximum(1, np.floor(dims * scale).astype(int))
    map_im = Image.fromarray(grid[::-1], 'RGBA').resize((int(size[0]), int(size[1])), Image.Resampling.NEAREST)
    # The warning and color key travel with the image, rather than only its name.
    im = Image.new('RGBA', (max(int(size[0]), 650), int(size[1]) + 62), (10, 18, 25, 255))
    im.paste(map_im, (0, 62), map_im)
    draw = ImageDraw.Draw(im)
    try: font = ImageFont.truetype('arial.ttf', 17)
    except OSError: font = ImageFont.load_default()
    draw.text((10, 7), 'VISUALIZATION ONLY - NOT DRIVABLE - OBSTACLES OMITTED', fill=(255, 255, 255, 255), font=font)
    draw.text((10, 34), 'GREEN: estimated measured ground     MAGENTA: inferred, not observed', fill=(255, 255, 255, 255), font=font)
    im.save(png_path)
    return {'width': im.width, 'height': im.height, 'map_offset_pixels': [0, 62],
            'map_grid_origin': (lo * cell).tolist(), 'cell_size': cell}


def main():
    a = parser().parse_args(); validate(a)
    if not a.input.is_file(): raise ValueError(f'Input file not found: {a.input}')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    out_dir = a.output_dir / a.input.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    base = a.input.stem
    paths = [out_dir / (base + s) for s in ('_ground_all.ply', '_drivable.ply', '_drivable.png', '_topdown.png', '_report.json')]
    cosmetic_path = out_dir / (base + '_COSMETIC_NOT_DRIVABLE.png') if a.preview_fill_radius > 0 else None
    if cosmetic_path is not None: paths.append(cosmetic_path)
    height_png = out_dir / (base + '_SURFACE_PREVIEW_NOT_DRIVABLE.png') if a.height_preview else None
    height_ply = out_dir / (base + '_SURFACE_PREVIEW_NOT_DRIVABLE.ply') if a.height_preview else None
    if a.height_preview: paths.extend([height_png, height_ply])
    if any(p.resolve() == a.input.resolve() for p in paths): raise ValueError('Output path collides with input')
    existing = [str(p) for p in paths if p.exists()]
    if existing: raise FileExistsError('Refusing to overwrite existing exports: ' + ', '.join(existing))
    cloud = PlyData.read(str(a.input)); v = cloud['vertex'].data
    if not all(k in v.dtype.names for k in 'xyz') or len(v) == 0: raise ValueError('PLY must contain nonempty x, y, z vertices')
    horiz = {'x': ('y', 'z'), 'y': ('x', 'z'), 'z': ('x', 'y')}[a.up_axis]
    xyz = np.column_stack([v[horiz[0]], v[horiz[1]], v[a.up_axis]]).astype(np.float64)
    if not np.isfinite(xyz).all(): raise ValueError('Input coordinates must all be finite')
    # This is intentionally opt-in: ordinary fused XYZ cannot identify kart returns.
    # Self returns are excluded before fitting, but their observed cells stay unknown.
    ego, ego_info = (ego_return_mask(v, a.ego_mask_config) if a.ego_mask_config
                     else (np.zeros(len(v), dtype=bool), {'enabled': False}))
    kept = np.flatnonzero(~ego)
    if not len(kept): raise ValueError('Ego filter removed all points')
    work_xyz = xyz[kept] if ego.any() else xyz
    print(f'Read {len(v):,} vertices; self returns excluded: {ego.sum():,}; running local RANSAC...', flush=True)
    work_ground, model_idx, residual, mods = segment(work_xyz, a)
    print(f'Ground: {work_ground.sum():,}; filtering candidate drivability with obstacle clearance {a.obstacle_clearance:g}...', flush=True)
    work_drive, details = drivable(work_xyz, work_ground, model_idx, residual, mods, a)
    ground = np.zeros(len(v), dtype=bool); ground[kept] = work_ground
    drive = np.zeros(len(v), dtype=bool); drive[kept] = work_drive
    if ego.any():
        # Removing a return must not turn its footprint into observed free space.
        ego_cells = np.unique(np.floor(xyz[ego, :2] / a.drive_cell_size).astype(np.int64), axis=0)
        selected = np.flatnonzero(drive)
        cell_keys = np.ascontiguousarray(np.floor(xyz[selected, :2] / a.drive_cell_size).astype(np.int64)).view('V16').ravel()
        unknown_keys = np.ascontiguousarray(ego_cells).view('V16').ravel()
        unknown = np.isin(cell_keys, unknown_keys)
        drive[selected[unknown]] = False
        ego_info['unknown_footprint_cells'] = int(len(ego_cells))
        ego_info['candidate_points_suppressed_in_unknown_cells'] = int(unknown.sum())
        details['candidate_cells'] = int(len(np.unique(np.floor(xyz[drive, :2] / a.drive_cell_size).astype(np.int64), axis=0)))
    if not drive.any(): raise ValueError('No candidate drivable points; adjust drivability thresholds')
    print(f'Candidate drivable: {drive.sum():,}; writing exports...', flush=True)
    all_v = colored_vertices(v, ground)
    elems = [PlyElement.describe(all_v, 'vertex')] + [e for e in cloud.elements if e.name != 'vertex']
    comments = ['Local RANSAC: green=estimated ground; black=other or uncertain', 'Geometric estimate, not ground truth']
    PlyData(elems, text=False, byte_order=cloud.byte_order, comments=comments).write(str(paths[0]))
    # Write points only; original faces cannot safely refer to a filtered vertex list.
    dv = all_v[drive]
    PlyData([PlyElement.describe(dv, 'vertex')], text=False, byte_order=cloud.byte_order, comments=['Green=candidate drivable ground; geometric estimate only']).write(str(paths[1]))
    image = save_png(xyz[drive, :2], a.png_resolution, paths[2])
    topdown = save_topdown_png(xyz, drive, a.drive_cell_size, a.png_resolution, paths[3], min_cluster=a.topdown_min_cluster, close_cells=a.topdown_close_cells, max_hole=a.topdown_max_hole, smooth_iterations=a.topdown_smooth_iterations)
    cosmetic = (save_topdown_png(xyz, drive, a.drive_cell_size, a.png_resolution, cosmetic_path, a.preview_fill_radius)
                if cosmetic_path is not None else None)
    height_preview = None
    if a.height_preview:
        inferred, height_preview = infer_preview_heights(xyz, ground, a.drive_cell_size,
            a.height_preview_max_gap, a.height_preview_max_jump, a.height_preview_max_slope,
            a.height_preview_min_points, a.height_preview_max_spread)
        height_preview['image'] = save_height_preview(xyz, ground, inferred, horiz, a.up_axis,
                                                       a.drive_cell_size, a.png_resolution, height_png, height_ply)
    info = {'input': str(a.input.resolve()), 'points': len(v), 'ground_points': int(ground.sum()), 'drivable_points': int(drive.sum()), 'local_models': len(mods), 'up_axis': a.up_axis, 'horizontal_axes': list(horiz), 'image': image, 'topdown_image': topdown, 'cosmetic_preview_not_drivable': cosmetic, 'height_preview_not_drivable': height_preview, 'ego_filter': ego_info, **details, 'parameters': {k: str(val) if isinstance(val, Path) else val for k, val in vars(a).items()}}
    paths[4].write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileExistsError, OSError, KeyError) as exc:
        raise SystemExit(f'Error: {exc}')
