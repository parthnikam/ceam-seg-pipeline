#!/usr/bin/env python3
"""Estimate locally planar ground and conservative candidate drivable points in a PLY."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('input', type=Path, help='Input PLY point cloud (never modified)')
    p.add_argument('--output-dir', type=Path, default=Path('.'), help='Directory for new exports')
    p.add_argument('--up-axis', choices=('x', 'y', 'z'), default='z', help='Positive vertical coordinate')
    p.add_argument('--ground-distance', type=float, default=0.18, help='Maximum vertical distance from local ground plane, in input units')
    p.add_argument('--ground-max-slope', type=float, default=math.degrees(math.atan(.35)), help='Maximum ground plane slope in degrees')
    p.add_argument('--cell-size', type=float, default=1.0, help='Low elevation seed grid size in input units')
    p.add_argument('--tile-size', type=float, default=8.0, help='Local RANSAC tile width in input units')
    p.add_argument('--drive-cell-size', type=float, default=0.5, help='Candidate-drivability grid width in input units')
    p.add_argument('--drive-max-slope', type=float, default=10.0, help='Maximum candidate local slope in degrees')
    p.add_argument('--drive-max-roughness', type=float, default=0.08, help='Maximum standard deviation of plane residual in a cell, input units')
    p.add_argument('--drive-min-points', type=int, default=3, help='Minimum ground points per candidate cell')
    p.add_argument('--obstacle-clearance', type=float, default=0.75, help='Horizontal obstacle clearance in input units; 0 disables clearance')
    p.add_argument('--obstacle-min-height', type=float, default=0.25, help='Minimum obstacle height above nearby ground in input units')
    p.add_argument('--obstacle-max-height', type=float, default=2.0, help='Maximum obstacle height above nearby ground in input units')
    p.add_argument('--obstacle-min-points', type=int, default=3, help='Minimum non-ground points in an obstacle cell')
    p.add_argument('--png-resolution', type=int, default=2048, help='Pixels on the PNG longest side; aspect ratio is preserved')
    p.add_argument('--seed', type=int, default=42, help='RANSAC random seed')
    return p


def validate(a):
    for name in ('ground_distance', 'cell_size', 'tile_size', 'drive_cell_size', 'drive_max_roughness'):
        if getattr(a, name) <= 0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    if not 0 <= a.drive_max_slope <= a.ground_max_slope < 89:
        raise ValueError('Require 0 <= drive-max-slope <= ground-max-slope < 89 degrees')
    if a.obstacle_clearance < 0 or not 0 <= a.obstacle_min_height < a.obstacle_max_height:
        raise ValueError('Invalid obstacle clearance or height range')
    if min(a.drive_min_points, a.obstacle_min_points) < 1 or not 2 <= a.png_resolution <= 16384:
        raise ValueError('Point minimums must be >= 1 and PNG resolution must be between 2 and 16384')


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
    return mask, {'candidate_cells': int(valid.sum()), 'obstacle_cells': int(obstacles)}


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


def main():
    a = parser().parse_args(); validate(a)
    if not a.input.is_file(): raise ValueError(f'Input file not found: {a.input}')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    base = a.input.stem
    paths = [a.output_dir / (base + s) for s in ('_ground_all.ply', '_drivable.ply', '_drivable.png', '_report.json')]
    if any(p.resolve() == a.input.resolve() for p in paths): raise ValueError('Output path collides with input')
    existing = [str(p) for p in paths if p.exists()]
    if existing: raise FileExistsError('Refusing to overwrite existing exports: ' + ', '.join(existing))
    cloud = PlyData.read(str(a.input)); v = cloud['vertex'].data
    if not all(k in v.dtype.names for k in 'xyz') or len(v) == 0: raise ValueError('PLY must contain nonempty x, y, z vertices')
    horiz = {'x': ('y', 'z'), 'y': ('x', 'z'), 'z': ('x', 'y')}[a.up_axis]
    xyz = np.column_stack([v[horiz[0]], v[horiz[1]], v[a.up_axis]]).astype(np.float64)
    if not np.isfinite(xyz).all(): raise ValueError('Input coordinates must all be finite')
    print(f'Read {len(v):,} vertices; running local RANSAC...', flush=True)
    ground, model_idx, residual, mods = segment(xyz, a)
    print(f'Ground: {ground.sum():,}; filtering candidate drivability...', flush=True)
    drive, details = drivable(xyz, ground, model_idx, residual, mods, a)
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
    info = {'input': str(a.input.resolve()), 'points': len(v), 'ground_points': int(ground.sum()), 'drivable_points': int(drive.sum()), 'local_models': len(mods), 'up_axis': a.up_axis, 'horizontal_axes': list(horiz), 'image': image, **details, 'parameters': {k: str(val) if isinstance(val, Path) else val for k, val in vars(a).items()}}
    paths[3].write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileExistsError, OSError, KeyError) as exc:
        raise SystemExit(f'Error: {exc}')
