# -*- coding: utf-8 -*-
"""Ray representation for the local review: the helper twin of js/sim/sensor_repr.mjs.

Both port the training half, backend/app/compile/_vendor/scripts/sensors/ray_sensing.py (SEN-8), which imports torch
and so cannot run here. All three are held to protocol/sensors/sensor_repr_cases.json (generated from the training
half by codegen/gen_sensor_repr_cases.py): backend/tests/test_sensor_repr_parity.mjs for the page,
backend/tests/test_helper_sensor_repr_parity.py for this file.

Values are computed in float64 and stored as float32, as the page stores them in a Float32Array.
"""
from __future__ import annotations

import math

import numpy as np

EPS = 1e-3


def angles(dirs):
    """(N, 3) sensor-frame unit directions -> (azimuth, elevation) in degrees."""
    d = np.asarray(dirs, dtype=np.float64).reshape(-1, 3)
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    el = np.degrees(np.arcsin(np.clip(d[:, 2], -1.0, 1.0)))
    return az, el


def _axis_cell(angle, lo, hi, n):
    span = max(hi - lo, 1e-9)
    return np.clip(np.floor((angle - lo) / span * n + EPS), 0, n - 1).astype(np.int64)


def range_cells(dirs, rows, cols, fov):
    """Row-major cell per ray (row = elevation, low to high); a full ring wraps so -180 and +180 share a column."""
    v_lo, v_hi, h_lo, h_hi = (float(x) for x in fov)
    az, el = angles(dirs)
    if h_hi - h_lo >= 360 - 1e-6:
        az = np.mod(az - h_lo + 1e-4, 360.0) + h_lo - 1e-4
    return _axis_cell(el, v_lo, v_hi, rows) * cols + _axis_cell(az, h_lo, h_hi, cols)


def range_image(dist, hit, cells, rows, cols, d_min, d_max):
    """Minimum distance per cell; a cell no ray hit reads 1 with mask 0."""
    size = rows * cols
    best = np.full(size, np.inf)
    d = np.where(np.asarray(hit, dtype=bool), np.asarray(dist, dtype=np.float64), np.inf)
    np.minimum.at(best, np.asarray(cells, dtype=np.int64), d)
    mask = np.isfinite(best)
    span = max(d_max - d_min, 1e-9)
    value = np.where(mask, (np.minimum(d_max, np.maximum(d_min, np.where(mask, best, d_min))) - d_min) / span, 1.0)
    return value.astype(np.float32), mask.astype(np.float32)


def grid_dims(r):
    return (int(math.floor((r['x_hi'] - r['x_lo']) / r['res'] + 1e-9)) + 1,
            int(math.floor((r['y_hi'] - r['y_lo']) / r['res'] + 1e-9)) + 1)


def height_grid(points, hit, base_pos, base_yaw, r):
    """Highest point per cell in the base yaw frame; nearest cell centre, halves to the even index (torch.round)."""
    nx, ny = grid_dims(r)
    size = nx * ny
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    c, s = math.cos(base_yaw), math.sin(base_yaw)
    dx, dy, z = p[:, 0] - base_pos[0], p[:, 1] - base_pos[1], p[:, 2] - base_pos[2]
    x, y = c * dx + s * dy, -s * dx + c * dy
    with np.errstate(invalid='ignore'):
        ix, iy = np.round((x - r['x_lo']) / r['res']), np.round((y - r['y_lo']) / r['res'])
    inside = (np.asarray(hit, dtype=bool) & np.isfinite(z) & np.isfinite(ix) & np.isfinite(iy)
              & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny))
    best = np.full(size, -np.inf)
    np.maximum.at(best, (ix[inside] * ny + iy[inside]).astype(np.int64), z[inside])
    mask = np.isfinite(best)
    span = max(r['z_hi'] - r['z_lo'], 1e-9)
    value = np.where(mask, (np.minimum(r['z_hi'], np.maximum(r['z_lo'], np.where(mask, best, r['z_lo']))) - r['z_lo'])
                     / span, 0.0)
    return value.astype(np.float32), mask.astype(np.float32)


def layout(value, mask, with_mask):
    """flat and grid are the same bytes: values, then the mask when asked for (grid = (C, rows, cols) row-major)."""
    return np.concatenate([value, mask]).astype(np.float32) if with_mask else np.asarray(value, dtype=np.float32).copy()


def repr_dim(r):
    cells = r['rows'] * r['cols'] if r['kind'] == 'range_image' else grid_dims(r)[0] * grid_dims(r)[1]
    return cells * (2 if r.get('with_mask') else 1)


def golden_dirs(points, fov, frame):
    """Non-repetitive pattern: a golden-ratio set advancing per frame (same arithmetic order as the page)."""
    v_lo, v_hi, h_lo, h_hi = (float(x) for x in fov)
    phi = (math.sqrt(5) - 1) / 2
    k = np.arange(points, dtype=np.float64)
    u = np.mod(k * phi + frame * phi, 1.0)
    w = np.mod((k + 0.5) / points + frame * phi * phi, 1.0)
    s_lo, s_hi = math.sin(v_lo * math.pi / 180), math.sin(v_hi * math.pi / 180)
    az = (h_lo + u * (h_hi - h_lo)) * math.pi / 180
    el = np.arcsin(s_lo + w * (s_hi - s_lo))
    ce = np.cos(el)
    return np.stack([ce * np.cos(az), ce * np.sin(az), np.sin(el)], axis=1)
