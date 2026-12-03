"""terrain_maze -- the Maze sub-terrain: walled corridors on a flat tile (navigation_design.md §4.3 R4).

Self-written (no upstream counterpart). One implementation, read by two callers:

* training: the env-cfg imports ``maze_terrain`` and the compiler emits a ``SubTerrainBaseCfg`` subclass whose
  ``function`` it is (env_cfg_compiler ``_terrain_provider_lines``, catalog row ``provider``);
* the page's preview: ``backend/app/terrain.realize`` calls the same function with a request-local RNG.

Signature and frame follow Isaac Lab's mesh sub-terrains: ``(difficulty, cfg) -> ([trimesh], origin)``, meshes in
``[0, size_x] x [0, size_y]``, the origin the spawn point at the tile centre on the ground. Randomness comes from
``cfg.rng`` when the caller supplies one (the preview), else NumPy's global generator, which Isaac Lab's terrain
generator seeds per run.

Difficulty d in [0, 1] (Isaac Lab's range convention, stepping stones' for widths):
  corridor width  = corridor_width_range[1] - d * (hi - lo)   (harder = narrower)
  wall height     = wall_height_range[0] + d * (hi - lo)
  wall density    = wall_density_range[0] + d * (hi - lo)     (share of the perfect maze's inner walls that stand)
Walls are ``wall_thickness`` thick. The maze is an odd n x n grid of cells (pitch = corridor + thickness) centred
on the tile, closed by its outer wall; the centre cell holds the origin. A perfect maze (recursive backtracker)
keeps every cell connected; standing walls are then removed down to the density, which only adds connections.
Collinear wall segments merge into one box; boxes overlap at the posts, never share vertices, so each is one
convex collision part.
"""
from __future__ import annotations

import math
from typing import Any, List, Sequence, Tuple

import numpy as np
import trimesh

#: Parameters a cfg must carry (the catalog row's preset keys; the compiler emits them as cfg fields).
PARAMETERS = ("corridor_width_range", "wall_thickness", "wall_height_range", "wall_density_range")


def _lerp(pair: Sequence[float], t: float) -> float:
    return float(pair[0]) + t * (float(pair[1]) - float(pair[0]))


def _rng(cfg: Any):
    rng = getattr(cfg, "rng", None)
    return np.random if rng is None else rng


def dimensions(difficulty: float, cfg: Any) -> dict:
    """Corridor, wall and grid numbers of one tile at ``difficulty`` (pure; the preview reports them)."""
    d = min(1.0, max(0.0, float(difficulty)))
    lo, hi = (float(v) for v in cfg.corridor_width_range)
    corridor = hi - d * (hi - lo)
    thickness = float(cfg.wall_thickness)
    pitch = corridor + thickness
    side = float(min(cfg.size[0], cfg.size[1]))
    n = int(math.floor((side - thickness) / pitch + 1e-9))
    if n % 2 == 0:
        n -= 1
    n = max(1, n)
    return {"corridor": corridor, "thickness": thickness, "pitch": pitch, "cells": n,
            "height": _lerp(cfg.wall_height_range, d), "density": min(1.0, max(0.0, _lerp(cfg.wall_density_range, d))),
            "span": n * pitch + thickness}


def layout(n: int, density: float, rng) -> Tuple[np.ndarray, np.ndarray]:
    """Standing walls of an n x n maze: ``h[j, i]`` (j in 0..n) runs along x below cell row j, ``v[j, i]``
    (i in 0..n) runs along y left of cell column i. Outer walls always stand."""
    h = np.ones((n + 1, n), dtype=bool)
    v = np.ones((n, n + 1), dtype=bool)
    seen = np.zeros((n, n), dtype=bool)
    stack = [(n // 2, n // 2)]
    seen[n // 2, n // 2] = True
    while stack:
        j, i = stack[-1]
        options = [(dj, di) for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1))
                   if 0 <= j + dj < n and 0 <= i + di < n and not seen[j + dj, i + di]]
        if not options:
            stack.pop()
            continue
        dj, di = options[int(rng.randint(len(options)))]
        if dj:
            h[max(j, j + dj), i] = False
        else:
            v[j, max(i, i + di)] = False
        seen[j + dj, i + di] = True
        stack.append((j + dj, i + di))
    inner = [("h", j, i) for j in range(1, n) for i in range(n) if h[j, i]] + \
            [("v", j, i) for j in range(n) for i in range(1, n) if v[j, i]]
    drop = len(inner) - int(round(density * len(inner)))
    if drop > 0:
        for k in rng.permutation(len(inner))[:drop]:
            kind, j, i = inner[int(k)]
            (h if kind == "h" else v)[j, i] = False
    return h, v


def _runs(line: np.ndarray) -> List[Tuple[int, int]]:
    out, start = [], None
    for k, on in enumerate(list(line) + [False]):
        if on and start is None:
            start = k
        elif not on and start is not None:
            out.append((start, k))
            start = None
    return out


def wall_boxes(h: np.ndarray, v: np.ndarray, x0: float, y0: float, pitch: float, thickness: float,
               height: float) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    """(centre, extents) per merged wall box; a run covers the posts at both of its ends."""
    boxes = []
    for j in range(h.shape[0]):
        for a, b in _runs(h[j]):
            lo_x, hi_x = x0 + a * pitch, x0 + b * pitch + thickness
            boxes.append((((lo_x + hi_x) / 2, y0 + j * pitch + thickness / 2, height / 2),
                          (hi_x - lo_x, thickness, height)))
    for i in range(v.shape[1]):
        for a, b in _runs(v[:, i]):
            lo_y, hi_y = y0 + a * pitch, y0 + b * pitch + thickness
            boxes.append(((x0 + i * pitch + thickness / 2, (lo_y + hi_y) / 2, height / 2),
                          (thickness, hi_y - lo_y, height)))
    return boxes


def maze_terrain(difficulty: float, cfg: Any) -> Tuple[List[trimesh.Trimesh], np.ndarray]:
    """Isaac Lab sub-terrain function: [ground, walls] and the origin at the tile centre."""
    dim = dimensions(difficulty, cfg)
    sx, sy = float(cfg.size[0]), float(cfg.size[1])
    ground = trimesh.Trimesh(vertices=np.array([[sx, sy, 0.0], [sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 0.0]]),
                             faces=np.array([[1, 0, 2], [2, 3, 1]]), process=False)
    meshes = [ground]
    if dim["height"] > 0.0:
        h, v = layout(dim["cells"], dim["density"], _rng(cfg))
        x0, y0 = (sx - dim["span"]) / 2, (sy - dim["span"]) / 2
        walls = [trimesh.creation.box(extents=extents, transform=trimesh.transformations.translation_matrix(centre))
                 for centre, extents in wall_boxes(h, v, x0, y0, dim["pitch"], dim["thickness"], dim["height"])]
        if walls:
            meshes.append(trimesh.util.concatenate(walls))
    return meshes, np.array([sx / 2, sy / 2, 0.0])
