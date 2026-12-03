"""reach_region -- where a robot can stand, and which of those places it can reach.

Contract: knowledges/scene_editor_design.md Part 12 (ruling P0-D3, 2026-11-14).

THE ONE PRODUCER. Spawn sampling, goal sampling, the obstacle pool and the
preview overlay all read the grid this module computes; none of them derives
standability on its own. Scene assets run it at compile time on their lowered
collision triangles; built-in terrains run it at env init on the mesh the
generator actually produced (SCN-017: a CPU preview instance never stands in for
the training terrain); the preview calls the same function. numpy only -- no
torch, no Isaac Lab -- so the compile container, the training node and the
helper import the same bytes (web-owned, mirrored into both payload trees by
codegen/sync_payload_web_owned.py).

THE PIPELINE, all on one regular grid of square cells (CELL_M, world metres,
Z up, cell centres at origin + (i + 0.5) * cell_m):

  1. surface      -- every collision triangle is rasterised at the cell centres
                     (NaN = no geometry: a void). Without object groups or a
                     robot height a cell keeps the HIGHEST hit (the top-hit rule
                     of scene_asset.lowering.surface_height; a generated terrain
                     is one mesh and keeps it). With groups (one per collider)
                     and the measured robot height, each collider occupies
                     [its lowest, its highest hit] in the cell; the cell keeps
                     the LOWEST occupied top with at least robot height +
                     CLEARANCE_MARGIN_M of free space above it (Habitat's agent
                     height, nav-suite's robot_height): a dog walks under a
                     table, a low bed is a block.
                     A cell also keeps the slope of the facet that won it, so a
                     step edge is a step and never a steep slope. Vertical faces
                     (no projected area) mark the cells their footprint crosses
                     over their z span: a zero-thickness wall still blocks.
  2. classify     -- an OBSTACLE cell is a void, or a cell whose |dz| to some
                     4-neighbour exceeds max_step_m (a wall's top and foot, a
                     cliff's edge). Anything lower is stepped onto or over. A
                     WALK cell (standable) is not an obstacle and its facet
                     slope is <= max_slope_deg. Slope alone never makes an
                     obstacle: a rough heightfield's steep little facets stop
                     the robot standing ON them, not NEAR them.
  3. free         -- walk cells farther than the PASSAGE half-width from every
                     obstacle cell (readiness `passage_half_width`: half the
                     narrowest horizontal extent of the collision geometry -- it
                     turns to fit a gap; Nav2's inscribed radius, Habitat's agent
                     radius). Without it, the footprint radius. A finite
                     rectangle also keeps it from its edge; a periodic one
                     wraps. This is the robot CENTRE's configuration space.
  4. reach        -- the 4-connected components of `free` that contain a seed
                     (a tile origin, or every point an authored spawn source
                     can put a robot on: a region's whole grid, a jitter disk's
                     samples -- a source is a seed GROUP, never only its
                     centre). No seed: the largest component (ties: first in
                     raster order).
  5. spawn / goal -- a spawn cell is a reach cell farther than the footprint
                     radius (circumscribed: a random yaw never intersects
                     geometry) from every obstacle; a goal cell is any reach
                     cell. Free (movable) entities never shape connectivity
                     (Habitat bakes from static geometry; they stay physics
                     bodies the policy pushes or avoids), but spawn and goal
                     keep their radius from where they stand at reset
                     (`blocked`). Both sample the reach components, so a goal
                     is always reachable from the episode's spawn.

Determinism: the same triangles, rectangle and parameters give the same bits
and the same digest on every machine (elementwise float64 numpy only, no BLAS,
no randomness). The digest covers the parameters, the grid and the four planes.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA = "unitport.reach_region/v1"
#: Default cell edge in metres. Twice the Isaac Lab generator's default
#: horizontal_scale (0.1 m), so a generated heightfield is supersampled 2x.
CELL_M = 0.05
#: Upper bound on cells per grid (2048 x 2048). A larger rectangle coarsens the
#: cell to the next whole millimetre that fits -- see grid_for().
MAX_CELLS = 1 << 22
#: Candidate (triangle, cell) pairs evaluated per batch; bounds peak memory.
_BATCH = 1 << 21
_EPS = 1e-9

#: Issue codes raised here; the canvas contract declares the same codes
#: (protocol/training_contract/index.json) so a refusal reads the same anywhere.
CODE_RADIUS_MISSING = "spawn_radius_missing"
CODE_REACH_EMPTY = "spawn_reach_empty"
CODE_INPUT_INVALID = "reach_input_invalid"
PLANES = ("walk", "free", "reach")
#: Planes present only when they differ from their fallback (spawn, goal -> reach; blocked -> none), so every grid
#: computed without a passage width or free entities keeps its digest.
EXTRA_PLANES = ("spawn", "goal", "blocked")
#: Free space kept above the robot's measured body height before a surface overhead stops counting as an obstacle.
CLEARANCE_MARGIN_M = 0.05


class ReachError(ValueError):
    """The reach grid cannot be produced; `code` names why (see CODE_*)."""

    def __init__(self, message: str, *, code: str, detail: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.detail = dict(detail or {})


@dataclass
class ReachRegion:
    origin: Tuple[float, float]
    cell_m: float
    shape: Tuple[int, int]            # (ny, nx): rows are y, columns are x
    periodic: bool
    params: Dict[str, Any]
    heights: np.ndarray               # float32 (ny, nx), NaN = void
    walk: np.ndarray                  # bool (ny, nx)
    free: np.ndarray
    reach: np.ndarray
    seeds: List[Dict[str, Any]] = field(default_factory=list)
    digest: str = ""
    spawn: Optional[np.ndarray] = None
    goal: Optional[np.ndarray] = None
    blocked: Optional[np.ndarray] = None

    def plane(self, name: str) -> np.ndarray:
        if name in PLANES:
            return getattr(self, name)
        if name in ("spawn", "goal"):
            own = getattr(self, name)
            return self.reach if own is None else own
        if name == "blocked":
            return np.zeros_like(self.walk) if self.blocked is None else self.blocked
        raise ReachError(f"unknown reach plane {name!r}", code=CODE_INPUT_INVALID)

    def stored_planes(self) -> Tuple[str, ...]:
        """The planes this grid carries (and its digest covers): PLANES, then each extra one it holds."""
        return PLANES + tuple(n for n in EXTRA_PLANES if getattr(self, n) is not None)

    @property
    def rect(self) -> Tuple[float, float, float, float]:
        x0, y0 = self.origin
        return (x0, y0, x0 + self.shape[1] * self.cell_m, y0 + self.shape[0] * self.cell_m)


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

def grid_for(rect: Sequence[float], cell_m: float = CELL_M) -> Tuple[Tuple[float, float], Tuple[int, int], float]:
    """(origin, (ny, nx), cell_m) for a rectangle (x0, y0, x1, y1).

    The grid starts at (x0, y0) and covers the rectangle with whole cells (the
    last row/column may overhang by less than one cell). When that needs more
    than MAX_CELLS cells, cell_m grows to the next whole millimetre that fits.
    """
    x0, y0, x1, y1 = (float(v) for v in rect)
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or not (x1 > x0 and y1 > y0):
        raise ReachError(f"reach rectangle {rect!r} is empty or not finite", code=CODE_INPUT_INVALID)
    cell = float(cell_m)
    if not (math.isfinite(cell) and cell > 0):
        raise ReachError(f"reach cell size {cell_m!r} must be positive", code=CODE_INPUT_INVALID)

    def dims(c: float) -> Tuple[int, int]:
        return (max(1, int(math.ceil((y1 - y0) / c - _EPS))), max(1, int(math.ceil((x1 - x0) / c - _EPS))))

    ny, nx = dims(cell)
    if ny * nx > MAX_CELLS:
        cell = math.ceil(math.sqrt((x1 - x0) * (y1 - y0) / MAX_CELLS) * 1000.0) / 1000.0
        ny, nx = dims(cell)
        while ny * nx > MAX_CELLS:
            cell += 0.001
            ny, nx = dims(cell)
    return (x0, y0), (ny, nx), cell


def _centres(origin, shape, cell):
    xs = origin[0] + (np.arange(shape[1], dtype=np.float64) + 0.5) * cell
    ys = origin[1] + (np.arange(shape[0], dtype=np.float64) + 0.5) * cell
    return xs, ys


# ---------------------------------------------------------------------------
# 1. Top surface
# ---------------------------------------------------------------------------

def _as_mesh(vertices, faces) -> Tuple[np.ndarray, np.ndarray]:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ReachError("reach geometry must be vertices (N, 3) and faces (M, 3)", code=CODE_INPUT_INVALID)
    if f.size and (f.min() < 0 or f.max() >= len(v)):
        raise ReachError("reach geometry has a face index outside its vertex table", code=CODE_INPUT_INVALID)
    if not np.isfinite(v).all():
        raise ReachError("reach geometry has a non-finite vertex", code=CODE_INPUT_INVALID)
    return v, f


def rasterize_top(vertices, faces, origin, shape, cell_m) -> Tuple[np.ndarray, np.ndarray]:
    """(heights, slope_rad) on the grid; NaN where no triangle covers a centre."""
    v, f = _as_mesh(vertices, faces)
    ny, nx = shape
    heights = np.full(ny * nx, -np.inf)
    slope = np.zeros(ny * nx)
    if not len(f):
        return np.full(shape, np.nan), slope.reshape(shape)
    tri = v[f]                                           # (M, 3, 3)
    x0, y0 = origin
    lo = tri[:, :, :2].min(axis=1)
    hi = tri[:, :, :2].max(axis=1)
    # cell index range whose centre lies inside the triangle's xy bbox
    ix0 = np.ceil((lo[:, 0] - x0) / cell_m - 0.5 - _EPS).astype(np.int64)
    ix1 = np.floor((hi[:, 0] - x0) / cell_m - 0.5 + _EPS).astype(np.int64)
    iy0 = np.ceil((lo[:, 1] - y0) / cell_m - 0.5 - _EPS).astype(np.int64)
    iy1 = np.floor((hi[:, 1] - y0) / cell_m - 0.5 + _EPS).astype(np.int64)
    np.clip(ix0, 0, None, out=ix0)
    np.clip(iy0, 0, None, out=iy0)
    np.clip(ix1, None, nx - 1, out=ix1)
    np.clip(iy1, None, ny - 1, out=iy1)

    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    span = np.maximum(hi - lo, 0).max(axis=1)
    flat = np.abs(area2) > 1e-12 * np.maximum(span * span, 1e-12)
    # facet slope from the 3D normal
    n = np.cross(b - a, c - a)
    nn = np.linalg.norm(n, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        tri_slope = np.where(nn > 0, np.arccos(np.clip(np.abs(n[:, 2]) / np.where(nn > 0, nn, 1), 0, 1)), 0.0)

    keep = flat & (ix1 >= ix0) & (iy1 >= iy0)
    _raster_flat(np.nonzero(keep)[0], a, b, c, area2, ix0, ix1, iy0, iy1, origin, cell_m, nx, heights)
    wall = (~flat) & (span > 0)
    _raster_walls(np.nonzero(wall)[0], tri, origin, cell_m, shape, heights)

    hit = np.isfinite(heights)
    # the slope of the facet that won each cell (ties: the steeper one)
    if keep.any():
        _winner_slope(np.nonzero(keep)[0], a, b, c, area2, ix0, ix1, iy0, iy1, origin, cell_m, nx,
                      heights, tri_slope, slope)
    out = np.where(hit, heights, np.nan).reshape(shape)
    return out, slope.reshape(shape)


def _candidates(ids, ix0, ix1, iy0, iy1):
    """Yield (triangle id per candidate, ix, iy) in bounded batches."""
    if not len(ids):
        return
    wx = ix1[ids] - ix0[ids] + 1
    wy = iy1[ids] - iy0[ids] + 1
    counts = wx * wy
    start = 0
    while start < len(ids):
        csum = np.cumsum(counts[start:])
        stop = start + max(1, int(np.searchsorted(csum, _BATCH, side="right")))
        sel = ids[start:stop]
        cnt = counts[start:stop]
        owner = np.repeat(np.arange(len(sel)), cnt)
        offs = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = wx[start:stop][owner]
        t = sel[owner]
        yield t, ix0[t] + offs % w, iy0[t] + offs // w
        start = stop


def _inside(t, ix, iy, a, b, c, area2, origin, cell):
    px = origin[0] + (ix + 0.5) * cell
    py = origin[1] + (iy + 0.5) * cell
    ax, ay, bx, by, cx, cy = a[t, 0], a[t, 1], b[t, 0], b[t, 1], c[t, 0], c[t, 1]
    d = area2[t]
    w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / d
    w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / d
    w2 = 1.0 - w0 - w1
    tol = -1e-9
    ok = (w0 >= tol) & (w1 >= tol) & (w2 >= tol)
    z = w0 * a[t, 2] + w1 * b[t, 2] + w2 * c[t, 2]
    return ok, z


def _raster_flat(ids, a, b, c, area2, ix0, ix1, iy0, iy1, origin, cell, nx, heights):
    for t, ix, iy in _candidates(ids, ix0, ix1, iy0, iy1):
        ok, z = _inside(t, ix, iy, a, b, c, area2, origin, cell)
        np.maximum.at(heights, (iy[ok] * nx + ix[ok]), z[ok])


def _winner_slope(ids, a, b, c, area2, ix0, ix1, iy0, iy1, origin, cell, nx, heights, tri_slope, slope):
    for t, ix, iy in _candidates(ids, ix0, ix1, iy0, iy1):
        ok, z = _inside(t, ix, iy, a, b, c, area2, origin, cell)
        flat_idx = iy * nx + ix
        win = ok & (z >= heights[flat_idx] - 1e-9)
        np.maximum.at(slope, flat_idx[win], tri_slope[t[win]])


def _raster_walls(ids, tri, origin, cell, shape, heights):
    """A triangle with no projected area marks the cells along its footprint."""
    if not len(ids):
        return
    ny, nx = shape
    xy = tri[ids, :, :2]
    ztop = tri[ids, :, 2].max(axis=1)
    # the footprint is a segment: the two projected vertices farthest apart
    d01 = np.linalg.norm(xy[:, 0] - xy[:, 1], axis=1)
    d02 = np.linalg.norm(xy[:, 0] - xy[:, 2], axis=1)
    d12 = np.linalg.norm(xy[:, 1] - xy[:, 2], axis=1)
    pick = np.argmax(np.stack([d01, d02, d12], axis=1), axis=1)
    pa = np.where(pick[:, None] == 2, xy[:, 1], xy[:, 0])
    pb = np.where(pick[:, None] == 0, xy[:, 1], xy[:, 2])
    length = np.linalg.norm(pb - pa, axis=1)
    steps = np.maximum(1, np.ceil(length / (0.5 * cell)).astype(np.int64)) + 1
    owner = np.repeat(np.arange(len(ids)), steps)
    k = np.arange(int(steps.sum())) - np.repeat(np.cumsum(steps) - steps, steps)
    s = k / np.maximum(steps[owner] - 1, 1)
    p = pa[owner] + (pb[owner] - pa[owner]) * s[:, None]
    ix = np.floor((p[:, 0] - origin[0]) / cell).astype(np.int64)
    iy = np.floor((p[:, 1] - origin[1]) / cell).astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    np.maximum.at(heights, iy[ok] * nx + ix[ok], ztop[owner][ok])


def _wall_cells(ids, tri, origin, cell, shape):
    """(triangle id, flat cell) of every cell a no-projected-area triangle's footprint segment crosses (unique)."""
    ny, nx = shape
    if not len(ids):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    xy = tri[ids, :, :2]
    d01 = np.linalg.norm(xy[:, 0] - xy[:, 1], axis=1)
    d02 = np.linalg.norm(xy[:, 0] - xy[:, 2], axis=1)
    d12 = np.linalg.norm(xy[:, 1] - xy[:, 2], axis=1)
    pick = np.argmax(np.stack([d01, d02, d12], axis=1), axis=1)
    pa = np.where(pick[:, None] == 2, xy[:, 1], xy[:, 0])
    pb = np.where(pick[:, None] == 0, xy[:, 1], xy[:, 2])
    length = np.linalg.norm(pb - pa, axis=1)
    steps = np.maximum(1, np.ceil(length / (0.5 * cell)).astype(np.int64)) + 1
    owner = np.repeat(np.arange(len(ids)), steps)
    k = np.arange(int(steps.sum())) - np.repeat(np.cumsum(steps) - steps, steps)
    s = k / np.maximum(steps[owner] - 1, 1)
    p = pa[owner] + (pb[owner] - pa[owner]) * s[:, None]
    ix = np.floor((p[:, 0] - origin[0]) / cell).astype(np.int64)
    iy = np.floor((p[:, 1] - origin[1]) / cell).astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    pair = np.unique(np.stack([ids[owner[ok]], iy[ok] * nx + ix[ok]], axis=1), axis=0)
    return pair[:, 0], pair[:, 1]


def rasterize_floor(vertices, faces, groups, origin, shape, cell_m, clearance_m,
                    solid_below=()) -> Tuple[np.ndarray, np.ndarray]:
    """(heights, slope_rad): per cell, the lowest top a robot fits on.

    groups: one id per face (one per collider). In a cell each group occupies [its lowest, its highest hit]
    (a group in ``solid_below`` -- a ground plane, a heightfield -- is solid all the way down: [-inf, highest]);
    overlapping or touching spans merge into blocks; the cell keeps the lowest block top with at least
    ``clearance_m`` to the next block above it (the topmost block always qualifies). Winding and face order
    never matter. One group and no clearance limit reproduce rasterize_top."""
    v, f = _as_mesh(vertices, faces)
    g = np.asarray(groups, dtype=np.int64).reshape(-1)
    if g.shape[0] != f.shape[0] or (g.size and g.min() < 0):
        raise ReachError("reach face groups must be one non-negative id per face", code=CODE_INPUT_INVALID)
    ny, nx = shape
    n = ny * nx
    clear = float(clearance_m)
    if not len(f):
        return np.full(shape, np.nan), np.zeros(shape)
    tri = v[f]
    x0, y0 = origin
    lo2 = tri[:, :, :2].min(axis=1)
    hi2 = tri[:, :, :2].max(axis=1)
    ix0 = np.clip(np.ceil((lo2[:, 0] - x0) / cell_m - 0.5 - _EPS).astype(np.int64), 0, None)
    ix1 = np.clip(np.floor((hi2[:, 0] - x0) / cell_m - 0.5 + _EPS).astype(np.int64), None, nx - 1)
    iy0 = np.clip(np.ceil((lo2[:, 1] - y0) / cell_m - 0.5 - _EPS).astype(np.int64), 0, None)
    iy1 = np.clip(np.floor((hi2[:, 1] - y0) / cell_m - 0.5 + _EPS).astype(np.int64), None, ny - 1)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    span = np.maximum(hi2 - lo2, 0).max(axis=1)
    flat = np.abs(area2) > 1e-12 * np.maximum(span * span, 1e-12)
    nrm = np.cross(b - a, c - a)
    nn = np.linalg.norm(nrm, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        tri_slope = np.where(nn > 0, np.arccos(np.clip(np.abs(nrm[:, 2]) / np.where(nn > 0, nn, 1), 0, 1)), 0.0)
    cells, grp, zs, sl = [], [], [], []
    keep = np.nonzero(flat & (ix1 >= ix0) & (iy1 >= iy0))[0]
    for t, ix, iy in _candidates(keep, ix0, ix1, iy0, iy1):
        ok, z = _inside(t, ix, iy, a, b, c, area2, origin, cell_m)
        cells.append(iy[ok] * nx + ix[ok]); grp.append(g[t[ok]]); zs.append(z[ok]); sl.append(tri_slope[t[ok]])
    wt, wc = _wall_cells(np.nonzero((~flat) & (span > 0))[0], tri, origin, cell_m, shape)
    if len(wt):
        zt = tri[wt, :, 2]
        for zcol in (zt.min(axis=1), zt.max(axis=1)):
            cells.append(wc); grp.append(g[wt]); zs.append(zcol); sl.append(np.zeros(len(wt)))
    heights = np.full(n, np.nan)
    slope = np.zeros(n)
    if not cells or not sum(len(x) for x in cells):
        return heights.reshape(shape), slope.reshape(shape)
    cell_h, grp_h = np.concatenate(cells), np.concatenate(grp)
    z_h, sl_h = np.concatenate(zs), np.concatenate(sl)
    # 1. per (cell, group): its span [lo, hi] and the slope of the facet at hi (ties: the steeper one)
    key = cell_h * (int(g.max()) + 1) + grp_h
    uk, inv = np.unique(key, return_inverse=True)
    lo = np.full(len(uk), np.inf)
    hi = np.full(len(uk), -np.inf)
    np.minimum.at(lo, inv, z_h)
    np.maximum.at(hi, inv, z_h)
    sh = np.zeros(len(uk))
    at_top = z_h >= hi[inv] - 1e-9
    np.maximum.at(sh, inv[at_top], sl_h[at_top])
    ec = uk // (int(g.max()) + 1)
    if len(solid_below):
        lo[np.isin(uk % (int(g.max()) + 1), np.asarray(list(solid_below), dtype=np.int64))] = -np.inf
    # 2. per cell: walk the spans upward by their low end, merging touching spans into blocks
    order = np.lexsort((hi, lo, ec))
    ec, lo, hi, sh = ec[order], lo[order], hi[order], sh[order]
    first = np.r_[0, np.nonzero(np.diff(ec))[0] + 1]
    rank = np.arange(len(ec)) - np.repeat(first, np.diff(np.r_[first, len(ec)]))
    top = np.full(n, -np.inf)
    tsl = np.zeros(n)
    have = np.zeros(n, dtype=bool)
    done = np.zeros(n, dtype=bool)
    for k in range(int(rank.max()) + 1):
        sel = rank == k
        cc, ll, hh, ss = ec[sel], lo[sel], hi[sel], sh[sel]
        starts = have[cc] & (ll > top[cc] + 1e-9)
        with np.errstate(invalid="ignore"):
            fits = starts & ~done[cc] & (ll - top[cc] >= clear - 1e-12)
        heights[cc[fits]] = top[cc[fits]]
        slope[cc[fits]] = tsl[cc[fits]]
        done[cc[fits]] = True
        fresh = starts | ~have[cc]
        cur = np.where(fresh, -np.inf, top[cc])
        cs = np.where(fresh, 0.0, tsl[cc])
        tsl[cc] = np.where(hh > cur + 1e-9, ss, np.where(hh >= cur - 1e-9, np.maximum(cs, ss), cs))
        top[cc] = np.maximum(cur, hh)
        have[cc] = True
    last = have & ~done
    heights[last] = top[last]
    slope[last] = tsl[last]
    return heights.reshape(shape), slope.reshape(shape)


def coverage(vertices, faces, origin, shape, cell_m) -> np.ndarray:
    """Cells any of these triangles covers (a hit at the centre, or a vertical face's footprint)."""
    h, _ = rasterize_top(vertices, faces, origin, shape, cell_m)
    return np.isfinite(h)


# ---------------------------------------------------------------------------
# 2. Walkable
# ---------------------------------------------------------------------------

def _shift(a: np.ndarray, dy: int, dx: int, periodic: bool, fill):
    """b[y, x] = a[y + dy, x + dx]; outside the grid is `fill` unless periodic."""
    if periodic:
        return np.roll(np.roll(a, -dy, axis=0), -dx, axis=1)
    out = np.full_like(a, fill)
    ny, nx = a.shape
    ys, yd = (slice(dy, ny), slice(0, ny - dy)) if dy >= 0 else (slice(0, ny + dy), slice(-dy, ny))
    xs, xd = (slice(dx, nx), slice(0, nx - dx)) if dx >= 0 else (slice(0, nx + dx), slice(-dx, nx))
    out[yd, xd] = a[ys, xs]
    return out


def obstacles(heights: np.ndarray, max_step_m: float, periodic: bool = False) -> np.ndarray:
    """Obstacle cells: a void, or a cell whose |dz| to some 4-neighbour exceeds max_step_m (stage 2)."""
    h = np.asarray(heights, dtype=np.float64)
    obstacle = ~np.isfinite(h)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        # outside a finite grid is not a neighbour: the edge erosion handles it
        nb = _shift(h, dy, dx, periodic, np.inf)
        outside = np.isinf(nb)
        with np.errstate(invalid="ignore"):
            near = np.abs(nb - h) <= float(max_step_m) + 1e-12
        obstacle |= ~(near | outside)
    return obstacle


def classify(heights: np.ndarray, slope: np.ndarray, max_step_m: float, max_slope_deg: float,
             periodic: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """(walk, obstacle) planes; see the module docstring, stage 2."""
    obstacle = obstacles(heights, max_step_m, periodic)
    walk = ~obstacle & (np.asarray(slope) <= math.radians(float(max_slope_deg)) + 1e-12)
    return walk, obstacle


# ---------------------------------------------------------------------------
# 3. Erosion by a disk
# ---------------------------------------------------------------------------

def disk_rows(radius_m: float, cell_m: float) -> List[Tuple[int, int]]:
    """[(dy, half_width)] of the cells whose centres lie within radius_m."""
    r = float(radius_m) / float(cell_m)
    R = int(math.floor(r + 1e-9))
    return [(dy, int(math.floor(math.sqrt(max(r * r - dy * dy, 0.0)) + 1e-9))) for dy in range(-R, R + 1)]


def erode(mask: np.ndarray, radius_m: float, cell_m: float, periodic: bool = False,
          outside: bool = False) -> np.ndarray:
    """True where every cell centre within radius_m is True.

    Outside a finite grid counts as ``outside`` (False: the radius is also kept from
    the rectangle's edge); a periodic grid wraps. O(rows_in_disk * cells).
    """
    m = np.asarray(mask, dtype=bool)
    if radius_m <= 0:
        return m.copy()
    rows = disk_rows(radius_m, cell_m)
    R = max(abs(dy) for dy, _ in rows)
    W = max(w for _, w in rows)
    blocked = (~m).astype(np.int32)
    if periodic:
        pad = np.pad(blocked, ((R, R), (W, W)), mode="wrap")
    else:
        pad = np.pad(blocked, ((R, R), (W, W)), mode="constant", constant_values=0 if outside else 1)
    cs = np.concatenate([np.zeros((pad.shape[0], 1), np.int64), np.cumsum(pad, axis=1)], axis=1)
    ny, nx = m.shape
    hit = np.zeros((ny, nx), dtype=bool)
    cols = np.arange(nx) + W
    for dy, w in rows:
        band = cs[R + dy: R + dy + ny]
        hit |= (band[:, cols + w + 1] - band[:, cols - w]) > 0
    return ~hit


def dilate(mask: np.ndarray, radius_m: float, cell_m: float, periodic: bool = False) -> np.ndarray:
    """True where some True cell centre lies within radius_m (outside a finite grid is not True)."""
    return ~erode(~np.asarray(mask, dtype=bool), radius_m, cell_m, periodic, outside=True)


# ---------------------------------------------------------------------------
# 4. Connected components
# ---------------------------------------------------------------------------

def components(mask: np.ndarray, periodic: bool = False) -> np.ndarray:
    """4-connected labels (the smallest flat index in each component); -1 outside."""
    m = np.asarray(mask, dtype=bool)
    ny, nx = m.shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    us, vs = [], []
    for dy, dx in ((0, 1), (1, 0)):
        if periodic:
            nb, nbm = np.roll(np.roll(idx, -dy, 0), -dx, 1), np.roll(np.roll(m, -dy, 0), -dx, 1)
            e = m & nbm
            us.append(idx[e]); vs.append(nb[e])
        else:
            a = m[: ny - dy, : nx - dx] & m[dy:, dx:]
            us.append(idx[: ny - dy, : nx - dx][a]); vs.append(idx[dy:, dx:][a])
    u = np.concatenate(us) if us else np.zeros(0, np.int64)
    v = np.concatenate(vs) if vs else np.zeros(0, np.int64)
    parent = np.arange(ny * nx)
    while True:
        pu, pv = parent[u], parent[v]
        lo, hi = np.minimum(pu, pv), np.maximum(pu, pv)
        diff = lo != hi
        if not diff.any():
            break
        np.minimum.at(parent, hi[diff], lo[diff])
        while True:
            gp = parent[parent]
            if np.array_equal(gp, parent):
                break
            parent = gp
    lab = parent.reshape(ny, nx)
    return np.where(m, lab, -1)


# ---------------------------------------------------------------------------
# The producer
# ---------------------------------------------------------------------------

def _check_params(robot_radius_m, max_step_m, max_slope_deg, boundary, need_radius=True):
    r = None
    if robot_radius_m is None and need_radius:
        raise ReachError("the robot's footprint radius is not measured, so no spawn or goal can be "
                         "kept clear of walls and drops", code=CODE_RADIUS_MISSING)
    if robot_radius_m is not None:
        try:
            r = float(robot_radius_m)
        except (TypeError, ValueError):
            raise ReachError(f"footprint radius {robot_radius_m!r} is not a number", code=CODE_RADIUS_MISSING)
        if not (math.isfinite(r) and r > 0):
            raise ReachError(f"footprint radius {robot_radius_m!r} must be a positive number of metres",
                             code=CODE_RADIUS_MISSING)
    s, a = float(max_step_m), float(max_slope_deg)
    if not (math.isfinite(s) and s >= 0):
        raise ReachError(f"step budget {max_step_m!r} must be >= 0 m", code=CODE_INPUT_INVALID)
    if not (math.isfinite(a) and 0 <= a < 90):
        raise ReachError(f"slope budget {max_slope_deg!r} must be in [0, 90) degrees", code=CODE_INPUT_INVALID)
    if boundary not in ("finite", "periodic"):
        raise ReachError(f"boundary {boundary!r} must be 'finite' or 'periodic'", code=CODE_INPUT_INVALID)
    return r, s, a


def _optional_length(value, what: str) -> Optional[float]:
    """A measured robot length in metres, or None when it is not measured (never a guessed one)."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ReachError(f"{what} {value!r} is not a number", code=CODE_INPUT_INVALID)
    if isinstance(value, bool) or not (math.isfinite(v) and v > 0):
        raise ReachError(f"{what} {value!r} must be a positive number of metres", code=CODE_INPUT_INVALID)
    return v


def _cell_of(origin, shape, cell, x, y, periodic):
    ix = int(math.floor((x - origin[0]) / cell))
    iy = int(math.floor((y - origin[1]) / cell))
    if periodic:
        return iy % shape[0], ix % shape[1]
    if 0 <= ix < shape[1] and 0 <= iy < shape[0]:
        return iy, ix
    return None


def _resolve_seed(free, origin, cell, xy, snap_m, periodic):
    at = _cell_of(origin, free.shape, cell, xy[0], xy[1], periodic)
    if at is None:
        return None
    iy, ix = at
    if free[iy, ix]:
        return iy, ix
    best = None
    for dy, w in disk_rows(snap_m, cell):
        for dx in range(-w, w + 1):
            y, x = iy + dy, ix + dx
            if periodic:
                y, x = y % free.shape[0], x % free.shape[1]
            elif not (0 <= y < free.shape[0] and 0 <= x < free.shape[1]):
                continue
            if free[y, x]:
                key = (dy * dy + dx * dx, dy, dx)
                if best is None or key < best[0]:
                    best = (key, (y, x))
    return best[1] if best else None


def _seed_group(seed) -> List[Tuple[float, float]]:
    """A seed is one point (x, y) or a group of points (one spawn source's spread)."""
    pts = list(seed)
    if pts and isinstance(pts[0], (list, tuple, np.ndarray)):
        group = [(float(p[0]), float(p[1])) for p in pts]
    else:
        group = [(float(pts[0]), float(pts[1]))]
    if not group:
        raise ReachError("a seed group holds no point", code=CODE_INPUT_INVALID)
    return group


def compute(vertices, faces, rect: Sequence[float], *, robot_radius_m, max_step_m: float,
            max_slope_deg: float, cell_m: float = CELL_M, boundary: str = "finite",
            seeds: Optional[Iterable[Sequence[float]]] = None, allow_empty: bool = False,
            where: str = "", blockers=None, reach: bool = True, passage_m=None, robot_height_m=None,
            face_groups=None, solid_below=()) -> ReachRegion:
    """The reach grid of one rectangle of collision geometry.

    vertices/faces: world metres, Z up (any triangles; only those overlapping the
    rectangle are read). seeds: world (x, y) points, or groups of points (one
    spawn source's spread), whose components are reached (each point snaps to the
    nearest free cell within robot_radius_m). Raises
    ReachError(code=spawn_reach_empty) when the reach (or spawn) plane is empty,
    unless allow_empty; `where` names the scene / tile in that message.

    passage_m: the robot's measured passage half-width; connectivity erodes by it
    (None: by robot_radius_m). robot_height_m + face_groups (one id per face, one per
    collider; ``solid_below`` the groups that are ground half-spaces): the
    floor-and-clearance surface rule (rasterize_floor) instead of the top hit. blockers: (vertices, faces) of free entities at their reset pose:
    they never change the surface or connectivity; spawn and goal keep their radius
    from the cells they cover (plane ``blocked``).
    reach=False: only the walk plane (the obstacle pool needs no robot radius);
    free and reach stay empty and robot_radius_m may be None.
    """
    r, s, a = _check_params(robot_radius_m, max_step_m, max_slope_deg, boundary, need_radius=reach)
    p_m = _optional_length(passage_m, "passage half-width")
    h_m = _optional_length(robot_height_m, "robot height")
    periodic = boundary == "periodic"
    origin, shape, cell = grid_for(rect, cell_m)
    x0, y0 = origin
    x1, y1 = x0 + shape[1] * cell, y0 + shape[0] * cell

    def overlapping(v, f):
        if not len(f):
            return np.zeros(0, dtype=bool)
        tri = v[f]
        lo, hi = tri[:, :, :2].min(axis=1), tri[:, :, :2].max(axis=1)
        return (hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1)

    v, f = _as_mesh(vertices, faces)
    inside = overlapping(v, f)
    floor_rule = face_groups is not None and h_m is not None
    if floor_rule:
        gid = np.asarray(face_groups, dtype=np.int64).reshape(-1)
        if gid.shape[0] != f.shape[0]:
            raise ReachError("reach face groups must be one id per face", code=CODE_INPUT_INVALID)
        heights, slope = rasterize_floor(v, f[inside], gid[inside], origin, shape, cell, h_m + CLEARANCE_MARGIN_M,
                                         solid_below)
    else:
        heights, slope = rasterize_top(v, f[inside], origin, shape, cell)
    n_block = 0
    blocked = None
    if blockers is not None:
        bv, bf = _as_mesh(*blockers)
        bf = bf[overlapping(bv, bf)]
        n_block = int(len(bf))
        if n_block:
            blocked = coverage(bv, bf, origin, shape, cell)
    walk, obstacle = classify(heights, slope, s, a, periodic)
    groups = [_seed_group(p) for p in (seeds or [])]
    seed_rows: List[Dict[str, Any]] = []
    spawn_plane = goal_plane = None
    if reach:
        r_pass = r if p_m is None else p_m
        free = walk & erode(~obstacle, r_pass, cell, periodic)
        labels = components(free, periodic)
        chosen: List[int] = []
        for group in groups:
            # every point of a source group joins its component; the row reports the first point's cell, else the
            # first point of the group that snaps (a region whose centre sits beside furniture still stands)
            got_all = [_resolve_seed(free, origin, cell, p, r, periodic) for p in group]
            got = next((g for g in got_all if g), None)
            row = {"xy": [group[0][0], group[0][1]], "cell": list(got) if got else None}
            if len(group) > 1:
                row["points"] = len(group)
                row["joined"] = sum(1 for g in got_all if g)
            seed_rows.append(row)
            chosen.extend(int(labels[g]) for g in got_all if g)
        if not groups and free.any():
            vals, counts = np.unique(labels[labels >= 0], return_counts=True)
            chosen = [int(vals[np.argmax(counts)])]
        reach_plane = (np.isin(labels, np.array(sorted(set(chosen)), dtype=np.int64)) if chosen
                       else np.zeros_like(free))
        if p_m is not None or blocked is not None:
            # spawn: the circumscribed footprint clear of obstacles and of free entities; goal: the passage clear of them
            spawn_plane = reach_plane & erode(~obstacle, r, cell, periodic)
            if blocked is not None:
                spawn_plane &= ~dilate(blocked, r, cell, periodic)
                goal_plane = reach_plane & ~dilate(blocked, r_pass, cell, periodic)
    else:
        free = np.zeros_like(walk)
        reach_plane = np.zeros_like(walk)
    params = {"robot_radius_m": r, "max_step_m": s, "max_slope_deg": a, "boundary": boundary,
              "seeds": [list(g[0]) if len(g) == 1 else [list(p) for p in g] for g in groups]}
    # Only present when used, so every grid computed before these options keeps its digest.
    if n_block:
        params["blockers"] = n_block
    if not reach:
        params["planes"] = "walk"
    if p_m is not None:
        params["passage_m"] = p_m
    if floor_rule:
        params["robot_height_m"] = h_m
        params["clearance_m"] = round(h_m + CLEARANCE_MARGIN_M, 9)
    region = ReachRegion(origin=origin, cell_m=cell, shape=shape, periodic=periodic, params=params,
                         heights=heights.astype(np.float32), walk=walk, free=free, reach=reach_plane,
                         seeds=seed_rows, spawn=spawn_plane, goal=goal_plane, blocked=blocked)
    region.digest = digest(region)
    if reach and not allow_empty and not region.plane("spawn").any():
        raise ReachError(empty_message(region, where), code=CODE_REACH_EMPTY,
                         detail={"where": where, "walk_cells": int(walk.sum()), "free_cells": int(free.sum()),
                                 "seeds": seed_rows, "params": params})
    return region


def empty_message(region: ReachRegion, where: str = "") -> str:
    p = region.params
    at = f" in {where}" if where else ""
    if not region.walk.any():
        why = (f"no cell{at} is standable within a {p['max_step_m']:g} m step and a "
               f"{p['max_slope_deg']:g} deg slope")
    elif not region.free.any():
        if "passage_m" in p:
            why = (f"no standable place{at} keeps {p['passage_m']:g} m (the robot's passage half-width) "
                   f"from every wall, drop and edge")
        else:
            why = (f"no standable place{at} keeps {p['robot_radius_m']:g} m (the robot's footprint radius) "
                   f"from every wall, drop and edge")
    elif region.reach.any():
        why = (f"no reachable place{at} keeps {p['robot_radius_m']:g} m (the robot's footprint radius, room to "
               f"start at any heading) from every wall, drop, edge and free object")
    else:
        unresolved = [s["xy"] for s in region.seeds if s["cell"] is None]
        why = (f"the spawn point(s) {unresolved} have no standable place within "
               f"{p['robot_radius_m']:g} m{at}")
    return "No reachable area: " + why + "."


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

#: Directions the span is measured along (1 degree apart: under-reads a true diameter by < 4e-5).
SPAN_DIRECTIONS = 180


def component_spans(region: ReachRegion) -> Tuple[np.ndarray, Dict[int, float]]:
    """(labels of the reach plane, {label: span}): span = the largest distance between two cell centres of one
    4-connected reach component, metres. A goal sampler that needs a spawn at least ``d`` from its goal finds one
    in a component exactly when its span is >= d (a connected component takes every distance up to its span).
    Measured as the widest projection over SPAN_DIRECTIONS directions, on the component's boundary cells only.
    A periodic plane wraps, so a component there has no bounded span: every span reads inf."""
    labels = components(region.reach, region.periodic)
    m = labels >= 0
    if not m.any():
        return labels, {}
    if region.periodic:
        return labels, {int(u): math.inf for u in np.unique(labels[m])}
    inner = m.copy()
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        inner &= _shift(labels, dy, dx, region.periodic, -1) == labels
    ys, xs = np.nonzero(m & ~inner)
    lab = labels[ys, xs]
    uniq, inv = np.unique(lab, return_inverse=True)
    cx = region.origin[0] + (xs + 0.5) * region.cell_m
    cy = region.origin[1] + (ys + 0.5) * region.cell_m
    best = np.zeros(len(uniq))
    for k in range(SPAN_DIRECTIONS):
        t = math.pi * k / SPAN_DIRECTIONS
        proj = cx * math.cos(t) + cy * math.sin(t)
        hi = np.full(len(uniq), -np.inf)
        lo = np.full(len(uniq), np.inf)
        np.maximum.at(hi, inv, proj)
        np.minimum.at(lo, inv, proj)
        np.maximum(best, hi - lo, out=best)
    return labels, {int(u): float(v) for u, v in zip(uniq, best)}


def max_span(region: ReachRegion) -> Optional[float]:
    """The largest span of any one reach component, metres (0.0 on an empty plane, None on a periodic one)."""
    if region.periodic:
        return None
    _labels, spans = component_spans(region)
    return round(max(spans.values()), 4) if spans else 0.0


def surface_z(region: ReachRegion, xy) -> np.ndarray:
    """Top-surface height at world points (nearest cell); NaN outside / void."""
    p = np.atleast_2d(np.asarray(xy, dtype=np.float64))
    ny, nx = region.shape
    ix = np.floor((p[:, 0] - region.origin[0]) / region.cell_m).astype(np.int64)
    iy = np.floor((p[:, 1] - region.origin[1]) / region.cell_m).astype(np.int64)
    if region.periodic:
        ix, iy = ix % nx, iy % ny
        return region.heights[iy, ix].astype(np.float64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    out = np.full(len(p), np.nan)
    out[ok] = region.heights[iy[ok], ix[ok]]
    return out


def cell_centres(region: ReachRegion, plane: str = "reach") -> np.ndarray:
    """(K, 2) world xy of every cell in a plane, in raster order."""
    iy, ix = np.nonzero(region.plane(plane))
    return np.stack([region.origin[0] + (ix + 0.5) * region.cell_m,
                     region.origin[1] + (iy + 0.5) * region.cell_m], axis=1)


def sample(region: ReachRegion, k: int, rng: np.random.Generator, plane: str = "reach") -> np.ndarray:
    """k world xy cell centres drawn uniformly (with replacement) from a plane."""
    pts = cell_centres(region, plane)
    if not len(pts):
        raise ReachError(empty_message(region), code=CODE_REACH_EMPTY)
    return pts[rng.integers(0, len(pts), size=int(k))]


# ---------------------------------------------------------------------------
# Derived planes (consumers: obstacle pool, Reaction wall clearance; Part 12.4)
# ---------------------------------------------------------------------------

def obstacle_plane(region: ReachRegion) -> np.ndarray:
    """The obstacle cells of stage 2, re-derived from the shipped heights and step budget (same bits)."""
    return obstacles(region.heights, region.params["max_step_m"], region.periodic)


def placement_plane(region: ReachRegion, radius_m: float) -> np.ndarray:
    """Cells where an object of footprint radius `radius_m` rests on standable ground only:
    the walk plane minus the free entities' cells, eroded by that radius (a finite edge counts as not walkable)."""
    return erode(region.walk & ~region.plane("blocked"), float(radius_m), region.cell_m, region.periodic)


def top_within(region: ReachRegion, radius_m: float) -> np.ndarray:
    """Per cell, the highest surface within the square of half-width radius_m (a superset of the
    disk), so an object of that radius set at this height + half its size never sinks. NaN where
    the square holds no surface at all."""
    h = np.where(np.isfinite(region.heights), region.heights.astype(np.float64), -np.inf)
    w = int(math.floor(float(radius_m) / region.cell_m + 1e-9))
    out = h.copy()
    for axis_dy, axis_dx in ((0, 1), (1, 0)):
        acc = out.copy()
        for k in range(1, w + 1):
            for sgn in (1, -1):
                acc = np.maximum(acc, _shift(out, sgn * k * axis_dy, sgn * k * axis_dx, region.periodic, -np.inf))
        out = acc
    return np.where(np.isfinite(out), out, np.nan)


def _row_gap(mask: np.ndarray, periodic: bool) -> np.ndarray:
    """Per cell, the number of cells along x to the nearest True in its row (inf when none)."""
    ny, nx = mask.shape
    if periodic:
        tiled = _row_gap(np.concatenate([mask, mask, mask], axis=1), False)
        return tiled[:, nx:2 * nx]
    idx = np.broadcast_to(np.arange(nx, dtype=np.float64), (ny, nx))
    left = np.where(mask, idx, -np.inf)
    left = np.maximum.accumulate(left, axis=1)
    right = np.where(mask, idx, np.inf)
    right = np.minimum.accumulate(right[:, ::-1], axis=1)[:, ::-1]
    return np.minimum(idx - left, right - idx)


def wall_distance(region: ReachRegion, cap_m: float) -> np.ndarray:
    """Metres from each cell centre to the nearest obstacle cell centre, capped at cap_m.

    Exact Euclidean on cell centres within the cap: an exact distance along each row, then the
    minimum over the rows within the cap. Outside a finite grid is not an obstacle.
    """
    obst = obstacle_plane(region)
    cell = region.cell_m
    k = int(math.ceil(float(cap_m) / cell))
    gx = _row_gap(obst, region.periodic)
    best = np.full(obst.shape, np.inf)
    for dy in range(-k, k + 1):
        g = _shift(gx, dy, 0, region.periodic, np.inf)
        best = np.minimum(best, np.sqrt(g * g + float(dy * dy)))
    return np.minimum(best * cell, float(cap_m))


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------

def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _header(region: ReachRegion) -> Dict[str, Any]:
    return {"schema": SCHEMA, "origin": [float(region.origin[0]), float(region.origin[1])],
            "cell_m": float(region.cell_m), "shape": [int(region.shape[0]), int(region.shape[1])],
            "periodic": bool(region.periodic), "params": region.params}


def digest(region: ReachRegion) -> str:
    h = hashlib.sha256(_canon(_header(region)))
    h.update(np.ascontiguousarray(region.heights.astype("<f4")).tobytes())
    for name in region.stored_planes():
        if name in EXTRA_PLANES:
            h.update(name.encode("ascii"))
        h.update(np.packbits(np.ascontiguousarray(region.plane(name)), axis=None).tobytes())
    return h.hexdigest()


def _enc(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def _dec(text: str) -> bytes:
    return zlib.decompress(base64.b64decode(text, validate=True))


def pack(region: ReachRegion) -> Dict[str, Any]:
    """JSON-safe transport form (zlib + base64; heights float32, planes bit-packed)."""
    out = _header(region)
    out["seeds_resolved"] = region.seeds
    out["heights_f32"] = _enc(np.ascontiguousarray(region.heights.astype("<f4")).tobytes())
    for name in region.stored_planes():
        out[name] = _enc(np.packbits(np.ascontiguousarray(region.plane(name)), axis=None).tobytes())
    out["digest"] = region.digest or digest(region)
    return out


def unpack(doc: Dict[str, Any]) -> ReachRegion:
    """Inverse of pack(); refuses a document whose digest does not match."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ReachError(f"not a {SCHEMA} document", code=CODE_INPUT_INVALID)
    ny, nx = (int(v) for v in doc["shape"])
    n = ny * nx
    heights = np.frombuffer(_dec(doc["heights_f32"]), dtype="<f4")
    if heights.size != n:
        raise ReachError("reach heights do not match the grid shape", code=CODE_INPUT_INVALID)
    planes = {}
    for name in PLANES + tuple(x for x in EXTRA_PLANES if x in doc):
        bits = np.unpackbits(np.frombuffer(_dec(doc[name]), dtype=np.uint8))[:n]
        if bits.size != n:
            raise ReachError(f"reach plane {name} does not match the grid shape", code=CODE_INPUT_INVALID)
        planes[name] = bits.astype(bool).reshape(ny, nx)
    region = ReachRegion(origin=(float(doc["origin"][0]), float(doc["origin"][1])), cell_m=float(doc["cell_m"]),
                         shape=(ny, nx), periodic=bool(doc["periodic"]), params=dict(doc["params"]),
                         heights=heights.astype(np.float32).reshape(ny, nx), seeds=list(doc.get("seeds_resolved") or []),
                         **planes)
    region.digest = digest(region)
    if region.digest != doc.get("digest"):
        raise ReachError("reach grid digest mismatch: the grid is not the one that was compiled",
                         code=CODE_INPUT_INVALID)
    return region
