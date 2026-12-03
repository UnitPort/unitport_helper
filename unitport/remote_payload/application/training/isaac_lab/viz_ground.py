# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0

"""The ground under the streamed env, sampled from the training stage itself.

WHY THIS EXISTS (knowledges/training_stream_design.md, TS-D21)
The live view used to draw a terrain the BROWSER generated from the canvas
settings at a fixed preview difficulty. The streamed env stands on its own
curriculum tile -- another difficulty, another sub-terrain, another random
draw -- so the feet landed on bumps nobody drew and sank into bumps that were
not there. The pose was right; the ground was not this run's ground.

WHAT IS SAMPLED
Every visible ``UsdGeom.Mesh`` under the terrain prim, in world coordinates.
That is the same USD mesh the height scanner reads. Newton's solid skin
(terrain_boundary_runtime._unitport_solid_ground) changes only the collision
model, never the USD, so this is the authored surface.

HOW
The mesh is read once, on the caller's thread, then rasterised ONCE into a
"highest surface" height map on a background thread. The thread emits nothing,
so it cannot answer a liveness question for the training loop (TS-D11). Every
window afterwards is a slice. Periodic terrain is sampled modulo its mirrored
supercell, the same period the env rebases against.

Pure numpy below ``collect_ground_mesh``, so the geometry is testable anywhere.
"""

from __future__ import annotations

import base64
import math
import threading
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

#: Grid step of the height map, metres. The rough generator's own horizontal
#: scale, so a heightfield tile's vertices are sampled exactly.
GROUND_RES = 0.1
#: Samples per side of one window: 121 at 0.1 m is 12 m square.
GROUND_N = 121
#: Height quantum of the wire format, metres. int16 then spans +/-65 m.
GROUND_DZ = 0.002
GROUND_MISSING = -32768
#: Re-cut the window around the robot once it is this far from the centre.
RECENTER_M = 3.0
#: Resend the current window this often (sim seconds) for viewers that arrive
#: after a relay instance lost the last one.
RESEND_S = 30.0
#: The agent reads trainer stdout with asyncio's 64 KiB line limit; a longer
#: line breaks its whole stdout pump. Stay well under it.
MAX_LINE_BYTES = 60_000
#: Height-map cells. Past this the grid step doubles until it fits.
MAX_CELLS = 16_000_000
#: Triangle/grid-point candidate pairs per rasterisation chunk.
PAIR_CHUNK = 1_000_000


# ── geometry (pure numpy) ──────────────────────────────────────────────────

def triangulate(counts, indices) -> np.ndarray:
    """Fan-triangulate a USD face list into (T, 3) vertex indices."""
    counts = np.asarray(counts, dtype=np.int64).reshape(-1)
    indices = np.asarray(indices, dtype=np.int64).reshape(-1)
    if counts.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    if bool((counts == 3).all()):
        return indices.reshape(-1, 3)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    per = np.clip(counts - 2, 0, None)
    total = int(per.sum())
    face = np.repeat(np.arange(counts.size), per)
    k = np.arange(total) - np.repeat(np.cumsum(per) - per, per) + 1
    o = starts[face]
    return np.stack((indices[o], indices[o + k], indices[o + k + 1]), axis=1)


def rasterize_top(points, tris, x0: float, y0: float, res: float,
                  nx: int, ny: int) -> np.ndarray:
    """Highest surface at every grid point (x0 + i*res, y0 + j*res).

    Returns float32 (ny, nx); NaN where no triangle covers the point. A face
    that is vertical in plan (a riser, a skirt wall) covers no point and
    contributes nothing; the top it meets is carried by the faces beside it.
    """
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    T = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    H = np.full(nx * ny, -np.inf, dtype=np.float64)
    if T.shape[0] == 0 or nx <= 0 or ny <= 0:
        return np.full((ny, nx), np.nan, dtype=np.float32)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    keep = np.abs(d) > 1e-12
    a, b, c, d = a[keep], b[keep], c[keep], d[keep]
    xs = np.stack((a[:, 0], b[:, 0], c[:, 0]))
    ys = np.stack((a[:, 1], b[:, 1], c[:, 1]))
    tol = 1e-6
    i0 = np.clip(np.ceil((xs.min(axis=0) - x0) / res - tol), 0, None).astype(np.int64)
    i1 = np.clip(np.floor((xs.max(axis=0) - x0) / res + tol), None, nx - 1).astype(np.int64)
    j0 = np.clip(np.ceil((ys.min(axis=0) - y0) / res - tol), 0, None).astype(np.int64)
    j1 = np.clip(np.floor((ys.max(axis=0) - y0) / res + tol), None, ny - 1).astype(np.int64)
    wi = np.clip(i1 - i0 + 1, 0, None)
    wj = np.clip(j1 - j0 + 1, 0, None)
    counts = wi * wj
    live = np.nonzero(counts)[0]
    eps = 1e-9
    pos = 0
    while pos < live.size:
        # Grow the chunk until it holds PAIR_CHUNK candidates (at least one triangle).
        csum = np.cumsum(counts[live[pos:]])
        end = pos + max(1, int(np.searchsorted(csum, PAIR_CHUNK, side="right")))
        sel = live[pos:end]
        pos = end
        cnt = counts[sel]
        tri = np.repeat(sel, cnt)
        k = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = wi[tri]
        ii = i0[tri] + k % w
        jj = j0[tri] + k // w
        px = x0 + ii * res
        py = y0 + jj * res
        ta, tb, tc, td = a[tri], b[tri], c[tri], d[tri]
        la = ((tb[:, 0] - px) * (tc[:, 1] - py) - (tc[:, 0] - px) * (tb[:, 1] - py)) / td
        lb = ((tc[:, 0] - px) * (ta[:, 1] - py) - (ta[:, 0] - px) * (tc[:, 1] - py)) / td
        lc = 1.0 - la - lb
        inside = (la >= -eps) & (lb >= -eps) & (lc >= -eps)
        z = la * ta[:, 2] + lb * tb[:, 2] + lc * tc[:, 2]
        np.maximum.at(H, (jj * nx + ii)[inside], z[inside])
    H[np.isneginf(H)] = np.nan
    return H.reshape(ny, nx).astype(np.float32)


class HeightMap:
    """A rasterised ground: one grid, optionally periodic."""

    def __init__(self, heights: np.ndarray, x0: float, y0: float, res: float,
                 periodic: bool) -> None:
        self.h = heights
        self.ny, self.nx = heights.shape
        self.x0, self.y0, self.res = float(x0), float(y0), float(res)
        self.periodic = bool(periodic)

    @classmethod
    def build(cls, points, tris, period: Optional[Tuple[float, float, float, float]] = None,
              res: float = GROUND_RES) -> "HeightMap":
        P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if P.shape[0] == 0:
            raise ValueError("the terrain has no mesh to sample")
        if period is not None:
            lx, ly, hx, hy = (float(v) for v in period)
            while True:
                nx, ny = (hx - lx) / res, (hy - ly) / res
                if abs(nx - round(nx)) > 1e-6 or abs(ny - round(ny)) > 1e-6:
                    raise ValueError("the terrain period %.3f x %.3f m is not a multiple of %.3f m"
                                     % (hx - lx, hy - ly, res))
                nx, ny = int(round(nx)), int(round(ny))
                if nx * ny <= MAX_CELLS:
                    break
                res *= 2.0
            x0, y0 = lx, ly
        else:
            lo, hi = P[:, :2].min(axis=0), P[:, :2].max(axis=0)
            while True:
                x0 = math.floor(lo[0] / res + 1e-9) * res
                y0 = math.floor(lo[1] / res + 1e-9) * res
                nx = int(math.floor((hi[0] - x0) / res + 1e-9)) + 1
                ny = int(math.floor((hi[1] - y0) / res + 1e-9)) + 1
                if nx * ny <= MAX_CELLS:
                    break
                res *= 2.0
        return cls(rasterize_top(P, tris, x0, y0, res, nx, ny), x0, y0, res, period is not None)

    def window(self, cx: float, cy: float, n: int = GROUND_N):
        """n x n samples on this grid, centred as near (cx, cy) as the grid allows.

        Returns (x_first, y_first, heights[n, n]); NaN where there is no surface.
        Coordinates are UNWRAPPED: on a periodic map the first sample keeps the
        caller's frame, only the lookup is taken modulo the period.
        """
        half = n // 2
        ic = int(round((cx - self.x0) / self.res))
        jc = int(round((cy - self.y0) / self.res))
        ii = ic - half + np.arange(n)
        jj = jc - half + np.arange(n)
        if self.periodic:
            out = self.h[np.ix_(jj % self.ny, ii % self.nx)]
        else:
            out = np.full((n, n), np.nan, dtype=np.float32)
            vi = (ii >= 0) & (ii < self.nx)
            vj = (jj >= 0) & (jj < self.ny)
            if vi.any() and vj.any():
                out[np.ix_(vj, vi)] = self.h[np.ix_(jj[vj], ii[vi])]
        return self.x0 + (ic - half) * self.res, self.y0 + (jc - half) * self.res, out


def encode_heights(h: np.ndarray, dz: float = GROUND_DZ) -> str:
    """int16 little-endian, row-major, GROUND_MISSING where NaN; base64."""
    q = np.round(np.nan_to_num(h, nan=0.0) / dz)
    q = np.clip(q, -32767, 32767).astype("<i2")
    q[np.isnan(h)] = GROUND_MISSING
    return base64.b64encode(q.tobytes()).decode("ascii")


def ground_frame(hmap: HeightMap, origin, rel_center, t: float, n: int = GROUND_N) -> Dict[str, Any]:
    """One `ground` frame in the env-relative frame the pose uses (TS-D21 ②)."""
    ox, oy, oz = (float(v) for v in origin)
    xf, yf, h = hmap.window(ox + float(rel_center[0]), oy + float(rel_center[1]), n)
    return {
        "kind": "ground", "ok": True, "t": round(float(t), 4),
        "x0": round(xf - ox, 6), "y0": round(yf - oy, 6), "res": hmap.res,
        "nx": n, "ny": n, "dz": GROUND_DZ, "h": encode_heights(h - oz),
    }


# ── the stage (Isaac Lab only) ─────────────────────────────────────────────

def collect_ground_mesh(base) -> Tuple[np.ndarray, np.ndarray]:
    """Every visible mesh under the terrain prim, as one world-space soup."""
    from pxr import Usd, UsdGeom
    from isaaclab.sim.utils import get_current_stage

    stage = get_current_stage()
    terrain = getattr(getattr(base, "scene", None), "terrain", None)
    root_path = str(getattr(getattr(terrain, "cfg", None), "prim_path", "") or "/World/ground")
    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        raise ValueError("no terrain prim at %s" % root_path)
    time = Usd.TimeCode.Default()
    cache = UsdGeom.XformCache(time)
    points, tris, offset = [], [], 0
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility(time) == UsdGeom.Tokens.invisible:
            continue
        mesh = UsdGeom.Mesh(prim)
        raw = mesh.GetPointsAttr().Get(time)
        if raw is None or len(raw) == 0:
            continue
        p = np.asarray(raw, dtype=np.float64).reshape(-1, 3)
        m = cache.GetLocalToWorldTransform(prim)
        M = np.array([[m[r][c] for c in range(4)] for r in range(4)], dtype=np.float64)
        p = p @ M[:3, :3] + M[3, :3]
        t = triangulate(mesh.GetFaceVertexCountsAttr().Get(time) or [],
                        mesh.GetFaceVertexIndicesAttr().Get(time) or [])
        if t.size == 0:
            continue
        points.append(p)
        tris.append(t + offset)
        offset += p.shape[0]
    if not points:
        raise ValueError("no visible mesh under %s" % root_path)
    return np.concatenate(points), np.concatenate(tris)


class GroundSource:
    """The rasterised ground of one run: read now, built on a thread, then sliced."""

    def __init__(self, base, note: Callable[..., Any]) -> None:
        self._note = note
        self._map: Optional[HeightMap] = None
        self._why: Optional[str] = None
        self._done = threading.Event()
        try:
            points, tris = collect_ground_mesh(base)
            period = getattr(base, "_unitport_period", None)
        except Exception as exc:  # noqa: BLE001 - a picture never ends a run
            self._fail("%s: %s" % (type(exc).__name__, exc))
            return
        threading.Thread(target=self._build, args=(points, tris, period),
                         name="unitport-viz-ground", daemon=True).start()

    def _build(self, points, tris, period) -> None:
        try:
            self._map = HeightMap.build(points, tris, period)
        except Exception as exc:  # noqa: BLE001
            self._fail("%s: %s" % (type(exc).__name__, exc))
            return
        self._done.set()

    def _fail(self, why: str) -> None:
        self._why = why
        self._note("[unitport] the live view cannot draw this run's ground: %s. "
                   "Training is unaffected." % why, flush=True)
        self._done.set()

    @property
    def ready(self) -> bool:
        return self._done.is_set()

    @property
    def why(self) -> Optional[str]:
        return self._why

    @property
    def map(self) -> Optional[HeightMap]:
        return self._map


class GroundTrack:
    """When one stream (live, or a clip) needs a new window."""

    def __init__(self) -> None:
        self.origin: Optional[np.ndarray] = None
        self.center: Optional[np.ndarray] = None
        self.frame: Optional[Dict[str, Any]] = None
        self.sent_t: Optional[float] = None
        self.failed = False

    def reset(self) -> None:
        self.__init__()

    def stale(self, origin: np.ndarray, rel: np.ndarray) -> bool:
        if self.frame is None or self.origin is None or self.center is None:
            return True
        if float(np.abs(origin - self.origin).max()) > 1e-4:
            return True
        return float(np.abs(rel[:2] - self.center).max()) > RECENTER_M

    def cut(self, source: GroundSource, origin: np.ndarray, rel: np.ndarray,
            t: float) -> Optional[Dict[str, Any]]:
        """A new frame when this stream needs one and the map can give it, else None."""
        if not source.ready:
            return None
        if source.map is None:
            if self.failed:
                return None
            self.failed = True
            return {"kind": "ground", "ok": False, "t": round(float(t), 4),
                    "why": source.why or "unavailable"}
        if not self.stale(origin, rel):
            return None
        self.origin = np.array(origin, dtype=np.float64)
        self.center = np.array(rel[:2], dtype=np.float64)
        self.frame = ground_frame(source.map, origin, rel, t)
        return self.frame
