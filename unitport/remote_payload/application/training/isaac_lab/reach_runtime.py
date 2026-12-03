"""reach_runtime -- the reach grid on the training device, and the samplers every consumer calls.

Contract: knowledges/scene_editor_design.md Part 12.4 (stream R step R2, rulings P0-D3 / P0-D7).

reach_region.py computes the grid (numpy, the one producer); this module only moves it onto the
training device and reads it. Nothing here decides what is standable. Consumers:

  * spawn      -- a scene asset draws each env's origin from the ``spawn`` plane (spawn mode
                  ``reach``; the circumscribed footprint clear of walls and free entities); a built-in
                  terrain draws it from the spawn cells of the env's own tile (``reach_reset_root``). Both write the drawn spot into ``env_origins``, so every
                  term that measures from the origin measures from where the episode started.
  * goals      -- ``reach_sample(plane="goal")`` / ``reach_spawn_goal``: a reachable goal (the
                  ``goal`` plane: the passage half-width clear) tied to the episode's spawn (same
                  connected component of the reach plane, inside a distance band). Navigation R3 and
                  Reaction call these; the order is goal first, then the spawn conditioned on it.
  * obstacles  -- ``placement_ok`` / ``placement_z``: the obstacle pool rests only on standable
                  ground clear of walls and drops by its own footprint radius, at the real surface.
  * walls      -- ``wall_clearance``: on a scene asset, metres to the nearest obstacle cell, read by
                  Reaction's clearance term.

The grid lives on the terrain importer as ``unitport_reach``; ``grid_of(env)`` finds it.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch

from application.training.isaac_lab import reach_region as _rr

#: The wall-distance field stops counting here (metres); a farther wall reads as this.
WALL_CAP_M = 2.0
#: The planes a grid samples from (reach_region step 5).
PLANES = ("spawn", "goal")
#: Candidate draws per env before a conditioned sample counts as not found.
TRIES = 32


class ReachGrid:
    """One reach grid on a device. ``zones`` (optional, per cell, -1 = none) splits the reach plane
    into the tiles of a built-in terrain; ``mirror`` maps a mirrored periodic world back onto the
    source rectangle the grid covers."""

    def __init__(self, region, device, *, zones: Optional[np.ndarray] = None, n_zones: int = 0,
                 slot_radii: Sequence[float] = (), walls: bool = False, mirror=None):
        self.region = region
        self.device = device
        self.origin = (float(region.origin[0]), float(region.origin[1]))
        self.cell = float(region.cell_m)
        self.ny, self.nx = (int(v) for v in region.shape)
        self.periodic = bool(region.periodic)
        self.mirror = tuple(float(v) for v in mirror) if mirror is not None else None
        self.digest = region.digest
        flat = lambda a, dtype: torch.as_tensor(np.ascontiguousarray(a).reshape(-1), dtype=dtype, device=device)
        self.heights = flat(region.heights.astype(np.float32), torch.float32)
        self.walk = flat(region.walk, torch.bool)
        self.reach = flat(region.reach, torch.bool)
        # spawn and goal sample their own planes (reach_region step 5); connectivity stays the reach plane's
        self.spawn = flat(region.plane("spawn"), torch.bool)
        self.goal = flat(region.plane("goal"), torch.bool)
        labels = _rr.components(region.reach, region.periodic)
        self.labels = flat(labels.astype(np.int64), torch.int64)
        self.n_zones = int(n_zones)
        self.zone_of = None
        zone_of = None
        if zones is not None:
            zone_of = np.asarray(zones, dtype=np.int64).reshape(-1)
            self.zone_of = torch.as_tensor(zone_of, dtype=torch.int64, device=device)
        self._cells, self._zone_start = {}, {}
        for name in PLANES:
            cells = np.flatnonzero(region.plane(name).reshape(-1))
            if zone_of is not None:
                cells = cells[zone_of[cells] >= 0]
                cells = cells[np.argsort(zone_of[cells], kind="stable")]
                start = np.searchsorted(zone_of[cells], np.arange(self.n_zones + 1), side="left")
            else:
                start = np.array([0, len(cells)])
            self._cells[name] = torch.as_tensor(cells, dtype=torch.int64, device=device)
            self._zone_start[name] = torch.as_tensor(start, dtype=torch.int64, device=device)
        self.reach_cells = self._cells["spawn"]
        self.zone_start = self._zone_start["spawn"]
        self.slot_radii = [float(r) for r in slot_radii]
        self.place = [flat(_rr.placement_plane(region, r), torch.bool) for r in self.slot_radii]
        self.place_z = [flat(_rr.top_within(region, r).astype(np.float32), torch.float32) for r in self.slot_radii]
        self.wall_m = flat(_rr.wall_distance(region, WALL_CAP_M).astype(np.float32), torch.float32) if walls else None
        # per reach cell, its component's span (reach_region.component_spans); zoned grids keep goals in their tile
        self.cell_span = None
        if zones is None:
            span_labels, spans = _rr.component_spans(region)
            table = np.zeros(region.reach.size)
            for label, span in spans.items():
                table[span_labels.reshape(-1) == label] = span
            self.cell_span = flat(table.astype(np.float32), torch.float32)

    # -- lookups --------------------------------------------------------------------------------------

    def zone_size(self, zone: int, plane: str = "spawn") -> int:
        start = self._zone_start[plane]
        return int(start[zone + 1] - start[zone])

    def index(self, xy: torch.Tensor) -> torch.Tensor:
        """Flat cell index of world points (n, 2); -1 outside a finite grid."""
        x, y = xy[..., 0].to(torch.float64), xy[..., 1].to(torch.float64)
        if self.mirror is not None:
            x0, y0, w, h = self.mirror
            u, v = torch.remainder(x - x0, 2 * w), torch.remainder(y - y0, 2 * h)
            x = x0 + torch.where(u > w, 2 * w - u, u)
            y = y0 + torch.where(v > h, 2 * h - v, v)
        ix = torch.floor((x - self.origin[0]) / self.cell).to(torch.int64)
        iy = torch.floor((y - self.origin[1]) / self.cell).to(torch.int64)
        if self.periodic:
            return torch.remainder(iy, self.ny) * self.nx + torch.remainder(ix, self.nx)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return torch.where(inside, iy * self.nx + ix, torch.full_like(ix, -1))

    def _read(self, field: torch.Tensor, xy: torch.Tensor, outside):
        idx = self.index(xy)
        safe = idx.clamp(min=0)
        val = field[safe]
        return torch.where(idx >= 0, val, torch.full_like(val, outside)), idx

    def surface_z(self, xy: torch.Tensor) -> torch.Tensor:
        """Top-surface height (NaN outside or over a void)."""
        return self._read(self.heights, xy, float("nan"))[0]

    def centre(self, idx: torch.Tensor) -> torch.Tensor:
        """World xyz of cell centres (z = the surface there)."""
        iy, ix = idx // self.nx, idx % self.nx
        x = self.origin[0] + (ix.to(torch.float32) + 0.5) * self.cell
        y = self.origin[1] + (iy.to(torch.float32) + 0.5) * self.cell
        return torch.stack([x, y, self.heights[idx]], dim=-1)

    def placement_ok(self, xy: torch.Tensor, slot: int) -> torch.Tensor:
        return self._read(self.place[slot], xy, False)[0]

    def placement_z(self, xy: torch.Tensor, slot: int) -> torch.Tensor:
        return self._read(self.place_z[slot], xy, float("nan"))[0]

    def wall_clearance(self, xy: torch.Tensor) -> torch.Tensor:
        if self.wall_m is None:
            return torch.full(xy.shape[:-1], WALL_CAP_M, device=xy.device)
        return self._read(self.wall_m, xy, 0.0)[0]

    # -- sampling -------------------------------------------------------------------------------------

    def draw(self, zone: Optional[torch.Tensor], n: int, generator=None, min_span: Optional[float] = None,
             plane: str = "spawn"):
        """(cell index (n,), ok (n,)): one cell of ``plane`` (spawn | goal) per row, uniform within the row's zone.
        ``min_span`` (a grid without zones): only cells whose reach component spans at least that many metres; none
        such -> ok False."""
        plane_cells, zone_start = self._cells[plane], self._zone_start[plane]
        if min_span is not None and self.cell_span is not None:
            cells = plane_cells[self.cell_span[plane_cells] >= float(min_span) - 1e-6]
            if not len(cells):
                return torch.zeros(n, dtype=torch.int64, device=self.device), torch.zeros(n, dtype=torch.bool,
                                                                                            device=self.device)
            u = torch.rand(n, generator=generator, device=self.device)
            pick = torch.minimum((u * len(cells)).to(torch.int64), torch.tensor(len(cells) - 1, device=self.device))
            return cells[pick], torch.ones(n, dtype=torch.bool, device=self.device)
        if zone is None:
            zone = torch.zeros(n, dtype=torch.int64, device=self.device)
        zone = zone.to(torch.int64)
        start = zone_start[zone]
        count = zone_start[zone + 1] - start
        u = torch.rand(n, generator=generator, device=self.device)
        pick = start + torch.minimum((u * count.to(torch.float32)).to(torch.int64), (count - 1).clamp(min=0))
        ok = count > 0
        if not len(plane_cells):
            return torch.zeros(n, dtype=torch.int64, device=self.device), ok
        cells = plane_cells[pick.clamp(max=len(plane_cells) - 1)]
        return cells, ok

    def sample(self, n: int, *, zone=None, near_xy=None, dist_range=None, component=None,
               tries: int = TRIES, generator=None, min_span: Optional[float] = None, plane: str = "spawn"):
        """(xyz (n, 3), ok (n,), label (n,)) drawn from ``plane``: ``spawn`` (where a robot is put) or ``goal``.

        near_xy + dist_range: keep a draw only when its distance from near_xy is inside the band (drawn
        on the annulus around near_xy, area-uniform, then kept only on a reach cell of the row's zone);
        component: keep it only in that connected component (the goal's, so it is reachable).
        A row that finds nothing in ``tries`` draws is returned with ok False -- never a fallback."""
        best = torch.zeros(n, dtype=torch.int64, device=self.device)
        found = torch.zeros(n, dtype=torch.bool, device=self.device)
        conditioned = near_xy is not None or component is not None
        annulus = near_xy is not None and dist_range is not None
        if zone is not None:
            zone = zone.to(torch.int64)
        for _ in range(max(1, int(tries)) if conditioned else 1):
            if annulus:
                lo, hi = float(dist_range[0]), float(dist_range[1])
                rad = torch.sqrt(lo * lo + (hi * hi - lo * lo) * torch.rand(n, generator=generator, device=self.device))
                ang = 2 * math.pi * torch.rand(n, generator=generator, device=self.device)
                xy = near_xy[:, :2].to(torch.float32) + torch.stack((rad * torch.cos(ang), rad * torch.sin(ang)), -1)
                idx = self.index(xy)
                ok = idx >= 0
                cells = idx.clamp(min=0)
                ok &= getattr(self, plane)[cells]
                if zone is not None and self.zone_of is not None:
                    ok &= self.zone_of[cells] == zone
            else:
                cells, ok = self.draw(zone, n, generator, min_span=min_span, plane=plane)
            good = ok.clone()
            if near_xy is not None and dist_range is not None:
                d = torch.linalg.norm(self.centre(cells)[:, :2] - near_xy[:, :2], dim=-1)
                good &= (d >= float(dist_range[0])) & (d <= float(dist_range[1]))
            if component is not None:
                good &= self.labels[cells] == component
            take = good & ~found
            best = torch.where(take, cells, best)
            found |= take
            if bool(found.all()):
                break
        return self.centre(best), found, self.labels[best]


# -- the grid on an env -------------------------------------------------------------------------------

def grid_of(env) -> ReachGrid:
    grid = getattr(env.scene.terrain, "unitport_reach", None)
    if grid is None:
        raise RuntimeError("This run has no reach grid: the compiler emits one wherever spawn, goals or the "
                           "obstacle pool read it; recompile with the current compile service")
    return grid


def env_zone(env, env_ids: torch.Tensor):
    """Each env's tile on a built-in terrain (difficulty row x columns + column); None on a scene."""
    grid = grid_of(env)
    if grid.n_zones == 0:
        return None
    terrain = env.scene.terrain
    cols = int(terrain.terrain_origins.shape[1])
    return terrain.terrain_levels[env_ids].to(torch.int64) * cols + terrain.terrain_types[env_ids].to(torch.int64)


def reach_sample(env, env_ids, *, near_xy=None, dist_range=None, component=None, tries: int = TRIES,
                 min_span: Optional[float] = None, plane: str = "spawn"):
    """World xyz on ``plane`` (spawn | goal) for these envs (each inside its own tile on a built-in terrain)."""
    grid = grid_of(env)
    ids = torch.as_tensor(env_ids, device=grid.device).to(torch.int64).reshape(-1)
    return grid.sample(len(ids), zone=env_zone(env, ids), near_xy=near_xy, dist_range=dist_range,
                       component=component, tries=tries, min_span=min_span, plane=plane)


def reach_spawn_goal(env, env_ids, dist_range):
    """Spawn first (a spawn cell on a component whose span reaches dist_range's low end), then the goal conditioned on
    it: same reach component, distance inside dist_range. The spawn plane is the sparse one (it keeps the
    circumscribed radius, the goal plane only the passage half-width), so it is drawn unconditioned; either order
    puts both on one component, so the goal is always reachable from the spawn.

    Writes ``env._up_reach_goal`` / ``_up_reach_spawn`` (world xyz) and ``_up_reach_ok`` for rewards
    and the evaluator; returns the ok mask. An env whose band finds no spawn keeps ok False."""
    grid = grid_of(env)
    ids = torch.as_tensor(env_ids, device=grid.device).to(torch.int64).reshape(-1)
    if getattr(env, "_up_reach_goal", None) is None:
        env._up_reach_goal = torch.zeros(env.num_envs, 3, device=grid.device)
        env._up_reach_spawn = torch.zeros(env.num_envs, 3, device=grid.device)
        env._up_reach_ok = torch.zeros(env.num_envs, dtype=torch.bool, device=grid.device)
    # the spawn only on a component whose span holds the band's low end: elsewhere no goal can ever be found
    spawn, ok_spawn, label = reach_sample(env, ids, min_span=float(dist_range[0]), plane="spawn")
    goal, ok_goal, _ = reach_sample(env, ids, near_xy=spawn, dist_range=dist_range, component=label, plane="goal")
    env._up_reach_goal[ids] = goal
    env._up_reach_spawn[ids] = spawn
    env._up_reach_ok[ids] = ok_goal & ok_spawn
    return ok_goal & ok_spawn


def surface_z(env, xy: torch.Tensor) -> torch.Tensor:
    """The real surface height under world points (for terms that today measure from env_origins z)."""
    return grid_of(env).surface_z(xy)


def reach_reset_root(env, env_ids, yaw_range=(0.0, 0.0), lift=(0.0, 0.0), asset_cfg=None):
    """Reset event replacing ``reset_base`` on a built-in terrain in spawn mode ``reach``.

    Draws a reach cell inside each env's tile, moves the env origin there (on the surface), and stands
    the robot at its default pose above it, at a yaw drawn from yaw_range plus the start lift."""
    from application.training.isaac_lab import il_compat as ilc
    terrain = env.scene.terrain
    grid = grid_of(env)
    asset = env.scene[asset_cfg.name if asset_cfg is not None else "robot"]
    ids = ilc.env_ids_tensor(env_ids, env.num_envs, terrain.env_origins.device)
    spot, ok, _ = reach_sample(env, ids)
    if not bool(ok.all()):
        bad = ids[~ok][:8].tolist()
        raise RuntimeError(f"No reachable spawn cell in the tile of env(s) {bad}; the grid was checked at start")
    terrain.env_origins[ids] = spot.to(terrain.env_origins.dtype)
    state = ilc.default_root_state(asset)[ids].clone()
    pos = state[:, :3] + spot.to(state.dtype)
    lo, hi = float(lift[0]), float(lift[1])
    pos[:, 2] += lo + (hi - lo) * torch.rand(len(ids), device=pos.device)
    ylo, yhi = float(yaw_range[0]), float(yaw_range[1])
    half = (ylo + (yhi - ylo) * torch.rand(len(ids), device=pos.device)) * 0.5
    zero = torch.zeros_like(half)
    turn = torch.stack((zero, zero, torch.sin(half), torch.cos(half)), dim=-1)
    quat = _quat_mul(turn, state[:, 3:7])
    ilc.write_root_pose(asset, torch.cat((pos, quat), dim=-1), env_ids=ids)
    ilc.write_root_velocity(asset, torch.zeros((len(ids), 6), device=pos.device), env_ids=ids)


def _quat_mul(a, b):
    """Hamilton product of canonical (x, y, z, w) quaternions."""
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz), dim=-1)


# -- building the grid of a built-in terrain at env init ---------------------------------------------

def reach_terrain_importer(base, cfg: dict, period=None):
    """A subclass of the run's terrain importer that computes the reach grid on the mesh the generator
    actually built (SCN-017), once the tile origins exist, and keeps it as ``unitport_reach``.

    cfg: the compiler's reach settings. period: the periodic boundary's period function
    (terrain_boundary_runtime ``_unitport_period``) when the terrain is periodic, else None."""

    class UnitPortReachImporter(base):
        unitport_reach_cfg = dict(cfg)

        def import_mesh(self, name, mesh):
            self._unitport_reach_mesh = mesh
            super().import_mesh(name, mesh)

        def configure_env_origins(self, origins=None):
            super().configure_env_origins(origins)
            mesh = getattr(self, "_unitport_reach_mesh", None)
            if mesh is None or getattr(self, "terrain_origins", None) is None:
                raise RuntimeError("The reach grid needs the generated terrain mesh and its tile origins")
            gen = self.cfg.terrain_generator
            source = None
            if period is not None:
                x0, y0, x1, y1 = period(gen)
                source = (x0, y0, (x1 - x0) / 2, (y1 - y0) / 2)
            origins_np = self.terrain_origins
            origins_np = origins_np.detach().cpu().numpy() if hasattr(origins_np, "detach") else np.asarray(origins_np)
            self.unitport_reach = terrain_grid(np.asarray(mesh.vertices), np.asarray(mesh.faces), origins_np,
                                               gen.size, self.unitport_reach_cfg, self.env_origins.device,
                                               periodic_source=source)
            g = self.unitport_reach
            print("[UnitPort][REACH] generated terrain grid %dx%d cells of %.3f m, digest %s"
                  % (g.nx, g.ny, g.cell, g.digest[:12]), flush=True)

    return UnitPortReachImporter


def tile_zones(region, num_rows: int, num_cols: int, size: Sequence[float]) -> np.ndarray:
    """Per cell, the generator tile (row x num_cols + col) its centre falls in; -1 off the tiles.

    The generator centres the whole terrain on the world origin: tile (row, col) covers
    x in [-rows*sx/2 + row*sx, +sx), y in [-cols*sy/2 + col*sy, +sy)."""
    ny, nx = region.shape
    sx, sy = float(size[0]), float(size[1])
    cx = region.origin[0] + (np.arange(nx) + 0.5) * region.cell_m
    cy = region.origin[1] + (np.arange(ny) + 0.5) * region.cell_m
    i = np.floor((cx + num_rows * sx / 2) / sx).astype(np.int64)
    j = np.floor((cy + num_cols * sy / 2) / sy).astype(np.int64)
    I, J = np.meshgrid(i, j)
    ok = (I >= 0) & (I < num_rows) & (J >= 0) & (J < num_cols)
    return np.where(ok, I * num_cols + J, -1)


def terrain_grid(mesh_vertices, mesh_faces, origins, size, cfg: dict, device, *, periodic_source=None):
    """The reach grid of a generated terrain, on the device, with one zone per tile.

    origins: (rows, cols, 3) tile spawn origins (the seeds). cfg: the compiler's ``UNITPORT_REACH``
    ({robot_radius_m, max_step_m, max_slope_deg, spawn, slot_radii}). periodic_source: the source
    rectangle (x0, y0, w, h) of a mirrored periodic terrain, whose mesh carries the mirrored halo.
    Raises reach_region.ReachError(spawn_reach_empty) naming the tile when a spawn needs a tile with
    no reachable cell."""
    origins = np.asarray(origins, dtype=np.float64)
    rows, cols = int(origins.shape[0]), int(origins.shape[1])
    sx, sy = float(size[0]), float(size[1])
    spawn = bool(cfg.get("spawn"))
    radius = cfg.get("robot_radius_m")
    passage = cfg.get("passage_m")
    slots = [float(r) for r in cfg.get("slot_radii") or ()]
    v = np.asarray(mesh_vertices, dtype=np.float64)
    if periodic_source is not None:
        x0, y0, w, h = (float(t) for t in periodic_source)
        pad = max([radius or 0.0] + slots) + 4 * _rr.CELL_M
        rect = (x0 - pad, y0 - pad, x0 + w + pad, y0 + h + pad)
    else:
        rect = (float(v[:, 0].min()), float(v[:, 1].min()), float(v[:, 0].max()), float(v[:, 1].max()))
    for r in range(rows):
        for c in range(cols):
            ox, oy = origins[r, c, 0], origins[r, c, 1]
            if not (-rows * sx / 2 + r * sx <= ox < -rows * sx / 2 + (r + 1) * sx
                    and -cols * sy / 2 + c * sy <= oy < -cols * sy / 2 + (c + 1) * sy):
                raise _rr.ReachError(f"terrain tile ({r}, {c}) has its spawn origin ({ox:.2f}, {oy:.2f}) outside "
                                     f"the tile", code=_rr.CODE_INPUT_INVALID)
    seeds = [tuple(origins[r, c, :2]) for r in range(rows) for c in range(cols)] if spawn else None
    region = _rr.compute(v, mesh_faces, rect, robot_radius_m=radius, max_step_m=cfg["max_step_m"],
                         max_slope_deg=cfg["max_slope_deg"], seeds=seeds, allow_empty=True, reach=spawn,
                         passage_m=passage if spawn else None, where="the generated terrain")
    zones = tile_zones(region, rows, cols, (sx, sy))
    grid = ReachGrid(region, device, zones=zones, n_zones=rows * cols, slot_radii=slots,
                     mirror=periodic_source)
    if spawn:
        for z in range(rows * cols):
            if grid.zone_size(z) == 0:
                r, c = divmod(z, cols)
                raise _rr.ReachError(
                    f"No reachable area in terrain tile row {r} (difficulty), column {c}: no standable place keeps "
                    f"{radius:g} m (the robot's footprint radius) from every wall and drop within a "
                    f"{cfg['max_step_m']:g} m step and a {cfg['max_slope_deg']:g} deg slope. Lower the difficulty "
                    f"levels or raise the step budget.", code=_rr.CODE_REACH_EMPTY,
                    detail={"row": r, "col": c})
    return grid
