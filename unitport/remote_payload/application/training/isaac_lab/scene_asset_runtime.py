"""Stage a compiled scene from TrainingSpec and place every env in it; never interpret source geometry.

One global static scene collides with every env, free entities are cloned per env, and each env's
origin is drawn from the scene's spawn table (navigation_design.md §5.1 P0-D1, user ruling D10).
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path, PurePosixPath

#: Equals app.compile.scene_training.TRAINING_SCENE_SCHEMA (test_scene_training.py compares them).
TRAINING_SCENE_SCHEMA = "unitport.training_scene/v2"
ENGINES = ("newton", "physx")


def materialize_scene(config_file: str, scene_id: str, expected_digest: str, engine: str) -> dict:
    """Write the verified artifact under the run and return what the env cfg needs for ``engine``."""
    if engine not in ENGINES:
        raise ValueError(f"Unknown physics engine {engine!r} for a training scene")
    root = Path(config_file).resolve().parent
    spec = json.loads((root / "training_spec.json").read_text(encoding="utf-8"))
    artifact = spec["scene"]["asset"]
    encoded = json.dumps(artifact, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    if hashlib.sha256(encoded).hexdigest() != expected_digest:
        raise ValueError("Training scene artifact does not match the compiled environment")
    manifest = artifact["manifest"]
    if manifest.get("schema") != TRAINING_SCENE_SCHEMA or manifest.get("scene_id") != scene_id:
        raise ValueError("Training scene manifest identity mismatch: the compile service and this "
                         "training payload disagree about the scene artifact; update the training target")
    spawn = artifact["spawn"]
    rows, weights = spawn["rows"], spawn["weights"]
    if not rows or len(rows) != len(weights) or any(len(r) != 6 for r in rows):
        raise ValueError("Training scene spawn table is malformed")
    entries, files = manifest["files"], artifact["files"]
    chosen = manifest["engines"][engine]
    needed = [chosen["world"], *chosen["entities"].values()]
    if not entries or set(entries) != set(files) or any(name not in entries for name in needed):
        raise ValueError("Training scene dependency manifest is incomplete")
    destination = root / "scene" / expected_digest
    decoded = {}
    for name, entry in entries.items():
        path = PurePosixPath(name)
        if (not name or path.is_absolute() or "\\" in name or ":" in name
                or any(part in ("", ".", "..") for part in name.split("/"))):
            raise ValueError(f"Unsafe training scene path: {name!r}")
        target = destination.joinpath(*path.parts)
        if root not in target.resolve().parents:
            raise ValueError(f"Training scene path escapes the run: {name!r}")
        data = base64.b64decode(files[name], validate=True)
        if len(data) != entry["size"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Training scene dependency checksum mismatch: {name}")
        decoded[target] = data
    for target, data in decoded.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return {
        "engine": engine,
        "world": str(destination / chosen["world"]),
        "entities": {prim: str(destination / rel) for prim, rel in chosen["entities"].items()},
        "entity_poses": {e["prim"]: (list(e["pose"]["p"]), list(e["pose"]["q"])) for e in manifest["entities"]},
        "ellipsoids": list(manifest["ellipsoids"]) if engine == "newton" else [],
        "rows": [list(map(float, r)) for r in rows],
        "weights": [float(w) for w in weights],
        "reach": _verified_reach(artifact.get("reach")),
        "viz": _viz_entities(artifact),
    }


def entity_key(prim: str) -> str:
    """The scene-entity name a free entity's RigidObject is registered under (the compiler emits this name)."""
    return prim.lower()


def _viz_entities(artifact: dict) -> dict:
    """What the live view needs to draw the free entities (training_stream_design.md TS-D22): each entity's scene
    key, and its body in the artifact's MuJoCo projection (None for one MuJoCo holds), plus that projection's
    digest, which the viewer matches before it draws any."""
    world = artifact.get("mjcf") or {}
    bodies = {e["name"]: e["body"] for e in world.get("entities") or []}
    return {"world_digest": world.get("digest"),
            "entities": [{"key": entity_key(e["prim"]), "name": e["name"], "body": bodies.get(e["name"])}
                         for e in artifact["manifest"]["entities"]]}


def _verified_reach(reach):
    """The artifact's reach grid (scene_editor_design.md Part 12.4), its digest checked by reach_region.unpack."""
    if reach is None:
        return None
    from application.training.isaac_lab import reach_region
    region = reach_region.unpack(reach["grid"])
    if reach["spawn"] and not region.plane("spawn").any():
        raise ValueError("Training scene reach grid has no reachable cell")
    return {"region": region, "spawn": bool(reach["spawn"]), "slot_radii": [float(r) for r in reach["slot_radii"]],
            "obstacle_prims": list(reach["obstacle_prims"])}


# -- env origins -----------------------------------------------------------------------------------

def _row_sampler(scene: dict, device, grid=None):
    """Draw (origin xyz, yaw, clearance) per env from the spawn table. With a reach grid in spawn mode ``reach``
    the origin is a cell of the reach plane instead; yaw and clearance still come from a weighted source row."""
    import torch
    rows = torch.tensor(scene["rows"], dtype=torch.float32, device=device)
    cum = torch.cumsum(torch.tensor(scene["weights"], dtype=torch.float64, device=device), 0)
    cum = (cum / cum[-1]).to(torch.float32)

    def draw(count: int):
        pick = torch.searchsorted(cum, torch.rand(count, device=device), right=True).clamp(max=rows.shape[0] - 1)
        chosen = rows[pick]
        yaw = chosen[:, 3] + (torch.rand(count, device=device) * 2.0 - 1.0) * chosen[:, 4]
        origin = chosen[:, 0:3]
        if grid is not None:
            origin, ok, _ = grid.sample(count)
            if not bool(ok.all()):
                raise RuntimeError("The scene's reach plane has no cell to spawn on")
        return origin, yaw, chosen[:, 5]
    return draw


def scene_terrain_importer(scene: dict):
    """A TerrainImporter whose env origins are drawn from the spawn table, not laid on a grid.

    ``up_resample(env_ids)`` redraws those envs; the reset event calls it, so a new episode can start at
    another sample. Envs share origins freely: envs never collide (D10)."""
    from isaaclab.terrains import TerrainImporter

    class UnitPortSceneImporter(TerrainImporter):
        unitport_scene = scene

        def configure_env_origins(self, origins=None):
            import torch
            device = getattr(self, "device", None) or "cpu"
            self.terrain_origins = None
            reach = self.unitport_scene.get("reach")
            self.unitport_reach = None
            if reach is not None:
                from application.training.isaac_lab.reach_runtime import ReachGrid
                self.unitport_reach = ReachGrid(reach["region"], device, slot_radii=reach["slot_radii"], walls=True)
            spawn_grid = self.unitport_reach if reach is not None and reach["spawn"] else None
            self._up_draw = _row_sampler(self.unitport_scene, device, spawn_grid)
            n = int(self.cfg.num_envs)
            self.env_origins = torch.zeros((n, 3), device=device)
            self.up_yaw = torch.zeros(n, device=device)
            self.up_clearance = torch.zeros(n, device=device)
            self.up_resample(torch.arange(n, device=device))

        def update_env_origins(self, env_ids, move_up, move_down):
            raise RuntimeError("A scene asset has no terrain levels: its env origins come from its spawn table")

        def up_resample(self, env_ids):
            origin, yaw, clearance = self._up_draw(len(env_ids))
            self.env_origins[env_ids] = origin
            self.up_yaw[env_ids] = yaw
            self.up_clearance[env_ids] = clearance

    return UnitPortSceneImporter


def _quat_mul(a, b):
    """Hamilton product of canonical (x, y, z, w) quaternions."""
    import torch
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz), dim=-1)


def scene_spawn_reset(env, env_ids, lift=(0.0, 0.0), asset_cfg=None):
    """Reset event that replaces ``reset_base`` on a scene asset: redraw each env's origin, then stand the
    robot there at the drawn yaw, the source's clearance above the surface plus the start lift."""
    import torch
    from application.training.isaac_lab import il_compat as ilc
    terrain = env.scene.terrain
    if not hasattr(terrain, "up_resample"):
        raise RuntimeError("Scene Asset terrain was replaced after compilation")
    asset = env.scene[asset_cfg.name if asset_cfg is not None else "robot"]
    ids = ilc.env_ids_tensor(env_ids, env.num_envs, terrain.env_origins.device)
    terrain.up_resample(ids)
    state = ilc.default_root_state(asset)[ids].clone()
    pos = state[:, :3] + terrain.env_origins[ids]
    lo, hi = float(lift[0]), float(lift[1])
    pos[:, 2] += terrain.up_clearance[ids] + (lo + (hi - lo) * torch.rand(len(ids), device=pos.device))
    half = terrain.up_yaw[ids] * 0.5
    zero = torch.zeros_like(half)
    turn = torch.stack((zero, zero, torch.sin(half), torch.cos(half)), dim=-1)
    quat = _quat_mul(turn, state[:, 3:7])
    ilc.write_root_pose(asset, torch.cat((pos, quat), dim=-1), env_ids=ids)
    ilc.write_root_velocity(asset, torch.zeros((len(ids), 6), device=pos.device), env_ids=ids)


def scene_entities_reset(env, env_ids, poses):
    """Reset event: every free entity back to its authored WORLD pose, at rest. The world is shared (D10), so
    the pose is not offset by the env origin."""
    import torch
    from application.training.isaac_lab import il_compat as ilc
    for name, (p, q) in poses.items():
        asset = env.scene[name]
        ids = ilc.env_ids_tensor(env_ids, env.num_envs, asset.device)
        pose = torch.tensor([*p, *q], dtype=torch.float32, device=asset.device).repeat(len(ids), 1)
        ilc.write_root_pose(asset, pose, env_ids=ids)
        ilc.write_root_velocity(asset, torch.zeros((len(ids), 6), device=asset.device), env_ids=ids)


# -- env class -------------------------------------------------------------------------------------

def _engine_of(cfg) -> str:
    physics = getattr(cfg.sim, "physics", None)
    if physics is None:  # Isaac Lab 2.3 names it `physx` and has PhysX alone
        return "physx"
    return "newton" if any("Newton" in c.__name__ for c in type(physics).__mro__) else "physx"


def scene_environment(base_class, scene: dict):
    """Check runtime overrides before Isaac Lab allocates a scene or GPU state; add native ellipsoids on Newton."""
    usd_path = scene["world"]

    class UnitPortSceneEnv(base_class):
        def __init__(self, cfg, *args, **kwargs):
            terrain = cfg.scene.terrain
            if (terrain.terrain_type != "usd" or terrain.usd_path != usd_path
                    or getattr(terrain.class_type, "unitport_scene", None) is not scene):
                raise ValueError("Scene Asset terrain cannot be replaced after compilation")
            if _engine_of(cfg) != scene["engine"]:
                raise ValueError(f"This scene was compiled for {scene['engine']}; the run is configured for "
                                 f"{_engine_of(cfg)}. Recompile for the engine you run on.")
            injection = None
            if scene["ellipsoids"]:
                from application.training.isaac_lab.scene_shape_injection import install
                injection = install(scene["ellipsoids"])
            try:
                super().__init__(cfg, *args, **kwargs)
            finally:
                if injection is not None:
                    injection.remove()
            if injection is not None:
                injection.verify(self.num_envs)

    return UnitPortSceneEnv
