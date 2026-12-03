"""Native ellipsoids on Newton: Newton's USD import cannot build one, so the run adds them to the model builder.

A static ellipsoid joins the global world (-1) at MODEL_INIT; an ellipsoid part of a free entity joins each
cloned world through Isaac Lab's per-world builder hook, attached to that world's entity body. After the
model is finalized every injected shape is read back and must be an ELLIPSOID with the authored semi-axes
(scene_editor_design.md Part 8 §5; navigation_design.md §5.1 S3). Mass and inertia stay the entity's own
MassAPI: the shapes carry no density.
"""
from __future__ import annotations

import copy


def _shape_cfg(builder, like: int | None, row: dict):
    """A shape config copied from `like` (an existing collider: its group, margin, gap) or the builder default."""
    cfg = copy.copy(builder.default_shape_cfg)
    if like is not None:
        for name, array in (("collision_group", "shape_collision_group"), ("margin", "shape_margin"),
                            ("gap", "shape_gap"), ("ke", "shape_material_ke"), ("kd", "shape_material_kd"),
                            ("kf", "shape_material_kf"), ("ka", "shape_material_ka")):
            source = getattr(builder, array, None)
            if source is not None and hasattr(cfg, name):
                setattr(cfg, name, source[like])
    cfg.density = 0.0
    cfg.mu = float(row["mu"])
    cfg.restitution = float(row["restitution"])
    if row.get("mu_torsional") is not None and hasattr(cfg, "mu_torsional"):
        cfg.mu_torsional = float(row["mu_torsional"])
    if row.get("mu_rolling") is not None and hasattr(cfg, "mu_rolling"):
        cfg.mu_rolling = float(row["mu_rolling"])
    return cfg


def _add(builder, body: int, like: int | None, row: dict) -> int:
    import warp as wp
    xform = wp.transform(wp.vec3(*row["p"]), wp.quat(*row["q"]))  # warp quaternions are (x, y, z, w)
    a, b, c = row["radii"]
    return builder.add_shape_ellipsoid(body, xform=xform, a=float(a), b=float(b), c=float(c),
                                       cfg=_shape_cfg(builder, like, row), label="unitport_ellipsoid/" + row["id"])


def _static_collider(builder) -> int | None:
    for i in range(len(builder.shape_body)):
        if builder.shape_body[i] == -1 and builder.shape_world[i] == -1:
            return i
    return None


class Injection:
    def __init__(self, rows):
        self.static = [r for r in rows if r["entity"] is None]
        self.per_world = [r for r in rows if r["entity"] is not None]
        self.indices: list[tuple[int, tuple[float, float, float]]] = []
        self._handle = None
        self._hook = None

    def model_init(self, _payload=None):
        from isaaclab.sim import SimulationContext
        from isaaclab_newton.physics import NewtonBuilderCfg
        sim = SimulationContext.instance()
        builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
        if builder.current_world != -1:
            raise RuntimeError("Scene ellipsoids: the model builder is still inside a world at MODEL_INIT")
        like = _static_collider(builder)
        for row in self.static:
            self.indices.append((_add(builder, -1, like, row), tuple(row["radii"])))

    def world_hook(self, builder, world, _position, _quaternion):
        for row in self.per_world:
            suffix = "/" + row["entity"]
            bodies = [i for i in range(len(builder.body_label))
                      if builder.body_world[i] == world and str(builder.body_label[i]).endswith(suffix)]
            if len(bodies) != 1:
                raise RuntimeError(f"Scene ellipsoid {row['id']!r}: world {world} has {len(bodies)} bodies named "
                                   f"{row['entity']!r}, expected exactly one")
            body = bodies[0]
            like = next((i for i in range(len(builder.shape_body)) if builder.shape_body[i] == body), None)
            self.indices.append((_add(builder, body, like, row), tuple(row["radii"])))

    def remove(self):
        from isaaclab_newton.physics import NewtonManager
        if self._hook is not None and self._hook in NewtonManager._per_world_builder_hooks:
            NewtonManager._per_world_builder_hooks.remove(self._hook)
        self._hook = None
        if self._handle is not None:
            NewtonManager.deregister_callback(self._handle)
            self._handle = None

    def verify(self, num_envs: int):
        """Read the finalized model back: every injected shape is an ELLIPSOID with its authored semi-axes."""
        import newton
        from isaaclab_newton.physics import NewtonManager
        expected = len(self.static) + len(self.per_world) * int(num_envs)
        if len(self.indices) != expected:
            raise RuntimeError(f"Scene ellipsoids: {len(self.indices)} injected, {expected} expected "
                               f"({len(self.static)} static + {len(self.per_world)} x {num_envs} envs)")
        model = NewtonManager.get_model()
        kinds = model.shape_type.numpy()
        scale = model.shape_scale.numpy()
        for index, radii in self.indices:
            if int(kinds[index]) != int(newton.GeoType.ELLIPSOID):
                raise RuntimeError(f"Scene ellipsoid at shape {index} became {newton.GeoType(int(kinds[index])).name}")
            if max(abs(float(scale[index][k]) - radii[k]) for k in range(3)) > 1e-6 * max(1.0, max(radii)):
                raise RuntimeError(f"Scene ellipsoid at shape {index} has semi-axes {list(scale[index])}, authored {radii}")
        print("[UnitPort][SCENE] %d native ellipsoid shape(s) injected and read back (%d static, %d per env)"
              % (len(self.indices), len(self.static), len(self.per_world)), flush=True)


def install(rows) -> Injection:
    """Register the MODEL_INIT callback and the per-world hook before the env builds its scene."""
    from isaaclab.physics import PhysicsEvent
    from isaaclab_newton.physics import NewtonManager
    injection = Injection(rows)
    if injection.static:
        injection._handle = NewtonManager.register_callback(injection.model_init, PhysicsEvent.MODEL_INIT,
                                                            name="unitport_scene_ellipsoids", wrap_weak_ref=False)
    if injection.per_world:
        injection._hook = injection.world_hook
        NewtonManager._per_world_builder_hooks.append(injection._hook)
    return injection
