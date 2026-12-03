"""Corrections to the installed Newton that measurements in this repo found.

Each correction states what is wrong upstream, how it was measured, and why the
replacement is right whatever Newton version is installed. robot_readiness_design.md §11.
"""
from __future__ import annotations

try:  # the GA trainer image has Warp; anywhere else this module only names its corrections
    import warp as wp
except Exception:  # noqa: BLE001
    wp = None


def _connect_anchor_reference_pose() -> bool:
    """CONNECT anchors are computed at the model's authored pose, not at ``dof_ref``.

    ``SolverMuJoCo`` recomputes every CONNECT constraint's second anchor from body
    poses at a "reference" configuration built by ``_copy_dof_ref_to_qref``, which
    fills hinge/slide coordinates with ``dof_ref``. Newton's coordinates are
    already ``qpos - ref`` (its MuJoCo->Newton kernel subtracts it), so the
    authored pose -- the one MuJoCo computes ``anchor2`` at -- is ``joint_q = 0``
    and the reference is applied twice. Measured on Agility Cassie (newton 1.2.1):
    the achilles loops, which run through the knee (ref -45 deg) and the tarsus
    (ref 58 deg), started 0.33 m open and the leg folded; with the reference left
    at zero both loops stay within 3 mm and a zero-action drop ends at the pelvis
    height MuJoCo itself reaches (0.173 m vs 0.174 m). Loops that span no joint
    with a ref -- the plantar rods -- were right either way, and so is every model
    without CONNECT constraints, which this never reaches.
    """
    try:
        from newton._src.solvers.mujoco.solver_mujoco import SolverMuJoCo
    except Exception:  # noqa: BLE001 - no Newton, nothing to correct
        return False
    original = getattr(SolverMuJoCo, "_copy_dof_ref_to_qref", None)
    if original is None or getattr(original, "_unitport_fixed", False):
        return False

    def _copy_dof_ref_to_qref(model):
        attrs = getattr(model, "mujoco", None)
        saved = getattr(attrs, "dof_ref", None)
        if saved is None:
            return original(model)
        attrs.dof_ref = None
        try:
            return original(model)
        finally:
            attrs.dof_ref = saved

    _copy_dof_ref_to_qref._unitport_fixed = True
    SolverMuJoCo._copy_dof_ref_to_qref = staticmethod(_copy_dof_ref_to_qref)
    return True


#: Live collision pipelines. Each keeps a device counter: [dropped, first shape0, first shape1, non-finite,
#: off-shape, largest off-shape distance in mm].
_PIPELINES: list = []
#: Slack past a shape's own bounds (m), on top of the contact's depth along its normal; bounds carry margin and gap.
CONTACT_BOUNDS_TOL = 0.01


if wp is not None:

    @wp.func
    def _outside(p: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> float:
        """How far p lies outside the box [lo, hi] along its worst axis (0 inside)."""
        d = wp.max(wp.max(lo[0] - p[0], p[0] - hi[0]), 0.0)
        d = wp.max(d, wp.max(lo[1] - p[1], p[1] - hi[1]))
        return wp.max(d, wp.max(lo[2] - p[2], p[2] - hi[2]))

    @wp.func
    def _finite(v: wp.vec3) -> bool:
        return wp.isfinite(v[0]) and wp.isfinite(v[1]) and wp.isfinite(v[2])

    @wp.kernel(enable_backward=False)
    def _reject_kernel(
        count: wp.array(dtype=wp.int32),
        shape0: wp.array(dtype=wp.int32),
        shape1: wp.array(dtype=wp.int32),
        point0: wp.array(dtype=wp.vec3),
        point1: wp.array(dtype=wp.vec3),
        normal: wp.array(dtype=wp.vec3),
        shape_body: wp.array(dtype=wp.int32),
        body_q: wp.array(dtype=wp.transform),
        aabb_lo: wp.array(dtype=wp.vec3),
        aabb_hi: wp.array(dtype=wp.vec3),
        tol: float,
        rejected: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        if tid >= wp.min(count[0], shape0.shape[0]):
            return
        a = shape0[tid]
        b = shape1[tid]
        if a < 0 or b < 0:
            return
        pa = point0[tid]
        pb = point1[tid]
        if shape_body[a] >= 0:
            pa = wp.transform_point(body_q[shape_body[a]], pa)
        if shape_body[b] >= 0:
            pb = wp.transform_point(body_q[shape_body[b]], pb)
        reason = int(0)
        off = float(0.0)
        n = normal[tid]
        if not (_finite(pa) and _finite(pb) and _finite(n)):
            reason = 3
        else:
            # A deep contact puts each point up to its depth beyond the other shape's surface, so the depth is slack.
            off = wp.max(_outside(pa, aabb_lo[a], aabb_hi[a]), _outside(pb, aabb_lo[b], aabb_hi[b]))
            if off > tol + wp.abs(wp.dot(pb - pa, n)):
                reason = 4
        if reason != 0:
            shape0[tid] = -1
            shape1[tid] = -1
            wp.atomic_add(rejected, reason, 1)
            if reason == 4:
                wp.atomic_max(rejected, 5, int(wp.min(off * 1000.0, 2.0e9)))
            if wp.atomic_add(rejected, 0, 1) == 0:
                rejected[1] = a
                rejected[2] = b


def _reject_contacts_outside_their_shapes() -> bool:
    """Drop a rigid contact whose point lies farther outside its own shape than the contact is deep.

    Newton's convex manifold back-projects contact points onto face planes along the contact
    normal (``multicontact.ray_plane_intersection``) and only guards a denominator below 1e-12,
    so a normal nearly parallel to the face throws the point arbitrarily far. Measured on
    Newton 1.6.1 / MuJoCo-Warp 3.12 (Spark, scene ``p0V1``, 4096 envs): a 50 g box authored
    inside a static box was pressed through a 1 cm floor slab and one world received a
    floor-vs-box contact at x = -381 m with 0.28 m penetration; MuJoCo-Warp turned that lever
    arm into a non-finite step and the whole world went NaN (navigation_design.md §5.1.1 row
    a', scene_editor_design.md Part 8 P5). A point on a shape lies inside that shape's bounds,
    or at most the contact's depth beyond them (a deep contact sets each point one depth past
    the other surface; measured up to 0.13 m where a robot spawns inside furniture), so a point
    farther out than that, or a non-finite one, is impossible whatever the model and removing it
    changes no authored physics. The bounds are the pipeline's own world AABBs from the same
    collide call (margin and gap included). The conversion to MuJoCo-Warp skips shape index -1.
    """
    if wp is None:
        return False
    try:
        from newton._src.sim.collide import CollisionPipeline
    except Exception:  # noqa: BLE001 - no Newton, nothing to correct
        return False
    if getattr(CollisionPipeline.collide, "_unitport_fixed", False):
        return False
    kernel = _reject_kernel
    init, collide = CollisionPipeline.__init__, CollisionPipeline.collide

    def __init__(self, model, *args, **kwargs):
        init(self, model, *args, **kwargs)
        self._unitport_rejected = wp.zeros(6, dtype=wp.int32, device=self.device)
        _PIPELINES.append(self)

    def collide_checked(self, state, contacts, *args, **kwargs):
        out = collide(self, state, contacts, *args, **kwargs)
        lo = getattr(self.narrow_phase, "shape_aabb_lower", None)
        counter = getattr(self, "_unitport_rejected", None)
        if (counter is None or lo is None or lo.shape[0] != self.model.shape_count
                or state.body_q is None or contacts.rigid_contact_max == 0):
            return out
        wp.launch(kernel, dim=contacts.rigid_contact_max,
                  inputs=[contacts.rigid_contact_count, contacts.rigid_contact_shape0,
                          contacts.rigid_contact_shape1, contacts.rigid_contact_point0,
                          contacts.rigid_contact_point1, contacts.rigid_contact_normal, self.model.shape_body,
                          state.body_q, lo, self.narrow_phase.shape_aabb_upper, CONTACT_BOUNDS_TOL, counter],
                  device=self.device)
        return out

    collide_checked._unitport_fixed = True
    CollisionPipeline.__init__ = __init__
    CollisionPipeline.collide = collide_checked
    return True


def rejected_contacts() -> tuple[int, list]:
    """(contacts dropped so far, [(shape label, shape label)] of the first one per pipeline). Reads the device."""
    return rejected_detail()[:2]


def rejected_detail() -> tuple[int, list, int, int, float]:
    """(dropped, first pairs, non-finite, off-shape, largest off-shape distance in m). Reads the device."""
    total, first, nonfinite, off, far = 0, [], 0, 0, 0.0
    for pipe in _PIPELINES:
        counts = pipe._unitport_rejected.numpy()
        total += int(counts[0])
        nonfinite += int(counts[3])
        off += int(counts[4])
        far = max(far, int(counts[5]) / 1000.0)
        if counts[0]:
            labels = getattr(pipe.model, "shape_label", None) or []
            name = (lambda i: str(labels[i]) if 0 <= i < len(labels) else "#%d" % i)
            first.append((name(int(counts[1])), name(int(counts[2]))))
    return total, first, nonfinite, off, far


def apply() -> list:
    """Install every correction; returns the names of those installed."""
    applied = []
    if _connect_anchor_reference_pose():
        applied.append("connect_anchor_reference_pose")
    if _reject_contacts_outside_their_shapes():
        applied.append("reject_contacts_outside_their_shapes")
    return applied
