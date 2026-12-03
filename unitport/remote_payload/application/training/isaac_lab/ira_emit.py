"""IRA execution lowering at the IsaacLab boundary; emitted runtime is standalone."""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
import re


def execution_for(robot):
    if robot is None or getattr(robot, "ira", None) is None:
        return None
    from unitport_core.ira.control import execution_plan
    plan = execution_plan(robot.ira, robot.active_format)
    supplied = getattr(robot, "ira_execution", None)
    if supplied is not None and supplied != plan:
        raise ValueError("IRA-39: robot execution projection differs from its addressed document")
    keys = [runtime_name(plan, row) for row in plan["joints"]]
    driven = [row for row in plan["joints"] if row["actuation"] != "passive"]
    if (len(set(keys)) != len(keys) or any(row["axis_index"] != 0 for row in driven)
            or len({row["name"] for row in driven}) != len(driven)):
        raise ValueError("IRA-07: this IsaacLab execution adapter requires distinct scalar runtime joint names for every driven, held or scripted address")
    return plan


def runtime_name(plan, row):
    """The DOF name the training engine gives this address.

    A joint with several axes (a ball, which the training USD carries as three
    rotations) is one joint in the model and three DOFs in the engine, named
    `<joint>:<axis>`; a one-axis joint keeps its own name."""
    axes = sum(1 for r in plan["joints"] if r["name"] == row["name"])
    return f"{row['name']}:{row['axis_index']}" if axes > 1 else row["name"]


def action_names(plan):
    rows = {row["address"]: row for row in plan["joints"]}
    return [re.escape(rows[address]["name"]) for address in plan["action_addresses"]]


def action_kinds(plan):
    """What each action column commands, in action order: "position" or "velocity"."""
    rows = {row["address"]: row for row in plan["joints"]}
    return [rows[address].get("drive", "position") for address in plan["action_addresses"]]


def position_action_names(plan):
    """The action joints whose angle means something: every column that is not a velocity drive.

    A velocity-driven joint (a wheel) turns without bound, so its angle is neither observed nor a
    pose to hold; its speed is."""
    return [name for name, kind in zip(action_names(plan), action_kinds(plan)) if kind == "position"]


def initial_positions(plan, supplied, closure=None):
    """The start pose for every addressed DOF, keyed by the engine's DOF name.

    A passive address with no stated start sits at the model's rest. When the
    robot has closed loops, ``closure`` (see ``loop_closure``) solves the passive
    joints so every loop closes around the driven pose; it refuses a pose no
    passive setting can close."""
    rows = {row["address"]: row for row in plan["joints"]}
    extra = set(supplied) - set(rows)
    if extra:
        raise ValueError(f"IRA-10: init pose references absent joint addresses: {sorted(extra)}")
    values = {}
    for address, row in rows.items():
        if address in supplied:
            value = supplied[address]
        elif "initial_position" in row:
            value = row["initial_position"]
        elif row.get("drive") == "velocity":
            value = 0.0
        elif row["actuation"] == "held":
            value = row["target"]
        elif row["actuation"] == "passive":
            value = None
        else:
            raise ValueError(f"IRA-24: initial position is not declared for {address}")
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value)):
            raise ValueError(f"IRA-24: invalid initial position for {address}")
        values[address] = value
    if closure is not None:
        base = {a: rows[a].get("initial_position") for a in rows}
        values = closure(plan, values, base)
    return {re.escape(runtime_name(plan, rows[a])): float(v if v is not None else 0.0)
            for a, v in values.items()}


def _quat_xyz(q):
    """Unit quaternion (w, x, y, z) -> intrinsic x-y-z angles, the order of the
    three rotations a ball becomes in training (measured against Newton's D6)."""
    w, x, y, z = q
    r02 = 2 * (x * z + w * y)
    r12 = 2 * (y * z - w * x)
    r22 = 1 - 2 * (x * x + y * y)
    r01 = 2 * (x * y - w * z)
    r00 = 1 - 2 * (y * y + z * z)
    return [math.atan2(-r12, r22), math.asin(max(-1.0, min(1.0, r02))), math.atan2(-r01, r00)]


def _xyz_quat(a):
    def axis(k, t):
        q = [math.cos(t / 2), 0.0, 0.0, 0.0]
        q[1 + k] = math.sin(t / 2)
        return q

    def mul(p, q):
        return [p[0] * q[0] - p[1] * q[1] - p[2] * q[2] - p[3] * q[3],
                p[0] * q[1] + p[1] * q[0] + p[2] * q[3] - p[3] * q[2],
                p[0] * q[2] - p[1] * q[3] + p[2] * q[0] + p[3] * q[1],
                p[0] * q[3] + p[1] * q[2] - p[2] * q[1] + p[3] * q[0]]
    return mul(mul(axis(0, a[0]), axis(1, a[1])), axis(2, a[2]))


def loop_joints(mjcf_path):
    """Joints on the path of an active closed loop (between its two bodies, below
    their common ancestor). Moving one alone opens the loop."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    out = set()
    for e in range(model.neq):
        if not model.eq_active0[e] or int(model.eq_type[e]) not in (
                int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD)):
            continue
        if int(model.eq_objtype[e]) == int(mujoco.mjtObj.mjOBJ_SITE):
            ends = [int(model.site_bodyid[int(model.eq_obj1id[e])]), int(model.site_bodyid[int(model.eq_obj2id[e])])]
        else:
            ends = [int(model.eq_obj1id[e]), int(model.eq_obj2id[e])]

        def up(b):
            chain = []
            while b > 0:
                chain.append(b)
                b = int(model.body_parentid[b])
            return chain
        a, b = up(ends[0]), up(ends[1])
        shared = set(a) & set(b)
        for body in [x for x in a + b if x not in shared]:
            for j in range(int(model.body_jntadr[body]), int(model.body_jntadr[body]) + int(model.body_jntnum[body])):
                if model.joint(j).name:
                    out.add(model.joint(j).name)
    return out


def noise_joints(robot, plan):
    """Runtime names a reset may perturb: driven DOFs off every closed loop.

    A passive joint is placed by its mechanism and its springs, and a driven joint
    on a loop drags it open; perturbing either at reset starts the episode inside
    a violated constraint (Cassie: two of 64 environments blew up within a step).
    A velocity-driven joint turns without bound: it has no start angle to perturb.
    None means every joint may be perturbed (no passive or velocity-driven joints, no loops)."""
    if plan is None or not any(row["actuation"] == "passive" or row.get("drive") == "velocity"
                               for row in plan["joints"]):
        return None
    try:
        from application.service.robot_assets.service import get_robot_asset_service
        asset = get_robot_asset_service().resolve(robot.sku)
        path = Path(asset.mjcf_path) if asset and getattr(asset, "mjcf_path", None) else None
    except Exception:  # noqa: BLE001
        path = None
    on_loop = loop_joints(path) if path is not None and path.is_file() else set()
    return sorted({re.escape(runtime_name(plan, row)) for row in plan["joints"]
                   if row["actuation"] != "passive" and row.get("drive") != "velocity"
                   and row["name"] not in on_loop})


#: Physics steps that divide the 50 Hz control step, coarse to fine.
STEP_CANDIDATES = (0.005, 0.004, 0.0025, 0.002, 0.001, 0.0005)


def loop_step_bound(mjcf_path):
    """The largest physics step at which the model's closed loops keep the stiffness
    its file states: MuJoCo raises a constraint's time constant to twice the step
    (refsafe), so beyond half the smallest loop `solref` time constant the loops are
    softer than written. Returns (bound, time_constant) or None."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    if int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_REFSAFE):
        return None
    tcs = [float(model.eq_solref[e, 0]) for e in range(model.neq)
           if model.eq_active0[e] and float(model.eq_solref[e, 0]) > 0
           and int(model.eq_type[e]) in (int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD))]
    return (min(tcs) / 2.0, min(tcs)) if tcs else None


def closure_for(robot):
    """``loop_closure`` for the robot's resolved source MJCF; None when it has no loops."""
    try:
        from application.service.robot_assets.service import get_robot_asset_service
        asset = get_robot_asset_service().resolve(robot.sku)
    except Exception:  # noqa: BLE001 - no resolvable MJCF: the PD stage refuses with its own reason
        return None
    path = Path(asset.mjcf_path) if asset and getattr(asset, "mjcf_path", None) else None
    return loop_closure(path) if path is not None and path.is_file() else None


def _free_qpos(model, dofs):
    """qpos indices of the joints owning the given DOFs (a ball's four, a hinge's one)."""
    out = []
    for j in sorted({int(model.dof_jntid[k]) for k in dofs}):
        adr = int(model.jnt_qposadr[j])
        out.extend(range(adr, adr + {0: 7, 1: 4}.get(int(model.jnt_type[j]), 1)))
    return out


def _loop_residual(model, data, q):
    import mujoco
    import numpy as np
    data.qpos[:] = q
    mujoco.mj_fwdPosition(model, data)
    return np.array([data.efc_pos[i] for i in range(data.nefc)
                     if data.efc_type[i] == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)])


def settle_loops(model, data, q, free, iterations=60):
    """Move the DOFs in ``free`` (in place on ``q``) until the model's equality
    constraints close; returns the remaining residual.

    The least-loaded closure: each DOF moves in inverse proportion to its joint's
    spring stiffness (weighted Gauss-Newton on MuJoCo's own equality residual), so
    a sprung joint -- Cassie's shin and heel springs -- stays near its rest. A
    trust region of 0.1 rad per step keeps a linkage near a singular pose from
    spinning a crank onto the other assembly branch."""
    import mujoco
    import numpy as np

    inv_w = np.diag([1.0 / (1.0 + float(model.jnt_stiffness[int(model.dof_jntid[k])])) for k in free])
    r = _loop_residual(model, data, q)
    for _ in range(iterations):
        if not free or np.abs(r).max(initial=0.0) < 1e-10:
            break
        jac = np.zeros((len(r), len(free)))
        for c, k in enumerate(free):
            dq = np.zeros(model.nv)
            dq[k] = 1e-6
            probe = q.copy()
            mujoco.mj_integratePos(model, probe, dq, 1.0)
            jac[:, c] = (_loop_residual(model, data, probe) - r) / 1e-6
        lam = jac @ inv_w @ jac.T
        step = -inv_w @ jac.T @ np.linalg.solve(lam + 1e-12 * np.eye(len(r)), r)
        step *= min(1.0, 0.1 / max(float(np.abs(step).max()), 1e-12))
        dq = np.zeros(model.nv)
        dq[free] = step
        mujoco.mj_integratePos(model, q, dq, 1.0)
        r = _loop_residual(model, data, q)
    return r


def loop_closure(mjcf_path):
    """A start-pose completer for a model with closed loops, or None without any.

    Driven addresses keep their values; passive joints are moved from their stated
    value or rest, each in inverse proportion to its spring stiffness (weighted
    Gauss-Newton on MuJoCo's own equality residual), until every active
    connect/weld closes. A pose the loops cannot close is refused here, at
    compile, instead of being handed to the trainer to snap apart at reset."""
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    loops = [e for e in range(model.neq) if model.eq_active0[e]
             and int(model.eq_type[e]) in (int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD))]
    if not loops:
        return None

    def close(plan, values, base=None):
        rows = {row["address"]: row for row in plan["joints"]}
        by_joint = {}
        for address, row in rows.items():
            by_joint.setdefault(row["name"], []).append((row["axis_index"], address))
        data = mujoco.MjData(model)

        def pose(source):
            q = model.qpos0.copy()
            for name, axes in by_joint.items():
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
                adr = int(model.jnt_qposadr[jid])
                got = {k: source.get(a) for k, a in axes}
                if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_BALL):
                    q[adr:adr + 4] = _xyz_quat([got.get(k) or 0.0 for k in range(3)])
                elif got.get(0) is not None:
                    q[adr] = got[0]
            return q

        qpos = model.qpos0.copy()
        free = []
        for name, axes in by_joint.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"IRA-33: {name} is not a joint of the training model")
            adr, dof, kind = int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid]), int(model.jnt_type[jid])
            stated = {k: values[a] for k, a in axes}
            if kind == int(mujoco.mjtJoint.mjJNT_BALL):
                ang = [stated.get(k) or 0.0 for k in range(3)]
                qpos[adr:adr + 4] = _xyz_quat(ang)
                n = 3
            else:
                if stated.get(0) is not None:
                    qpos[adr] = stated[0]
                n = 1
            if all(rows[a]["actuation"] == "passive" for _k, a in axes):
                free.extend(range(dof, dof + n))

        def residual(q):
            return _loop_residual(model, data, q)

        def settle(q, iterations=60):
            return settle_loops(model, data, q, free, iterations)

        stated = qpos.copy()
        r = settle(qpos)
        moved = max((abs(float(qpos[k] - stated[k])) for k in _free_qpos(model, free)), default=0.0)
        if np.abs(r).max(initial=0.0) > 1e-6 or moved > 0.3:
            # The stated pose does not close: walk the driven joints there from the
            # drawn pose (closed by construction) and re-close at every step, so the
            # linkage stays on the branch the file assembles it in -- a four-bar
            # solved in one jump can land flipped (Cassie's foot crank did).
            target = stated
            # start from the robot's own default pose (its keyframe) when that is
            # stated in full and closes, else from the drawn pose
            qpos = model.qpos0.copy()
            if base and all(v is not None for v in base.values()):
                seed = pose(base)
                if np.abs(settle(seed)).max(initial=0.0) < 1e-6:
                    qpos = seed
            fixed = [k for k in range(model.nq) if k not in set(_free_qpos(model, free))]
            start = qpos.copy()
            for t in np.linspace(0.025, 1.0, 40):
                for k in fixed:
                    qpos[k] = start[k] + t * (target[k] - start[k])
                r = settle(qpos, 40)
            r = settle(qpos, 200)
        if np.abs(r).max(initial=0.0) > 1e-5:
            raise ValueError(
                f"IRA-24: the robot's closed loops cannot close at this start pose (largest gap "
                f"{float(np.abs(r).max()) * 1000:.1f} mm after moving its passive joints). Choose a start "
                "pose the linkage can reach -- a keyframe from the robot's own files always can.")
        out = dict(values)
        for name, axes in by_joint.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            adr = int(model.jnt_qposadr[jid])
            if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_BALL):
                ang = _quat_xyz(qpos[adr:adr + 4] / np.linalg.norm(qpos[adr:adr + 4]))
                for k, a in axes:
                    out[a] = float(ang[k])
            else:
                for _k, a in axes:
                    out[a] = float(qpos[adr])
        return out

    return close


def compile_pd(compiler, plan, robot_node_id):
    """Mass-weight every non-passive address, independent of morphology."""
    from application.physics.mujoco_gain_solver import effective_inertia_diag
    from application.service.robot_assets.service import get_robot_asset_service
    from application.service.robot_assets.runtime import read_mjcf_inertia_overlay
    from unitport_core.ira.actuator_limits import effective_limit, measure_mjcf_limits, project_limits

    if plan["pd_exemptions"]:
        raise ValueError(f"IRA-37: execution needs concrete PD for exempt addresses: {sorted(plan['pd_exemptions'])}")
    rows = [row for row in plan["joints"] if row["actuation"] != "passive"]
    if any("pd" not in row for row in rows):
        raise ValueError("IRA-37: every driven, held and scripted joint needs PD")
    asset = get_robot_asset_service().resolve(compiler._robot.sku)
    path = Path(asset.mjcf_path) if asset and asset.mjcf_path else None
    if path is None or not path.is_file():
        raise ValueError("IRA-37: mass-weighted IRA PD requires the resolved source MJCF")
    # Source and runtime format names need not agree; address is the join key.
    document = compiler._robot.ira
    mjcf_names = []
    for row in rows:
        binding = document["joints"][row["address"]]["bindings"].get("MJCF")
        if binding is None or binding["axis_index"] != 0:
            raise ValueError(f"IRA-07: mass source has no scalar MJCF binding for {row['address']}")
        mjcf_names.append(binding["name"])
    inertia = effective_inertia_diag(
        mjcf_path=path, joint_order_physical=mjcf_names, nominal_qpos=None,
        inertia_overlay=read_mjcf_inertia_overlay(compiler._robot.sku),
    )
    if len(inertia.m_eff) != len(rows) or len(inertia.armature) != len(rows):
        raise ValueError("IRA-37: mass solver returned an incomplete address projection")
    measurement = getattr(compiler._robot, "ira_measurement", None)
    if measurement is None:
        # Standalone compiler callers still need fresh source evidence. The
        # runtime payload has no web app dependency, so use the shared pure
        # extractor directly rather than reading a cached discovery snapshot.
        if compiler._robot.active_format != "MJCF":
            raise ValueError("Active-format actuator limits need fresh physical verification before compilation")
        measurement = measure_mjcf_limits(path)
    physical_limits = project_limits(document, compiler._robot.active_format, snapshot=measurement,
                                     siblings=getattr(compiler._robot, "ira_sibling_measurements", None))
    # Only authored node values are control choices. _pf() also returns schema
    # defaults; those must never stand in for absent physical measurements.
    controls = (getattr(compiler, "_params", {}) or {}).get(robot_node_id, {})
    derived, lines = {}, []
    compiler._effort_envelope_runtime = False
    compiler._velocity_drive_runtime = False
    for index, (row, mass, armature) in enumerate(zip(rows, inertia.m_eff, inertia.armature)):
        measured = physical_limits["by_address"][row["address"]]
        effort = effective_limit(measured["effort"], controls.get("effort_limit"))
        velocity = effective_limit(measured["velocity"], controls.get("velocity_limit"))
        if effort["value"] is None or effort["value"] <= 0:
            raise ValueError(f"{row['address']}: no positive measured effort limit or explicit user control ceiling")
        if row.get("drive") == "velocity":
            # A velocity drive is damping alone: torque = damping x (target speed - speed).
            stiffness, damping = 0.0, mass * row["pd"]["omega_v"]
        else:
            omega, zeta = row["pd"]["omega_n"], row["pd"]["zeta"]
            stiffness, damping = mass * omega ** 2, 2.0 * mass * zeta * omega
        if not all(math.isfinite(v) and v >= 0 for v in (stiffness, damping, armature)):
            raise ValueError(f"IRA-26: nonfinite derived gain for {row['address']}")
        name = re.escape(row["name"])
        envelope = measured.get("effort_envelope")
        velocity_arg = f" velocity_limit_sim={velocity['value']!r}," if velocity["value"] is not None else ""
        if envelope is None and row.get("drive") == "velocity":
            # Computed in Python and applied as a torque, so the drive is the same on every solver.
            compiler._velocity_drive_runtime = True
            lines.extend([
                f"            'ira_{index}': UnitportVelocityDriveCfg(",
                f"                joint_names_expr={[name]!r},",
                f"                stiffness={stiffness!r}, damping={damping!r}, armature={armature!r},",
                f"                effort_limit={effort['value']!r}, effort_limit_sim={effort['value']!r}," + velocity_arg,
                "            ),",
            ])
        elif envelope is None:
            lines.extend([
                f"            'ira_{index}': ImplicitActuatorCfg(",
                f"                joint_names_expr={[name]!r},",
                f"                stiffness={stiffness!r}, damping={damping!r}, armature={armature!r},",
                f"                effort_limit_sim={effort['value']!r}," + velocity_arg,
                "            ),",
            ])
        else:
            # A speed-dependent cap is a per-step clamp on the PD torque, so the PD is
            # computed explicitly; the constant limit stays the ceiling above the curve.
            curve = {k: v for k, v in envelope.items() if k != "source"}
            compiler._effort_envelope_runtime = True
            lines.extend([
                f"            'ira_{index}': UnitportEnvelopeActuatorCfg(",
                f"                joint_names_expr={[name]!r},",
                f"                stiffness={stiffness!r}, damping={damping!r}, armature={armature!r},",
                f"                effort_limit={effort['value']!r}, effort_limit_sim={effort['value']!r}," + velocity_arg,
                f"                envelope={curve!r},",
                "            ),",
            ])
        derived[row["address"]] = {"name": row["name"], "m_eff": float(mass),
                                     "stiffness": float(stiffness), "damping": float(damping),
                                     "armature": float(armature),
                                     "effort_limit": effort, "velocity_limit": velocity}
        if row.get("drive") == "velocity":
            derived[row["address"]]["drive"] = "velocity"
        if envelope is not None:
            derived[row["address"]]["effort_envelope"] = copy.deepcopy(envelope)
    compiler._stashed_pd_meta = {
        "schema": "unitport/ira_pd@1", "robot_sku": compiler._robot.sku,
        "ira_execution": copy.deepcopy(plan),
        "pd_by_address": {row["address"]: dict(row["pd"]) for row in rows},
        "derived_by_address": derived,
        "actuator_limits": physical_limits,
        "m_eff_source": {"mjcf_path": str(path), "qpos_ref": list(inertia.qpos_ref),
                         "source_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "qpos_sha256": inertia.qpos_sha256(),
                         "joint_order_physical": mjcf_names,
                         "nominal_qpos_source": inertia.nominal_qpos_source},
    }
    return lines


ENVELOPE_RUNTIME = r'''
import torch as _envelope_torch
from isaaclab.actuators import IdealPDActuator as _EnvelopeIdealPD, IdealPDActuatorCfg as _EnvelopeIdealPDCfg

class UnitportEnvelopeActuator(_EnvelopeIdealPD):
    def compute(self, control_action, joint_pos, joint_vel):
        control_action = super().compute(control_action, joint_pos, joint_vel)
        cap = effort_envelope_limit(joint_vel, self.cfg.envelope, _envelope_torch.exp)
        cap = _envelope_torch.minimum(cap, self.effort_limit)
        self.applied_effort = _envelope_torch.clamp(self.computed_effort, -cap, cap)
        control_action.joint_efforts = self.applied_effort
        return control_action

@configclass
class UnitportEnvelopeActuatorCfg(_EnvelopeIdealPDCfg):
    class_type: type = UnitportEnvelopeActuator
    envelope: dict = None
'''


VELOCITY_DRIVE_RUNTIME = r'''
from isaaclab.actuators import IdealPDActuator as _VelocityDriveIdealPD, IdealPDActuatorCfg as _VelocityDriveIdealPDCfg

class UnitportVelocityDrive(_VelocityDriveIdealPD):
    """Damping-only drive: torque = damping x (target speed - speed), clipped to the effort limit."""

@configclass
class UnitportVelocityDriveCfg(_VelocityDriveIdealPDCfg):
    class_type: type = UnitportVelocityDrive
'''


def envelope_runtime_lines(compiler):
    """Module-level actuator classes the emitted actuators name; nothing when none is used.

    The envelope curve itself is ``unitport_core.ira.effort_envelope``'s own source, so
    training and every other reader evaluate one definition."""
    lines = []
    if getattr(compiler, "_velocity_drive_runtime", False):
        lines += VELOCITY_DRIVE_RUNTIME.splitlines() + [""]
    if getattr(compiler, "_effort_envelope_runtime", False):
        from unitport_core.ira.effort_envelope import runtime_source
        lines += (runtime_source() + ENVELOPE_RUNTIME).splitlines() + [""]
    return lines


def bundle_pd_payload(block, robot_sku, action_addresses, default_joint_pos):
    """Project compiler-derived design gains without claiming runtime parity."""
    if block.get("robot_sku") != robot_sku:
        raise ValueError("IRA-39: IRA PD sidecar describes another robot")
    plan = block.get("ira_execution")
    if not isinstance(plan, dict) or action_addresses != plan.get("action_addresses"):
        raise ValueError("IRA-39: bundle action addresses differ from the compiled execution order")
    if len(default_joint_pos) != len(action_addresses) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in default_joint_pos):
        raise ValueError("IRA-39: bundle initial pose does not align with its action addresses")
    rows = {row["address"]: row for row in plan["joints"] if row["actuation"] != "passive"}
    pd, derived = block.get("pd_by_address"), block.get("derived_by_address")
    if not isinstance(pd, dict) or not isinstance(derived, dict) or set(pd) != set(rows) or set(derived) != set(rows):
        raise ValueError("IRA-37: bundle PD must cover every driven, held and scripted address")
    for address, row in rows.items():
        if pd[address] != row.get("pd") or derived[address].get("name") != row["name"]:
            raise ValueError(f"IRA-37: sidecar control identity differs at {address}")
        mass = derived[address].get("m_eff")
        if not isinstance(mass, (int, float)) or not math.isfinite(mass) or mass <= 0:
            raise ValueError(f"IRA-37: missing measured effective inertia at {address}")
        if row.get("drive") == "velocity":
            expected = {"stiffness": 0.0, "damping": mass * pd[address]["omega_v"]}
        else:
            expected = {"stiffness": mass * pd[address]["omega_n"] ** 2,
                        "damping": 2 * mass * pd[address]["omega_n"] * pd[address]["zeta"]}
        for field, value in expected.items():
            actual = derived[address].get(field)
            if not isinstance(actual, (int, float)) or not math.isfinite(actual) or not math.isclose(actual, value, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"IRA-37: corrupted compiler-derived {field} at {address}")
    provenance = block.get("m_eff_source")
    if not isinstance(provenance, dict) or not provenance.get("source_file_sha256") or not provenance.get("qpos_sha256"):
        raise ValueError("IRA-37: effective-inertia provenance is absent")
    return {
        "pd_param": {"schema": "unitport/ira_pd@1", "by_address": copy.deepcopy(pd)},
        "mujoco_pd_gains": [float(derived[a]["stiffness"]) for a in action_addresses],
        "mujoco_pd_damping": [float(derived[a]["damping"]) for a in action_addresses],
        "pd_derivation": {"method": "compiler_mass_matrix", "array_ordering": "action_addresses",
                          "action_addresses": list(action_addresses), "ira_execution": copy.deepcopy(plan),
                          "m_eff_source": copy.deepcopy(provenance), "by_address": copy.deepcopy(derived),
                          "calibration": {"verdict": "NOT CHECKED", "reason": "runtime inertia parity has not been measured"}},
        "sim2sim_audit": {"status": "NOT CHECKED", "reason": "design gains exported; second-engine runtime behavior was not measured"},
    }


# The deployed config carries this code itself; no compiler package is needed
# on the training machine. The existing action term invokes it each physics
# substep, so held/scripted targets are not delayed until a policy step.
RUNTIME_SOURCE = r'''
import re as _ira_re
import torch as _ira_torch

class UnitportIRAAction(mdp.JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._ira_controls = []
        self._ira_permutation = cfg.ira_execution["physical_from_canonical"]
        self._ira_permuted_ids = None
        if self._ira_permutation != list(range(len(self._ira_permutation))):
            rows = {r["address"]: r for r in cfg.ira_execution["joints"]}
            self._ira_permuted_ids = []
            for address in cfg.ira_execution["physical_order"]:
                physical = rows[address]["name"]
                ids, names = self._asset.find_joints([_ira_re.escape(physical)], preserve_order=True)
                if names != [physical] or len(ids) != 1:
                    raise ValueError(f"IRA-08: physical permutation cannot bind {address}")
                self._ira_permuted_ids.append(ids[0])
        for row in cfg.ira_execution["joints"]:
            if row["actuation"] in ("driven", "passive"):
                continue
            ids, names = self._asset.find_joints([_ira_re.escape(row["name"])], preserve_order=True)
            if names != [row["name"]] or len(ids) != 1:
                raise ValueError(f"IRA-06: runtime joint binding failed for {row['address']}: {names}")
            position = self._asset.data.joint_pos[:, ids].clone()
            self._ira_controls.append((row, ids, position))
        # Action columns are in address order; a velocity column commands a speed, the rest an angle.
        by_address = {r["address"]: r for r in cfg.ira_execution["joints"]}
        self._ira_split = None
        kinds = []
        if any(r.get("drive") == "velocity" for r in cfg.ira_execution["joints"]):
            kinds = [by_address[a].get("drive", "position") for a in cfg.ira_execution["action_addresses"]]
        if "velocity" in kinds:
            columns = {"position": [], "velocity": []}
            joints = {"position": [], "velocity": []}
            for column, (address, kind) in enumerate(zip(cfg.ira_execution["action_addresses"], kinds)):
                physical = by_address[address]["name"]
                ids, names = self._asset.find_joints([_ira_re.escape(physical)], preserve_order=True)
                if names != [physical] or len(ids) != 1:
                    raise ValueError(f"IRA-06: runtime joint binding failed for {address}: {names}")
                columns[kind].append(column)
                joints[kind].append(ids[0])
            # A speed command adds to zero, never to a start angle.
            if isinstance(self._offset, _ira_torch.Tensor):
                self._offset[:, columns["velocity"]] = 0.0
            limits = _ira_torch.as_tensor(
                [float((cfg.ira_velocity_limits or {}).get(a, float("inf"))) for a, k in
                 zip(cfg.ira_execution["action_addresses"], kinds) if k == "velocity"],
                dtype=self._processed_actions.dtype, device=self._processed_actions.device)
            self._ira_split = (columns, joints, limits)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        selected = slice(None) if env_ids is None else env_ids
        for row, ids, position in self._ira_controls:
            position[selected] = self._asset.data.joint_pos[selected][:, ids]

    def apply_actions(self):
        if self._ira_split is not None:
            columns, joints, limits = self._ira_split
            if columns["position"]:
                self._asset.set_joint_position_target(
                    self._processed_actions[:, columns["position"]], joint_ids=joints["position"])
            speed = self._processed_actions[:, columns["velocity"]]
            self._asset.set_joint_velocity_target(
                _ira_torch.maximum(_ira_torch.minimum(speed, limits), -limits), joint_ids=joints["velocity"])
        elif self._ira_permuted_ids is None:
            super().apply_actions()
        else:
            self._asset.set_joint_position_target(
                self._processed_actions[:, self._ira_permutation], joint_ids=self._ira_permuted_ids)
        for row, ids, position in self._ira_controls:
            category = row["actuation"]
            if category == "held" and row.get("drive") == "velocity":
                mode, value = "velocity", 0.0   # a held velocity drive is a brake
            elif category == "held":
                mode, value = "position", row["target"]
            else:
                signal = row["signal"]
                if signal["source"] in ("constant_position", "constant_velocity"):
                    mode = signal["source"].removeprefix("constant_")
                    value = signal["value"]
                else:
                    channels = getattr(self._env, "unitport_ira_signals", None)
                    if channels is None or signal["channel"] not in channels:
                        raise ValueError(f"IRA-22: external signal missing for {row['address']}: {signal['channel']}")
                    payload = channels[signal["channel"]]
                    if not isinstance(payload, dict) or set(payload) != {"mode", "value"}:
                        raise ValueError(f"IRA-22: external channel requires mode and value for {row['address']}")
                    mode, value = payload["mode"], payload["value"]
            if mode not in ("position", "velocity"):
                raise ValueError(f"IRA-22: unknown target mode {mode!r} for {row['address']}")
            target = _ira_torch.as_tensor(value, dtype=position.dtype, device=position.device)
            if target.ndim == 1 and target.shape[0] == position.shape[0]:
                target = target[:, None]
            if target.ndim > 2 or (target.ndim and target.shape not in ((1,), (1, 1), position.shape)):
                raise ValueError(f"IRA-22: external target shape differs for {row['address']}")
            if not bool(_ira_torch.isfinite(target).all()):
                raise ValueError(f"IRA-22: nonfinite target for {row['address']}")
            if mode == "velocity":
                position.add_(target * self._env.physics_dt)
                velocity = _ira_torch.ones_like(position) * target
            else:
                position.copy_(_ira_torch.ones_like(position) * target)
                velocity = _ira_torch.zeros_like(position)
            self._asset.set_joint_position_target(position, joint_ids=ids)
            self._asset.set_joint_velocity_target(velocity, joint_ids=ids)

@configclass
class UnitportIRAActionCfg(mdp.JointPositionActionCfg):
    class_type: type = UnitportIRAAction
    ira_execution: dict = None
    ira_velocity_limits: dict = None
'''


# Training-only actuator delay (choreography_design.md §8.11 A8). Emitted only when the
# Playground's action delay is on. It keeps the implicit PD: each physics substep hands
# the solver the policy target from d substeps earlier, d drawn per environment at every
# reset from [min, max]. The first target after a reset fills the whole history, so an
# episode never starts from a stale target. The deploy contract does not change.
ACTION_DELAY_SOURCE = r'''
import torch as _delay_torch

class _UnitportActionDelay:
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        lo, hi = cfg.delay_substeps
        if not (isinstance(lo, int) and isinstance(hi, int) and 0 <= lo <= hi):
            raise ValueError(f"action delay must be whole substeps 0 <= min <= max, got {cfg.delay_substeps!r}")
        self._delay_range = (lo, hi)
        count, width = self._processed_actions.shape
        device = self._processed_actions.device
        self._delay_buffer = _delay_torch.zeros((hi + 1, count, width), dtype=self._processed_actions.dtype, device=device)
        self._delay_rows = _delay_torch.arange(count, device=device)
        self._delay_steps = _delay_torch.randint(lo, hi + 1, (count,), device=device)
        self._delay_fresh = _delay_torch.ones(count, dtype=_delay_torch.bool, device=device)
        self._delay_pending = True
        self._delay_head = 0

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        lo, hi = self._delay_range
        drawn = self._delay_steps[ids]
        self._delay_steps[ids] = _delay_torch.randint(lo, hi + 1, drawn.shape, device=drawn.device)
        self._delay_fresh[ids] = True
        self._delay_pending = True

    def delayed_targets(self, current):
        length = self._delay_range[1] + 1
        self._delay_head = (self._delay_head + 1) % length
        self._delay_buffer[self._delay_head] = current
        if self._delay_pending:
            fresh = self._delay_fresh
            self._delay_buffer[:, fresh] = current[fresh]
            fresh[:] = False
            self._delay_pending = False
        slot = (self._delay_head - self._delay_steps) % length
        return self._delay_buffer[slot, self._delay_rows]

    def apply_actions(self):
        current = self._processed_actions
        self._processed_actions = self.delayed_targets(current)
        try:
            super().apply_actions()
        finally:
            self._processed_actions = current
'''


def action_delay_lines(action_base, cfg_base):
    """The delayed action term over ``action_base`` and its cfg ``UnitportDelayedActionCfg``
    (with ``delay_substeps=(min, max)``) over ``cfg_base``; the caller emits it only when on."""
    return (ACTION_DELAY_SOURCE + f"""
class UnitportDelayedAction(_UnitportActionDelay, {action_base}):
    pass

@configclass
class UnitportDelayedActionCfg({cfg_base}):
    class_type: type = UnitportDelayedAction
    delay_substeps: tuple = (0, 0)
""").splitlines() + [""]
