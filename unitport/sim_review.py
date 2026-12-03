# -*- coding: utf-8 -*-
"""Local MuJoCo sim2sim review launcher (S3, simulation_design.md §4).

Opens an interactive MuJoCo viewer on THIS machine and rolls out an exported
policy bundle (``policy.onnx`` + ``deploy.json``) against a robot model — the
local counterpart of the in-page player (S2), for users who want to watch the
policy on their own display or use Isaac-class fidelity.

Run by the helper's ``start-sim`` verb via a MuJoCo-capable interpreter (needs
``mujoco`` + ``onnxruntime`` + ``numpy`` — the same env that finalizes bundles).
It is a **fixed-verb-launched, enumerated-argument script** — never arbitrary
shell (C11 §7): the helper invokes it with validated ``--bundle`` / ``--model``
paths only.

The rollout is byte-for-byte the same contract the in-page player uses (same obs
term order, clip / scale / history through obs_history.py, the rows replay_buildable.json
lists, ``height_scan`` over the handed scene, LiDAR rows and CNN images through ray_scanner.py with the
recorded obstacle pool (obstacle_pool.py), ``projected_gravity = Rᵀ·[0,0,-1]``, body-frame angular
velocity, joint_pos relative to default, USD→MJCF joint permutation, PD with
``mujoco_pd_gains`` + effort clip). ``--headless-steps N`` runs the rollout with
NO window (self-check / CI) and prints the outcome.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = 'unitport'

from .remote_payload.application.physics.mjcf_pd_prep import neutralize_mjcf_passive_dissipation
from .obs_history import TermPost

REPLAY_BUILDABLE = json.loads((Path(__file__).resolve().parent / 'replay_buildable.json').read_text(encoding='utf-8'))


def replay_builds(term: dict, tier: str, vocab: dict | None = None) -> bool:
    """canvas.html simReplayBuilds over the same replay_buildable.json: can ``tier`` rebuild this row?"""
    v = REPLAY_BUILDABLE if vocab is None else vocab
    has = lambda tiers: isinstance(tiers, list) and tier in tiers
    name = str(term.get('name') or '')
    src = term.get('source') if isinstance(term.get('source'), str) else ''
    by = lambda table, s: any(s.startswith(p) and has(t) for p, t in (table or {}).items())
    return (has((v.get('sources') or {}).get(src)) or has((v.get('names') or {}).get(name))
            or by(v.get('name_prefixes'), name) or (bool(src) and by(v.get('source_prefixes'), src)))


def replay_need(term: dict, vocab: dict | None = None) -> str | None:
    """canvas.html simReplayNeed over the same file: what the helper must be handed to build this row, or None."""
    v = REPLAY_BUILDABLE if vocab is None else vocab
    name = str(term.get('name') or '')
    need = (v.get('needs') or {}).get(name)
    return need or next((n for p, n in (v.get('name_prefix_needs') or {}).items() if name.startswith(p)), None)


def refuse_unbuildable(terms: list, handed: set, vocab: dict | None = None, images: list | None = None) -> None:
    """Every row this review cannot rebuild, named; a row it could build without what it needs, named too.

    A CNN image input (deploy_contract.image_inputs) is a row too, judged by its ray__ term.
    """
    v = REPLAY_BUILDABLE if vocab is None else vocab
    rows = [t for t in terms if constant_observation(t) is None] + [{'name': i.get('term')} for i in images or []]
    cannot = [t.get('name') for t in rows if not replay_builds(t, 'helper', v)]
    if cannot:
        raise ValueError('sim: this local review cannot rebuild the policy observation(s) ' + ', '.join(map(str, cannot))
                         + '; play the policy in the page instead')
    short = ['%s (needs the %s)' % (t['name'], replay_need(t, v)) for t in rows
             if replay_need(t, v) and replay_need(t, v) not in handed]
    if short:
        raise ValueError('sim: ' + ', '.join(short) + ' was not handed to the local review; launch it from the canvas')


def constant_observation(term: dict) -> list[float] | None:
    """Read an explicitly recorded deploy constant; never fabricate missing values."""
    if term.get('source') != 'constant' and 'values' not in term:
        return None
    values, dim = term.get('values'), term.get('dim')
    scale, clip = term.get('scale'), term.get('clip')
    finite = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    valid_scale = finite(scale) or (isinstance(scale, list) and len(scale) == dim and all(finite(v) for v in scale))
    valid_clip = clip is None or (isinstance(clip, list) and len(clip) == 2 and all(finite(v) for v in clip) and clip[0] <= clip[1])
    if (term.get('source') != 'constant' or type(dim) is not int or dim <= 0
            or type(term.get('history_length', 1)) is not int or term.get('history_length', 1) != 1
            or not valid_scale or not valid_clip or not isinstance(values, list) or len(values) != dim
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)):
        raise ValueError('sim: invalid constant observation ' + str(term.get('name')))
    return values


def _timing(deploy: dict, manifest: dict | None = None) -> tuple[float, int]:
    """Resolve the recorded control clock; a model's default is not evidence."""
    manifest = manifest or {}
    runtime = manifest.get("runtime") or {}
    contract = manifest.get("deploy_contract") or {}
    dec = deploy.get("decimation")
    if dec is None:
        dec = contract.get("decimation", runtime.get("decimation"))
    if isinstance(dec, bool) or not isinstance(dec, (int, float)) or not math.isfinite(dec) or dec < 1 or int(dec) != dec:
        raise ValueError("sim: missing or invalid recorded decimation; re-export this bundle")
    freq = deploy.get("control_frequency_hz")
    if freq is None:
        freq = runtime.get("control_frequency_hz")
    sim_dt = deploy.get("sim_dt")
    if sim_dt is not None and (isinstance(sim_dt, bool) or not isinstance(sim_dt, (int, float)) or not math.isfinite(sim_dt) or sim_dt <= 0):
        raise ValueError("sim: invalid recorded sim_dt")
    if freq is None and sim_dt is not None:
        freq = 1.0 / (sim_dt * dec)
    if isinstance(freq, bool) or not isinstance(freq, (int, float)) or not math.isfinite(freq) or freq <= 0:
        raise ValueError("sim: missing or invalid recorded control_frequency_hz; re-export this bundle")
    if sim_dt is not None and not math.isclose(sim_dt * dec * freq, 1.0, rel_tol=1e-6):
        raise ValueError("sim: control_frequency_hz disagrees with sim_dt and decimation")
    return float(freq), int(dec)


def _configure_timing(model, deploy: dict) -> tuple[float, int]:
    freq, dec = _timing(deploy)
    # Validate the whole pair before touching the model. Preserve the trained
    # number of physics steps and its control period, independent of MJCF dt.
    model.opt.timestep = 1.0 / (freq * dec)
    return 1.0 / freq, dec


def _load(bundle: Path):
    deploy = json.loads((bundle / "deploy.json").read_text(encoding="utf-8"))
    from .remote_payload.application.training.policy_interface_consumer import validate_deploy
    validate_deploy(deploy)
    manifest = None
    if deploy.get("decimation") is None or (deploy.get("control_frequency_hz") is None and deploy.get("sim_dt") is None):
        manifest_path = next((bundle / name for name in ("manifest.yaml", "manifest.yml")
                              if (bundle / name).is_file()), None)
        if manifest_path is not None:
            # Historical bundles already carry this source. PyYAML is the
            # existing finalize dependency; it is needed only on this path.
            import yaml
            manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    freq, dec = _timing(deploy, manifest)
    deploy = dict(deploy, control_frequency_hz=freq, decimation=dec)
    onnx = bundle / (deploy.get("policy_file") or "policy.onnx")
    if not onnx.exists():
        onnx = bundle / "policy.onnx"
    if deploy.get('policy_interface') is not None:
        from .remote_payload.application.training.policy_interface_consumer import validate_policy_artifact
        record = deploy['policy_artifact']
        expected = (bundle / record['file']).resolve()
        if not expected.is_relative_to(bundle.resolve()) or expected != onnx.resolve():
            raise ValueError('policy_artifact_path_mismatch')
        validate_policy_artifact(record, onnx.read_bytes())
    return deploy, onnx


def _physical_names(deploy: dict, roles: list, supplied) -> list:
    """The model's own joint name for each policy role, never a guess.

    Until 2026-09-26 this was a string swap — `hip_FL` -> `FL_hip_joint` — and
    the comment beside it admitted it only held for Unitree naming. The page
    deleted its copy of that heuristic on 2026-09-04; this one survived in the
    wheel, so a local review of any robot named differently died on
    `names.index(...)` with a bare ValueError, and a robot that happened to
    match the shape by accident would have been driven through the wrong
    joints in silence.

    The names travel WITH the review now: the canvas knows the role -> physical
    mapping (it is the robot's own registry table) and sends it beside the
    model, the same way it already sends the model itself. Two fallbacks, both
    honest: the bundle may carry the mapping itself, and roles that ARE the
    model's names need no mapping at all. Nothing else is attempted.
    """
    if supplied:
        absent = [r for r in roles if not supplied.get(r)]
        if absent:
            raise SystemExit(
                "the joint-name table does not name a model joint for "
                + ", ".join(absent[:6]) + (", ..." if len(absent) > 6 else "")
                + "\nIt has: " + ", ".join(sorted(supplied)[:12])
                + "\nThese have to be this policy's roles (deploy.json joint_sdk_names).")
        return [str(supplied[r]) for r in roles]
    plan = ((deploy.get("pd_derivation") or {}).get("ira_execution") or {})
    by_address = {str(r.get("address")): str(r.get("name"))
                  for r in (plan.get("joints") or []) if r.get("address") and r.get("name")}
    if by_address and all(r in by_address for r in roles):
        return [by_address[r] for r in roles]
    return list(roles)


def _slots(model, names: list, roles: list):
    """(qpos index, qvel index, actuator index) per joint, asked of the model.

    Positions are not identities: qpos order is the MJCF's body-tree walk, the
    actuator order is whatever `<actuator>` was written in, and the base may or
    may not be a free joint. The old code assumed `qpos[7:]`, `qvel[6:]`,
    `jnt_range[1:]` and `ctrl[i] == joint i` all at once.
    """
    import mujoco
    import numpy as np

    qa, va, ca, jid_out, missing = [], [], [], [], []
    drives = {int(model.actuator_trnid[a][0]): a
              for a in range(model.nu) if int(model.actuator_trntype[a]) == 0}
    for role, name in zip(roles, names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0 or int(model.jnt_type[jid]) == mujoco.mjtJoint.mjJNT_FREE or jid not in drives:
            missing.append(f"{role} -> {name!r}")
            continue
        qa.append(int(model.jnt_qposadr[jid]))
        va.append(int(model.jnt_dofadr[jid]))
        ca.append(drives[jid])
        jid_out.append(jid)
    if missing:
        have = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
        raise SystemExit(
            "this policy drives joints the supplied model does not have an actuated joint for:\n  "
            + "\n  ".join(missing)
            + "\nthe model declares: " + ", ".join(str(h) for h in have if h)
            + "\nPass --joint-names '<json list>' naming this robot's own joints in the order of "
              "deploy.json's joint_sdk_names, or launch the review from the canvas, which sends them.")
    return np.asarray(qa), np.asarray(va), np.asarray(ca), np.asarray(jid_out)


def _resolve_model(deploy: dict, model_arg: str) -> Path:
    """The model comes from OUTSIDE this package — always.

    Until 2026-08-16 a slim Go2 MJCF shipped inside the wheel and this function
    fell back to it. It was a third-party asset (a Menagerie derivative) riding
    along in a package whose whole job is to be a connector, so it was removed.
    The canvas now derives the same mesh-free model from the user's own
    Menagerie copy and delivers it with the `start-sim` command; the helper
    writes it into the run dir and passes it here as --model. Running it by hand
    works the same way: point --model at any MJCF you have locally.
    """
    if model_arg:
        p = Path(model_arg)
        if p.is_file():
            return p
        raise SystemExit(f"--model {model_arg!r} is not a file")
    sku = deploy.get("robot_sku") or ""
    raise SystemExit(
        f"no MuJoCo model supplied for robot {sku!r}. This package ships none by design. "
        "Launch the review from the canvas (it sends the model with the command), or pass "
        "--model <mjcf> explicitly."
    )


def _stream_serve(target, m, d, step, cmd, reset, deploy, model_path, hz=30.0, set_blank=None, on_message=None,
                  extra=None) -> int:
    """Bridged-tier stream server (simulation_design.md §8.7).

    Deliberately a MODULE-LEVEL sibling of the viewer/headless paths, not a
    change to them: it drives the same `step` closure and only ever writes into
    `cmd` in place. Nothing here can alter obs assembly, PD or the permutation.

    Transport is a **loopback TCP socket**, newline-delimited JSON both ways:
      · not stdout — stdout is already the helper's log pump (`_pump_sim`),
        and 30 Hz state frames would be mangled by its log coalescing;
      · loopback only — the helper binds an ephemeral port on 127.0.0.1 and
        passes it in, so no listening surface and no new authentication surface is
        created. A non-loopback target is refused outright.
    """
    import base64
    import hashlib
    import json
    import socket
    import time

    import numpy as np

    host, _, port_s = str(target).rpartition(":")
    host = host or "127.0.0.1"
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(f"--stream-connect must target loopback, got {host!r}")
    try:
        port = int(port_s)
    except ValueError:
        raise SystemExit(f"--stream-connect needs host:port, got {target!r}")

    sock = socket.create_connection(("127.0.0.1", port), timeout=10.0)
    sock.setblocking(False)
    rx = b""

    def send(obj):
        try:
            sock.sendall((json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8"))
            return True
        except OSError:
            return False

    digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    send({"kind": "hello", "nq": int(m.nq), "nv": int(m.nv), "nu": int(m.nu),
          "nbody": int(m.nbody), "model_digest": "sha256:" + digest,
          "dt": float(m.opt.timestep), "decimation": deploy["decimation"],
          "control_frequency_hz": deploy["control_frequency_hz"],
          "robot_sku": deploy.get("robot_sku") or "", "engine": "mujoco"})

    ctl_dt = 1.0 / deploy["control_frequency_hz"]
    emit_dt = 1.0 / hz
    playing, rate, dropped, seq = True, 1.0, 0, 0
    acc, last_emit, last_wall = 0.0, 0.0, time.monotonic()
    MAX_CATCHUP = 8

    while True:
        # ── inbound commands: latest-wins, never queued ──
        try:
            chunk = sock.recv(65536)
            if chunk == b"":
                break                                  # helper closed → stop burning
            rx += chunk
        except BlockingIOError:
            pass
        except OSError:
            break
        while b"\n" in rx:
            line, _, rx = rx.partition(b"\n")
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            act = msg.get("act")
            if act == "unsubscribe" or act == "stop":
                send({"kind": "end", "reason": msg.get("reason") or "unsubscribed"})
                sock.close()
                return 0
            if act == "play":
                playing = True
            elif act == "pause":
                playing = False
            elif act == "reset":
                reset(); seq = 0; acc = 0.0
            elif act == "step":
                for _ in range(max(1, int(msg.get("n") or 1))):
                    step()
            elif act == "blank" and set_blank is not None:
                set_blank(msg.get("on"))           # LDR-D14 masked comparison: every ray reads as a miss
            elif act == "rate":
                try:
                    rate = max(0.1, min(4.0, float(msg.get("rate") or 1.0)))
                except (TypeError, ValueError):
                    pass
            if on_message is not None:
                on_message(msg)                    # a hierarchical bundle's goals (sim_hierarchy.Chain.on_message)
            c = msg.get("cmd")
            if isinstance(c, dict):
                cmd[0] = float(c.get("vx", cmd[0]))
                cmd[1] = float(c.get("vy", cmd[1]))
                cmd[2] = float(c.get("wz", cmd[2]))

        now = time.monotonic()
        dt = min(now - last_wall, 0.25)
        last_wall = now
        if playing:
            acc += dt * rate
            budget = MAX_CATCHUP
            while acc >= ctl_dt and budget > 0:
                step()
                acc -= ctl_dt
                budget -= 1
            if acc >= ctl_dt:                          # engine cannot keep up
                dropped += int(acc // ctl_dt)
                acc = acc % ctl_dt
        else:
            acc = 0.0

        if now - last_emit >= emit_dt:
            last_emit = now
            q = np.concatenate([np.asarray(d.qpos, dtype=np.float32),
                                np.asarray(d.qvel, dtype=np.float32)])
            seq += 1
            frame = {"kind": "state", "seq": seq, "t": float(d.time),
                     "q": base64.b64encode(q.tobytes()).decode("ascii"),
                     "fell": bool(d.qpos[2] < 0.12), "src_ts": time.time(), "drop": dropped}
            if extra is not None:
                frame["nav"] = extra()
            if not send(frame):
                break
            dropped = 0
        time.sleep(0.002)

    try:
        sock.close()
    except OSError:
        pass
    return 0


def _native_control(plan, roles, actuator_ids, actuator_count):
    if plan.get('action_addresses') != roles:
        raise ValueError('policy_control_order_mismatch')
    unsupported = [row['address'] for row in plan['joints'] if row.get('actuation') not in ('driven', 'passive')]
    if unsupported:
        raise ValueError('policy_control_mode_unsupported: ' + ', '.join(unsupported))
    if sorted(int(value) for value in actuator_ids) != list(range(actuator_count)):
        raise ValueError('policy_control_extra_actuator: source contains an unclaimed native drive')


def _native_pd(model, model_path, deploy, plan, physical_names, qpos_addresses):
    import numpy as np
    import mujoco
    from .remote_payload.application.physics.mujoco_gain_solver import solve
    from .remote_payload.application.training.policy_interface_consumer import _equal
    roles = deploy['joint_sdk_names']
    # Gains are weighed where the training compile weighed them (keyframe 0, else qpos0:
    # solve's nominal_qpos=None); the robot spawns at the policy's own offset pose, which
    # is the canvas pose and need not equal any IRA initial_position (an imported robot
    # may declare none).
    spawn = np.array(model.qpos0, copy=True)
    if model.nkey:
        spawn[:] = model.key_qpos[0]
    by_address = {row['address']: row for row in plan['joints']}
    for row in plan['joints']:
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, row['name'])
        if joint < 0 or int(model.jnt_type[joint]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            raise ValueError('policy_control_joint_unsupported: ' + row['name'])
    spawn[np.asarray(qpos_addresses, dtype=int)] = np.asarray(deploy['default_joint_pos'], dtype=float)
    groups = {}
    for address in roles:
        pd = by_address[address]['pd']
        # A velocity-driven joint is designed by its bandwidth alone; a position-driven one by frequency and ratio.
        keys = ('omega_v',) if by_address[address].get('drive') == 'velocity' else ('omega_n','zeta')
        recorded = deploy['pd_param']['by_address'][address]
        if set(recorded) - {'group'} != set(keys):
            raise ValueError('policy_interface_consumer_mismatch: player.pd.' + address)
        expected = {key:recorded[key] for key in keys}
        _equal({key:pd[key] for key in keys}, expected, 'player.pd.' + address)
        groups[address] = expected
    gains = solve(mjcf_path=model_path,joint_order_physical=physical_names,joint_ir_roles=roles,
                  nominal_qpos=None,pd_param=dict(schema='unitport/ira_pd@1',by_address=groups))
    return np.asarray(gains.kp), np.asarray(gains.kd), spawn


def _recorded_env(bundle: Path) -> str:
    for rel in ('env.yaml', 'params/env.yaml'):
        if (bundle / rel).is_file():
            return (bundle / rel).read_text(encoding='utf-8')
    raise ValueError('sim: this policy\'s sensors need the bundle\'s recorded env.yaml (sensor geometry); re-export this bundle')


def _training_scene(bundle: Path):
    """``(record, world_xml)`` of a policy trained in an authored scene (manifest deploy_contract.training_scene and
    the bundle's own ``scene_world.xml``, checked against its digest), else ``(None, None)``."""
    import hashlib
    path = next((bundle / name for name in ('manifest.json', 'manifest.yaml', 'manifest.yml') if (bundle / name).is_file()),
                None)
    if path is None:
        return None, None
    text = path.read_text(encoding='utf-8')
    if path.suffix == '.json':
        doc = json.loads(text)
    else:
        import yaml
        doc = yaml.safe_load(text)
    record = ((doc or {}).get('deploy_contract') or {}).get('training_scene')
    if record is None:
        return None, None
    rows = (record.get('spawn') or {}).get('rows') if isinstance(record, dict) else None
    if (not isinstance(record, dict) or record.get('world') != 'scene_world.xml' or not isinstance(rows, list) or not rows
            or not isinstance(record.get('entities'), list)):
        raise ValueError('sim: the bundle\'s training scene record is malformed; re-export this bundle')
    world = bundle / 'scene_world.xml'
    if not world.is_file():
        raise ValueError('review_scene_missing: this policy trained in a scene, but its bundle has no scene_world.xml; '
                         're-export this bundle')
    data = world.read_bytes()
    if 'sha256:' + hashlib.sha256(data).hexdigest() != record.get('world_digest'):
        raise ValueError('review_scene_corrupt: the bundle\'s scene_world.xml does not match its recorded digest')
    return record, data.decode('utf-8')


def _manifest_contract(bundle: Path) -> dict:
    """The bundle manifest's deploy_contract, {} when the bundle has no manifest."""
    for name in ('manifest.json', 'manifest.yaml', 'manifest.yml'):
        path = bundle / name
        if path.is_file():
            text = path.read_text(encoding='utf-8')
            if name.endswith('.json'):
                doc = json.loads(text)
            else:
                import yaml
                doc = yaml.safe_load(text)
            return (doc or {}).get('deploy_contract') or {}
    return {}


def _recorded_sensors(bundle: Path, deploy: dict):
    """deploy_contract.sensors (deploy.json first, then the manifest, as the page reads it); None when not recorded."""
    sensors = deploy.get('sensors')
    if sensors is None:
        sensors = _manifest_contract(bundle).get('sensors')
    if sensors is not None and not isinstance(sensors, list):
        raise ValueError('sim: the bundle\'s deploy_contract.sensors is not a list; re-export this bundle')
    return sensors


def _recorded_image_inputs(bundle: Path, deploy: dict) -> list:
    """The CNN LiDAR images the ONNX takes after ``obs`` (deploy_contract.image_inputs), in order; [] for none.

    deploy.json first, then the bundle manifest's deploy_contract (the page reads the manifest's copy).
    """
    images = deploy.get('image_inputs')
    if images is None:
        images = _manifest_contract(bundle).get('image_inputs')
    images = images or []
    if not isinstance(images, list):
        raise ValueError('sim: the bundle\'s image_inputs is not a list; re-export this bundle')
    for img in images:
        shape = img.get('shape') if isinstance(img, dict) else None
        if (not isinstance(img, dict) or not isinstance(img.get('input'), str) or not img['input']
                or not str(img.get('term') or '').startswith('ray__') or not isinstance(shape, list) or len(shape) != 3
                or any(type(v) is not int or v < 1 for v in shape)):
            raise ValueError('sim: a recorded LiDAR image input is malformed (%r); re-export this bundle' % (img,))
    return images


def _model_body(m, recorded: str, body_names, label: str) -> int:
    """The model body of a recorded training body: the canvas's table (the IR role match), else the same name."""
    import mujoco
    name = recorded
    if body_names:
        name = body_names.get(recorded)
        if not name:
            raise ValueError('sim: %s body has no unique MuJoCo mapping: %s' % (label, recorded))
    index = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    if index < 0:
        raise ValueError('sim: %s body is absent from the loaded model: %s' % (label, name))
    return int(index)


def build(bundle: Path, model_arg: str, scene: str, headless_steps: int,
        stream_connect: str = "", joint_names=None, model_source: str = "", scene_instance: str = "",
        body_names=None, ray_blank: bool = False, goals=None) -> int:
    import mujoco
    import numpy as np
    import onnxruntime as ort

    deploy, onnx_path = _load(bundle)
    from . import sim_hierarchy
    lower_path = sim_hierarchy.load(bundle, deploy)
    hier = deploy['hierarchy'] if lower_path is not None else None
    if hier is not None and not goals and headless_steps > 0:
        raise ValueError('sim: a Navigation policy needs a goal; pass --goal')
    model_path = _resolve_model(deploy, model_arg)
    if deploy.get('policy_interface') is not None:
        if not model_source:
            raise ValueError('policy_model_source_unverified: current source package and IRA execution evidence are required')
        from .review_model import verify_materialized
        verified_path, measured, current_ira = verify_materialized(model_source, deploy['model_provenance'])
        if verified_path.resolve() != model_path.resolve() or measured != deploy['policy_interface']['actor']['model']:
            raise ValueError('policy_model_source_mismatch: player model does not match the verified source entry')
        joint_names = {row['address']:row['name'] for row in current_ira['joints']}

    roles = deploy["joint_sdk_names"]
    n = len(roles)
    dq = np.asarray(deploy["default_joint_pos"], float)
    kp = np.asarray(deploy["mujoco_pd_gains"], float)
    kd = np.asarray(deploy["mujoco_pd_damping"], float)
    eff = np.asarray(deploy.get("effort_limit") or [40.0] * n, float)
    # Joint speed ceiling the policy actually trained against (IsaacLab
    # ImplicitActuator -> PhysX clamps it). MuJoCo has no equivalent, so it is
    # realized here as the desktop PDController's torque-speed envelope. None =
    # a pre-2026-07-20 bundle that predates the field; the rollout then runs
    # unclamped exactly as before, but says so instead of pretending.
    _vl = deploy.get("velocity_limit")
    vlim = np.asarray(_vl, float) if _vl else None
    _se = deploy.get("saturation_effort")
    sat = np.asarray(_se, float) if _se else eff
    dec = deploy["decimation"]
    # one number, or one per joint in action order (a per-joint action scale, choreography_design.md §8.11 A3)
    ascale = np.asarray(deploy['action_scale'], float) if deploy.get('policy_interface') is not None else np.asarray(
        deploy.get("action_scale") or 0.25, float)
    terms = deploy["obs_terms"]
    obs_dim = int(deploy["obs_dim"])
    # What each action column commands: a joint angle, or (a wheel) a joint speed. Absent = every column an angle.
    kinds = deploy.get("action_target_kind") or ["position"] * n
    if len(kinds) != n or any(kind not in ("position", "velocity") for kind in kinds):
        raise ValueError('sim: invalid action target kinds')
    if (deploy.get("action_type") or "joint_position") != ("joint_target" if "velocity" in kinds else "joint_position"):
        raise ValueError('sim: the action type disagrees with its target kinds')
    vel = np.asarray([kind == "velocity" for kind in kinds], dtype=bool)
    if vel.any() and (np.any(dq[vel] != 0) or np.ndim(ascale) != 1):
        raise ValueError('sim: a velocity column needs a zero offset and its own scale')

    def term_columns(term):
        """The action columns a joint row covers: the ones it names, else all of them."""
        covered = term.get("joints")
        if covered is None:
            return slice(None)
        return np.asarray([roles.index(address) for address in covered], dtype=int)
    if vlim is None:
        print("[sim-review] NOTE: bundle carries no velocity_limit — replaying "
              "WITHOUT the trained joint-speed ceiling. Re-export to restore "
              "training fidelity (joints can run several times faster here "
              "than PhysX ever allowed).", file=sys.stderr)

    # Rows come from replay_buildable.json (the page reads the same file); a row it does not list is refused by
    # name on every path, never zero-filled. The terrain behind height_scan and the rays is the scene the canvas
    # hands over; the LiDAR rigs, the CNN images and the obstacle pool come from the bundle's recorded env.yaml.
    images = _recorded_image_inputs(bundle, deploy)
    review_rows = terms
    if hier is not None:
        # the chain fills the goal, time, command, last-action and gait rows; the lower's own rows are the robot's
        up_fill, low_fill = sim_hierarchy.chain_rows(hier)
        review_rows = ([t for t in terms if t['name'] not in up_fill]
                       + [t for t in hier['lower']['obs_terms'] if t['name'] not in low_fill])
    refuse_unbuildable(review_rows, {'terrain'} if scene_instance else set(), images=images)
    terrain = scanner = inst = None
    rigs, obstacles = {}, None
    sim_model_path = model_path
    # A policy trained in an authored scene replays in the world its bundle carries (scene_world.xml, S4); the scene
    # the canvas hands over must be that same version, or the review is refused by name.
    trained, trained_world = _training_scene(bundle)
    if trained is not None and not scene_instance:
        from . import review_terrain
        sim_model_path = model_path.with_name(model_path.stem + '.review_scene.xml')
        review_terrain.compose_model(model_path, None, sim_model_path, world=review_terrain.projection_parts(trained_world))
    if scene_instance:
        from . import review_terrain
        inst = review_terrain.load_instance(scene_instance)
        if trained is not None and (inst.get('mjcf') or {}).get('digest') != trained['world_digest']:
            raise ValueError('review_scene_mismatch: this policy trained in another version of this scene; '
                             'select the scene it trained in')
        scan_term = next((t for t in terms if t.get('name') == 'height_scan'), None)
        need_rays = bool(images) or any(str(t.get('name') or '').startswith('ray__') for t in terms)
        recorded = review_terrain.load_recorded_env(_recorded_env(bundle)) if scan_term is not None or need_rays else None
        extra_xml = ''
        if need_rays:
            from . import obstacle_pool, ray_scanner
            rigs = ray_scanner.parse_recorded_rays(recorded, terms, images, _recorded_sensors(bundle, deploy))
            obstacles = obstacle_pool.parse_recorded_obstacles(recorded)
            extra_xml = obstacle_pool.obstacle_worldbody_xml(obstacles) if obstacles else ''
        sim_model_path = model_path.with_name(model_path.stem + '.review_scene.xml')
        review_terrain.compose_model(model_path, inst, sim_model_path, extra_xml,
                                     world=review_terrain.projection_parts(trained_world) if trained else None)
        terrain = review_terrain.TerrainSampler(inst)
        if scan_term is not None:
            cfg = review_terrain.parse_height_scanner(recorded, scan_term)
            scanner = review_terrain.HeightScanner(terrain, cfg)

    # An authored scene starts the robot on its first spawn sample and its free bodies at their poses (js canvas reset).
    authored = trained or ((inst or {}).get('mjcf') and {'spawn': inst['spawn'], 'entities': inst['mjcf']['entities']})
    authored_rows = authored['spawn']['rows'] if authored else None
    authored_entities = authored['entities'] if authored else []

    m = mujoco.MjModel.from_xml_path(str(sim_model_path))
    _configure_timing(m, deploy)
    neutralize_mjcf_passive_dissipation(m, str(model_path))
    d = mujoco.MjData(m)
    # Every array below is in POLICY order, and each one reaches the model
    # through its own resolved slot. There is no permutation left to get wrong.
    phys = _physical_names(deploy, roles, joint_names)
    qa, va, ca, jids = _slots(m, phys, roles)
    if deploy.get('policy_interface') is not None:
        from .remote_payload.application.physics.mjcf_pd_prep import prepare_explicit_torque_actuators
        from .remote_payload.application.training.observation_semantics import semantic_for_observation
        from .remote_payload.application.training.policy_interface_consumer import _equal
        _native_control(current_ira, roles, ca, m.nu)
        _ira_rows = {row['address']: row for row in current_ira['joints']}
        _equal([_ira_rows[address].get('drive', 'position') for address in roles], list(kinds), 'player.action.target_kind')
        prepare_explicit_torque_actuators(m, ca, eff)
        kp, kd, nominal_qpos = _native_pd(m, model_path, deploy, current_ira, phys, qa)
        units = ['m' if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_SLIDE) else 'rad' for j in jids]
        for term in terms:
            if term.get('source') != 'constant':
                # A LiDAR row is declared against its recorded rig (ray_sensor_emit.semantic), not the standard table.
                _cols = term_columns(term)
                semantics = (ray_scanner.semantic(rigs[term['name']]) if term['name'] in rigs else
                             semantic_for_observation(term['name'], joint_units=list(np.asarray(units, dtype=object)[_cols]),
                                                      joint_names=list(np.asarray(phys, dtype=object)[_cols])))
                for key in ('source', 'frame', 'unit', 'encoding', 'params'):
                    actual, expected = term.get(key), semantics.get(key)
                    if key == 'params':
                        actual = {} if actual is None else actual
                        expected = {} if expected is None else expected
                    _equal(actual, expected, 'player.' + term['name'] + '.' + key)
    jr = m.jnt_range[jids]

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    if deploy.get('policy_interface') is not None:
        _equal(sess.get_inputs()[0].shape[-1], obs_dim, 'player.ONNX.observation_dim')
        _equal(sess.get_outputs()[0].shape[-1], n, 'player.ONNX.action_dim')
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    # Recurrent policies (GRU/LSTM). The exporter emits (obs, h_in[, c_in]) ->
    # (action, h_out[, c_out]) with state shaped (num_layers, batch,
    # hidden_size) — batch on AXIS 1 — and deploy.json carries
    # {rnn_type, hidden_size, num_layers, reset}. All three humanoid factory
    # templates are gru/64/1, so this is the difference between "humanoids can
    # be reviewed locally" and "they cannot".
    #
    # The ONNX and the contract are checked against EACH OTHER: a policy with
    # state ports and a contract without them is precisely the shape a dropped
    # deploy.json field takes, and feeding one input to a two-input graph fails
    # inside the step loop where the message is useless.
    #
    # A CNN policy's LiDAR images (deploy_contract.image_inputs) are ONNX inputs after `obs`, fed by name; only the
    # inputs left after those are recurrent state ports.
    rec = deploy.get("recurrent") or None
    onnx_ins = {i.name: i for i in sess.get_inputs()[1:]}
    absent = [img['input'] for img in images if img['input'] not in onnx_ins]
    if absent:
        raise ValueError('sim: the bundle records LiDAR image input(s) %s that its policy.onnx does not take; '
                         're-export this bundle' % ', '.join(absent))
    for img in images:
        dims = list(onnx_ins[img['input']].shape or [])[-3:]
        if len(dims) == 3 and all(isinstance(v, int) for v in dims) and dims != list(img['shape']):
            raise ValueError('sim: LiDAR image %s is %s in policy.onnx but %s in the bundle; re-export this bundle'
                             % (img['input'], dims, img['shape']))
    rec_ins = [nm for nm in onnx_ins if nm not in {img['input'] for img in images}]
    rec_outs = [o.name for o in sess.get_outputs()[1:]]
    unrecorded = [nm for nm in rec_ins if nm.startswith('ray__')]
    if unrecorded and not rec:
        raise ValueError('sim: this policy reads LiDAR image input(s) %s that its bundle does not record '
                         '(deploy_contract.image_inputs); re-export this bundle' % ', '.join(unrecorded))
    if bool(rec_ins or rec_outs) != bool(rec):
        raise SystemExit(
            "policy/contract mismatch: ONNX state ports {} vs deploy.json recurrent block {}. "
            "Re-export the bundle with a helper that carries the recurrent contract.".format(
                rec_ins or "none", "present" if rec else "absent"))
    if len(rec_ins) != len(rec_outs):
        raise SystemExit(
            "recurrent policy has {} state input(s) but {} state output(s); the hidden "
            "state cannot be threaded.".format(len(rec_ins), len(rec_outs)))
    rec_shape = None
    if rec:
        rec_shape = (max(1, int(rec.get("num_layers") or 1)), 1, int(rec.get("hidden_size") or 0))
        if not rec_shape[2]:
            raise SystemExit('deploy.json "recurrent" block has no usable hidden_size.')
    rec_state = {}

    def rec_reset():
        for nm in rec_ins:
            rec_state[nm] = np.zeros(rec_shape, dtype=np.float32)

    rec_reset()

    cmd = np.array([0.0, 0.0, 0.0])
    last_a = np.zeros(n, dtype=np.float32)

    def proj_gravity():
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, d.qpos[3:7])
        return R.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])

    def nav_proprio():
        """task_navigate.proprio without noise or delay: base velocity (world qvel turned into the base frame), the
        free joint's angular velocity (already in the base frame) and projected gravity."""
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, d.qpos[3:7])
        return np.concatenate([R.reshape(3, 3).T @ d.qvel[0:3], d.qvel[3:6], proj_gravity()])

    # Each row's raw frame goes through obs_history.TermPost: clip, scale, then the CircularBuffer history, the
    # Isaac Lab ObservationManager order (the page runs the same steps in js/sim/obs_history.mjs). Every path, the
    # legacy one included, so a bundle replays the same here as in the page and in training.
    posts = [TermPost(t) for t in terms]
    if sum(p.width for p in posts) != obs_dim:
        raise ValueError('sim: the observation rows (dim x history) disagree with obs_dim; re-export this bundle')
    img_posts = [TermPost({'name': img['input'], 'dim': img['shape'][0] * img['shape'][1] * img['shape'][2],
                           'clip': img.get('clip'), 'scale': img.get('scale')}) for img in images]
    scan_body = -1
    if scanner is not None and scanner.cfg['body_name']:
        scan_body = _model_body(m, scanner.cfg['body_name'], body_names, 'Height scanner')

    # LiDAR (canvas simPerception): rays pass through the robot, and through obstacles a rig does not target.
    scanners, pool, blank = {}, None, [bool(ray_blank)]
    if rigs:
        import random
        root = next((int(m.jnt_bodyid[j]) for j in range(m.njnt) if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)), -1)
        if root < 0:
            raise ValueError('sim: LiDAR replay requires a floating robot base.')
        robot_bodies = [b for b in range(1, m.nbody) if int(m.body_rootid[b]) == int(m.body_rootid[root])]
        obstacle_bodies = [b for b in range(1, m.nbody) if b not in robot_bodies and int(m.body_mocapid[b]) >= 0]
        # The scene's free bodies are targets only when the rig recorded them (training casts at them since L5).
        entity_bodies = [b for b in (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, e['body']) for e in authored_entities)
                         if b >= 0]
        for index, (key, rig) in enumerate(rigs.items()):
            scanners[key] = ray_scanner.RayScanner(
                m, d, rig, _model_body(m, rig['body_name'], body_names, 'LiDAR'),
                robot_bodies + ([] if rig['targets_obstacles'] else obstacle_bodies)
                + ([] if rig['targets_entities'] else entity_bodies),
                seed=index + 1)
        if obstacles:
            # A sampled layout with the training rule, drawn from its own stream as the page does (LDR-D7).
            pool = obstacle_pool.ObstaclePool(m, d, obstacles, random.Random().random)

    def ray_sample(key):
        q = d.qpos
        yaw = math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] * q[5] + q[6] * q[6]))
        return scanners[key].sample([float(q[0]), float(q[1]), float(q[2])], yaw, blank=blank[0])[0]

    def raw_frame(t):
        name = t["name"]
        constant = constant_observation(t)
        if constant is not None:
            return constant
        if name == "base_ang_vel":
            return d.qvel[3:6]
        if name == "projected_gravity":
            return proj_gravity()
        if name == "task_nav_proprio":
            return nav_proprio()
        if name == "velocity_command":
            return cmd[list((t.get("params") or {}).get("channels") or [0, 1, 2])]
        if name == "joint_pos":
            columns = term_columns(t)
            return d.qpos[qa[columns]] - dq[columns]
        if name == "joint_vel":
            return d.qvel[va[term_columns(t)]]
        if name == "last_action":
            return last_a
        if name == "height_scan":
            if scan_body < 0:
                return scanner.sample(d.qpos[0:3], d.qpos[3:7])
            # The body pose the last physics step left, as the page reads data.xpos (no extra kinematics pass).
            return scanner.sample(d.xpos[scan_body], d.xquat[scan_body])
        if name.startswith("ray__"):
            return ray_sample(name)
        raise ValueError('sim: this local review cannot rebuild the policy observation ' + str(name))

    def build_obs():
        o = np.zeros(obs_dim, dtype=np.float32)
        k = 0
        for t, post in zip(terms, posts):
            v = post.step(raw_frame(t))
            if not np.isfinite(v).all():
                raise ValueError('sim: non-finite observation ' + str(t["name"]))
            o[k:k + post.width] = v
            k += post.width
        return o

    def build_images():
        """canvas buildImages: each CNN input is its rig's frame, clipped and scaled, shaped [1, C, H, W]."""
        out = {}
        for img, post in zip(images, img_posts):
            v = post.step(ray_sample(img['input']))
            if not np.isfinite(v).all():
                raise ValueError('sim: non-finite observation ' + img['input'])
            out[img['input']] = v.reshape([1] + list(img['shape'])).astype(np.float32)
        return out

    world_shift = [0.0, 0.0]

    def wrap_periodic():
        (sx, sy), moved = review_terrain.rebase(inst, float(d.qpos[0]), float(d.qpos[1]))
        if not moved:
            return
        world_shift[0] += sx
        world_shift[1] += sy
        for j in range(m.njnt):
            if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                a = int(m.jnt_qposadr[j])
                d.qpos[a] -= sx
                d.qpos[a + 1] -= sy
        for i in range(m.nmocap):
            d.mocap_pos[i, 0] -= sx
            d.mocap_pos[i, 1] -= sy
        if pool is not None:
            pool.shift(sx, sy)
        mujoco.mj_forward(m, d)

    periodic = terrain is not None and terrain.mode == 'periodic'

    def control_and_step():
        nonlocal last_a
        if chain is not None:
            chain.control_period(physics)
            if pool is not None:
                pool.cross(1.0 / deploy["control_frequency_hz"])
            return
        obs = build_obs()
        feeds = {in_name: obs[None]}
        feeds.update(build_images())
        feeds.update(rec_state)
        outs = sess.run([out_name] + rec_outs, feeds)
        a = outs[0][0]
        if deploy.get('policy_interface') is not None and not all(np.isfinite(value).all() for value in outs):
            raise ValueError('policy_inference_nonfinite')
        # Roll the hidden state forward only after a successful run; outputs
        # pair with inputs positionally, in the order the exporter declares.
        for i, nm in enumerate(rec_ins):
            rec_state[nm] = outs[1 + i]
        last_a = a.astype(np.float32)
        physics(a, dec)
        # The page moves crossing obstacles once per control step, after its last sub-step.
        if pool is not None:
            pool.cross(1.0 / deploy["control_frequency_hz"])

    def physics(a, steps):
        target_pol = (0 if deploy.get('policy_interface') is not None and not deploy['action_offset_default'] else dq) + a * ascale
        if deploy.get('policy_interface') is not None and deploy.get('action_clip') is not None:
            clip = np.asarray(deploy['action_clip'])
            target_pol = np.clip(target_pol, clip[:, 0], clip[:, 1])
        if vel.any() and vlim is not None:
            # A speed command is held inside the joint's speed limit, as the training action term holds it.
            target_pol = np.where(vel, np.clip(target_pol, -vlim, vlim), target_pol)
        for _ in range(steps):
            tgt = np.where(vel, target_pol, np.clip(target_pol, jr[:, 0], jr[:, 1]))
            # Position column: PD on the angle. Velocity column: damping on the speed error, no angle term.
            tau = np.where(vel, kd * (tgt - d.qvel[va]), kp * (tgt - d.qpos[qa]) - kd * d.qvel[va])
            if vlim is not None:
                # DCMotor torque-speed envelope (desktop PDController): the
                # available torque falls linearly to zero as a joint nears its
                # trained speed ceiling. This is how MuJoCo realizes the joint
                # velocity limit PhysX enforces natively during training —
                # without it the legs extend ballistically (measured 94 rad/s
                # against a 15.7 rad/s trained ceiling) and the robot dies at
                # spawn while the same policy is stable in PhysX.
                avail = sat * np.maximum(
                    0.0, 1.0 - np.abs(d.qvel[va]) / np.maximum(vlim, 1e-9))
                # The velocity drive trained with its effort limit alone.
                avail = np.where(vel, eff, avail)
                tau = np.clip(tau, -avail, avail)
            tau = np.clip(tau, -eff, eff)
            d.ctrl[ca] = tau
            mujoco.mj_step(m, d)
            if deploy.get('policy_interface') is not None and (not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all()):
                raise ValueError('policy_simulation_nonfinite')
            if periodic:
                wrap_periodic()

    def base_state():
        """The base in world metres: a periodic rebase moved qpos by whole periods, ``world_shift`` adds them back so
        a goal keeps its place (the page's worldOffset; training's _unitport_rebase_hooks move the goals instead)."""
        q = d.qpos
        yaw = math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] * q[5] + q[6] * q[6]))
        return {"xy": (float(q[0]) + world_shift[0], float(q[1]) + world_shift[1]), "yaw": yaw,
                "vel": (float(d.qvel[0]), float(d.qvel[1]))}

    chain = None
    if hier is not None:
        lower_sess = ort.InferenceSession(str(lower_path), providers=["CPUExecutionProvider"])
        chain = sim_hierarchy.Chain(hier, terms, sess, lower_sess, raw_frame, base_state)

    def spawn():
        nonlocal last_a
        world_shift[0] = world_shift[1] = 0.0
        if m.nkey:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        else:
            mujoco.mj_resetData(m, d)
        if deploy.get('policy_interface') is not None:
            d.qpos[:] = nominal_qpos
        if authored_rows:
            review_terrain.start_pose(d.qpos, authored_rows)
            review_terrain.place_entities(mujoco, m, d, authored_entities)
        elif terrain is not None:
            d.qpos[0:3] += np.asarray(inst['origin'], dtype=float)
        mujoco.mj_forward(m, d)
        for sc in scanners.values():
            sc.reset()
        if pool is not None:
            q = d.qpos
            yaw = math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] * q[5] + q[6] * q[6]))
            ground = terrain.sample(float(q[0]), float(q[1]), 50)
            pool.place([float(q[0]), float(q[1])], yaw, 0.0 if ground is None else ground)
            mujoco.mj_forward(m, d)
        # deploy.json's recurrent.reset is 'episode', and Isaac Lab clears each term's history on reset.
        rec_reset()
        last_a = np.zeros(n, dtype=np.float32)
        for post in posts + img_posts:
            post.reset()
        if chain is not None:
            chain.reset()

    spawn()
    if chain is not None and goals:
        chain.goal.set_goals(goals, base_state()["xy"])

    return Rollout(m=m, d=d, step=control_and_step, spawn=spawn, chain=chain, deploy=deploy, model_path=model_path,
                   cmd=cmd, blank=blank, ca=ca, base_state=base_state, obs_dim=obs_dim, n_actions=n)


class Rollout:
    """One built policy rollout: the model, its data, and ``step()`` (one control period: obs, ONNX, PD, physics).
    ``run()`` (viewer, headless, stream) and the platform render job drive this same object."""

    def __init__(self, *, m, d, step, spawn, chain, deploy, model_path, cmd, blank, ca, base_state, obs_dim, n_actions):
        self.m, self.d, self.step, self.spawn, self.chain = m, d, step, spawn, chain
        self.deploy, self.model_path, self.cmd, self.blank = deploy, model_path, cmd, blank
        self.ca, self.base_state, self.obs_dim, self.n_actions = ca, base_state, obs_dim, n_actions


def run(bundle: Path, model_arg: str, scene: str, headless_steps: int,
        stream_connect: str = "", joint_names=None, model_source: str = "", scene_instance: str = "",
        body_names=None, ray_blank: bool = False, goals=None) -> int:
    import mujoco
    import numpy as np

    r = build(bundle, model_arg, scene, headless_steps, stream_connect, joint_names, model_source, scene_instance,
              body_names, ray_blank, goals)
    m, d, deploy, chain, model_path = r.m, r.d, r.deploy, r.chain, r.model_path
    control_and_step, spawn, cmd, blank, ca = r.step, r.spawn, r.cmd, r.blank, r.ca
    n, obs_dim, dec = r.n_actions, r.obs_dim, deploy["decimation"]

    if headless_steps > 0:
        if deploy.get('policy_interface') is not None:
            print(f'[sim-review] ABI drives={len(ca)} native_actuators={m.nu} obs={obs_dim} action={n}')
        zmin = 9.0
        for _ in range(headless_steps):
            control_and_step()
            zmin = min(zmin, float(d.qpos[2]))
        z = float(d.qpos[2])
        print(
            f"[sim-review] headless {headless_steps} control steps: base_z end={z:.3f} "
            f"min={zmin:.3f} x={float(d.qpos[0]):.2f} -> "
            + (f"goal {chain.state()['index'] + 1}/{chain.state()['count']} "
               f"{'arrived' if chain.state()['arrived'] else 'not arrived'} -> " if chain is not None else "")
            + ("UPRIGHT" if z > 0.2 else "FELL (sim2sim gap)")
        )
        return 0

    if stream_connect:
        # Third mode, alongside headless self-check and the local viewer. It
        # drives the SAME control_and_step() — obs assembly, PD, permutation and
        # the ONNX call are untouched, which is what keeps the bridged tier
        # byte-for-byte aligned with the in-page player (and is verified by
        # _dev_tools/sim_golden/sim_review_equivalence.py, not merely asserted).
        return _stream_serve(stream_connect, m, d, control_and_step, cmd, spawn,
                             deploy, model_path, set_blank=lambda on: blank.__setitem__(0, bool(on)),
                             on_message=chain.on_message if chain is not None else None,
                             extra=chain.state if chain is not None else None)

    # interactive viewer on the local display
    try:
        import mujoco.viewer as viewer
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"mujoco.viewer unavailable ({exc}); rerun with --headless-steps to self-check")
    print(f"[sim-review] launching MuJoCo viewer for {bundle.name} (scene={scene}). Close the window to stop.")
    with viewer.launch_passive(m, d) as v:
        import time

        while v.is_running():
            control_and_step()
            v.sync()
            time.sleep(m.opt.timestep * dec)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="unitport-sim-review", description="Local MuJoCo policy review (S3).")
    ap.add_argument("--bundle", required=True, help="exported policy bundle dir (policy.onnx + deploy.json)")
    ap.add_argument("--model", default="", help="robot MJCF path (default: bundled slim model by sku)")
    ap.add_argument('--model-source', default='', help='helper-materialized current source verification receipt')
    ap.add_argument("--scene", default="flat_ground", help="review scene id")
    ap.add_argument("--scene-instance", default="",
                    help="the training scene instance (unitport.scene_instance/v1 JSON) the canvas resolved; "
                         "composed into the model and read by height_scan")
    ap.add_argument("--body-names", default="",
                    help="JSON object mapping each recorded training body (a sensor's mount) to this robot's own "
                         "body name in the model. The canvas sends this; without it a body must keep its name.")
    ap.add_argument("--ray-blank", action="store_true",
                    help="every LiDAR ray reads as a miss (the masked comparison)")
    ap.add_argument("--headless-steps", type=int, default=0, help="run N control steps with NO window (self-check)")
    ap.add_argument("--stream-connect", default="",
                    help="127.0.0.1:PORT — dial back to the helper and stream state (bridged tier)")
    ap.add_argument("--goal", default="",
                    help="a Navigation bundle's goals: JSON list of {x, y, yaw} in world metres / rad (a path's "
                         "waypoints, or the queue a Point policy is handed one by one)")
    ap.add_argument("--joint-names", default="",
                    help="JSON object mapping each policy role (deploy.json joint_sdk_names) to this "
                         "robot's own joint name in the model. The canvas sends this; supply it by "
                         "hand when the policy's role names are not the model's joint names.")
    args = ap.parse_args(argv)
    bundle = Path(args.bundle)
    if not (bundle / "deploy.json").exists():
        print(f"[sim-review] no deploy.json in {bundle} — export the policy (S1) first", file=sys.stderr)
        return 2
    supplied = None
    if args.joint_names:
        try:
            supplied = json.loads(args.joint_names)
        except ValueError as exc:
            print(f"[sim-review] --joint-names is not JSON: {exc}", file=sys.stderr)
            return 2
        if (not isinstance(supplied, dict)
                or not all(isinstance(k, str) and isinstance(v, str) and k and v
                           for k, v in supplied.items())):
            print("[sim-review] --joint-names must be a JSON object of role -> joint name",
                  file=sys.stderr)
            return 2
    bodies = None
    if args.body_names:
        try:
            bodies = json.loads(args.body_names)
        except ValueError as exc:
            print(f"[sim-review] --body-names is not JSON: {exc}", file=sys.stderr)
            return 2
        if (not isinstance(bodies, dict)
                or not all(isinstance(k, str) and isinstance(v, str) and k and v for k, v in bodies.items())):
            print("[sim-review] --body-names must be a JSON object of recorded body -> model body", file=sys.stderr)
            return 2
    if args.scene_instance and not Path(args.scene_instance).is_file():
        print(f"[sim-review] --scene-instance {args.scene_instance!r} is not a file", file=sys.stderr)
        return 2
    goals = None
    if args.goal:
        try:
            goals = json.loads(args.goal)
        except ValueError as exc:
            print(f"[sim-review] --goal is not JSON: {exc}", file=sys.stderr)
            return 2
        if not isinstance(goals, list) or not all(isinstance(g, dict) and {"x", "y"} <= set(g) for g in goals):
            print("[sim-review] --goal must be a JSON list of objects with x and y", file=sys.stderr)
            return 2
    return run(bundle, args.model, args.scene, args.headless_steps, args.stream_connect, supplied, args.model_source,
               args.scene_instance, bodies, args.ray_blank, goals)


if __name__ == "__main__":
    raise SystemExit(main())
