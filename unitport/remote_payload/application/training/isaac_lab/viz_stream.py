# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0

"""Watch a run while it trains: the TRAINING env's own state, on its way out.

WHAT THIS IS
One env's pose, sampled inside the training loop and printed to stdout as a
line marker. The browser renders it with the same three.js + MuJoCo stack it
already uses for policy playback, so "does the training match the simulator"
stops being a comparison between two renderers and becomes the same renderer
fed from two places. Nothing here renders anything, and nothing here needs a
display, a Kit app, or a camera. Contract: knowledges/training_stream_design.md.
What the run moves next to the robot (the obstacle pool, a scene's free entities)
rides in the same frame after the joints (TS-D22, ``_Bodies``); a Navigation run's goal, waypoints or moving
target ride after the bodies (``_Marks``, navigation_design.md §4.4 D5).

WHY stdout AND NOT A SOCKET
The trainer's container may be started with --network none
(knowledges/sandbox_design.md §8.2), so from inside it there is no route back
to the agent except stdout and the bind-mounted run directory. Both are used
here: live frames go out as [UnitPort][VIZ] lines, and checkpoint clips are
written to disk and ANNOUNCED with [UnitPort][VIZCLIP]. This is the same shape
[UnitPort][CMDMETRICS] already uses, and the agent routes both out of the log
path entirely.

WHY THE SAMPLE POINT IS ``step()`` AND NOT A TIMER
rsl_rl's OnPolicyRunner.learn() has no callback of any kind (verified on the
real stack, 2026-09-20: 79 lines, zero hooks), so there was never a per-iteration
seam to hang this on. That turned out to be the right answer anyway, for a
reason that has nothing to do with convenience:

    A VISUALISATION STREAM MUST NOT BE ABLE TO OUTLIVE THE TRAINING LOOP.

Both watchdogs in this system read "output arrived" as "it is alive" — the
agent's stall probe from any stdout line, and the control plane's idle/refund
machinery from any run frame, where the same timestamp is what billing is told
the run was last confirmed running. A sampler on a timer thread would keep
producing a moving robot after the loop had wedged: no stall diagnosis, no
provider-fault verdict, no refund, and a user watching an animation of a run
that is no longer training. Sampling from inside step() makes "the loop stopped"
and "the frames stopped" the same event, physically, rather than a rule someone
has to keep remembering. Do not move this onto a thread.

The one thread here is the CONTROL watcher, which only reads a file and flips a
bool — it emits nothing, so it cannot answer a liveness question on the
trainer's behalf. Same division, and the same shape, as ``_stop_control``.

QUATERNION ORDER
Isaac Lab 3.0 hands out root orientation as (x, y, z, w); Isaac Lab 2.3 as
(w, x, y, z). Every read goes through ``il_compat.quat_from_sim`` first, so what
this file holds is canonical (x, y, z, w) on both generations
(isaaclab_targets_design.md IT-D5). The wire format is wxyz —
declared in ``hello.root_convention`` and GUARANTEED by this file, never assumed
by the reader. The conversion is the [3, 0, 1, 2] roll, and a startup check
refuses to stream if the quaternion it read is not a unit quaternion, because a
silently wrong orientation renders as a robot that looks plausible and is wrong.
"""

from __future__ import annotations

import base64
import json
import os
import re
import struct
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from application.training.isaac_lab.viz_ground import (MAX_LINE_BYTES, RESEND_S,
                                                       GroundSource, GroundTrack)

VIZ_MARKER = "[UnitPort][VIZ] "
VIZ_CLIP_MARKER = "[UnitPort][VIZCLIP] "

#: Written by the agent whenever the set of watchers changes. Absent means "no
#: one is driving this", which is the normal case for a desktop or helper run
#: and is not an error — see ``_Control``.
VIZ_CONTROL_ENV = "UNITPORT_VIZ_FILE"

#: How often the control watcher looks. A second of latency between closing a
#: browser tab and the node going quiet is invisible; polling faster would buy
#: nothing and spend a syscall per iteration.
CONTROL_POLL_S = 1.0

#: `.upvz` container. A clip is a header plus fixed-width frames, so a reader
#: can seek; the frame count lives in the header because the file is written
#: once, whole, from memory (a clip is a few hundred KB).
UPVZ_MAGIC = b"UPVZ"
UPVZ_VERSION = 1

#: Floats per streamed body, after the robot's joints in every frame (TS-D22): position relative to the env
#: origin (3), orientation wxyz (4), active (1.0 / 0.0).
BODY_FLOATS = 8

#: Floats per goal mark, after the bodies in every frame (navigation_design.md §4.4 D5): position relative to the env
#: origin (x, y), state (0 unused, 1 ahead, 2 current, 3 reached) and yaw (a point's goal heading, a target's heading).
MARK_FLOATS = 4
MARK_KIND = {"point": "goal", "path": "waypoint", "moving": "target"}
#: The reset event that draws a Navigation goal: the env cfg's task item (scripts/events task_nav_goal) or the runtime.
NAV_RESET_FUNCS = ("task_nav_goal", "goal_reset")

_OBSTACLE_NAME = re.compile(r"^obstacle_(\d+)$")


class _Bodies:
    """What the run moves next to the robot: the obstacle pool's slots and a scene asset's free entities (TS-D22).

    DECLARED ONCE, POSED EVERY FRAME. ``decl`` rides in ``hello``; its order is the order of the body records
    appended to each frame. Geometry is not sent: an obstacle slot's shape is read here off the live cfg (the
    same spawn the trainer built), a scene entity is named by its body in the scene's MuJoCo projection, whose
    digest (``scene_world``) the viewer must match before it draws one.
    """

    def __init__(self, base) -> None:
        self.decl: List[Dict[str, Any]] = []
        self.scene_world: Optional[str] = None
        self._assets = []
        self._slots: List[Optional[int]] = []
        cfg_scene = base.cfg.scene
        found = []
        for name in dir(cfg_scene):
            m = _OBSTACLE_NAME.match(name)
            if m is not None and getattr(getattr(cfg_scene, name), "spawn", None) is not None:
                found.append((int(m.group(1)), name))
        for k, name in sorted(found):
            spawn = getattr(cfg_scene, name).spawn
            if getattr(spawn, "size", None) is not None:
                shape, half = "box", [float(v) / 2.0 for v in spawn.size]
            elif getattr(spawn, "radius", None) is not None and getattr(spawn, "height", None) is not None:
                r = float(spawn.radius)
                shape, half = "cylinder", [r, r, float(spawn.height) / 2.0]
            else:
                raise ValueError(f"obstacle slot {name} has a shape the live view cannot draw "
                                 f"({type(spawn).__name__})")
            self.decl.append({"kind": "obstacle", "name": name, "slot": k, "shape": shape,
                              "half": [round(v, 6) for v in half]})
            self._assets.append(base.scene[name])
            self._slots.append(k)
        scene = getattr(getattr(base.scene, "terrain", None), "unitport_scene", None)
        viz = scene.get("viz") if isinstance(scene, dict) else None
        if viz and viz.get("entities"):
            self.scene_world = viz.get("world_digest")
            for e in viz["entities"]:
                self.decl.append({"kind": "entity", "name": str(e["key"]), "label": str(e["name"]),
                                  "body": e.get("body")})
                self._assets.append(base.scene[e["key"]])
                self._slots.append(None)

    @classmethod
    def build(cls, base):
        """(bodies or None, why or None). A body that cannot be declared costs the bodies, never the robot."""
        try:
            bodies = cls(base)
        except Exception as exc:  # noqa: BLE001
            return None, "%s: %s" % (type(exc).__name__, exc)
        return (bodies if bodies.decl else None), None

    def read(self, base, i: int, origin, offset):
        """(n, 8) float32 for env ``i``: env-relative position, wxyz orientation, active."""
        import torch
        from application.training.isaac_lab import il_compat

        mask = getattr(base, "_up_obs_active", None)
        rows = []
        for asset, slot in zip(self._assets, self._slots):
            pose = il_compat.pose_from_sim(il_compat.t(asset.data.root_pose_w)[i])
            pos = pose[:3] - origin
            if offset is not None:
                pos = pos + offset
            if slot is None:
                on = pos.new_ones(1)
            elif mask is None:
                on = pos.new_zeros(1)   # the pool has not been placed yet: every slot is parked
            else:
                on = _as_torch(mask)[i, slot].to(pos.dtype).reshape(1)
            rows.append(torch.cat((pos, pose[3:7][[3, 0, 1, 2]], on)))
        return torch.stack(rows).to(torch.float32)

    def parked(self):
        """The frame records when a read fails: every body inactive, so the layout ``hello`` declared holds."""
        import torch
        out = torch.zeros(len(self.decl), BODY_FLOATS, dtype=torch.float32)
        out[:, 3] = 1.0
        return out


def _nav_spec(cfg):
    """The goal spec of a Navigation run, read off its goal event term (NAV_RESET_FUNCS); None otherwise."""
    events = getattr(cfg, "events", None)
    for name in dir(events) if events is not None else ():
        term = getattr(events, name, None)
        func = getattr(term, "func", None)
        label = func if isinstance(func, str) else str(getattr(func, "__name__", ""))
        if label.rsplit(":", 1)[-1].rsplit(".", 1)[-1] in NAV_RESET_FUNCS:
            spec = (getattr(term, "params", None) or {}).get("spec")
            if isinstance(spec, dict) and spec.get("subtype") in MARK_KIND:
                return spec
    return None


class _Marks:
    """A Navigation run's goal marks (navigation_design.md §4.4 D5): one point goal, a path's waypoint slots (its most
    waypoints) or one moving target. DECLARED ONCE in ``hello`` (``marks``, ``mark_spec``), placed every frame from
    task_navigate's own state, so the live view draws where this env is being sent."""

    def __init__(self, spec) -> None:
        sub = spec["subtype"]
        count = int(spec["waypoints"]["count"][1]) if sub == "path" else 1
        self.sub, self.heading = sub, bool(spec.get("heading"))
        self.decl = [{"kind": MARK_KIND[sub], "index": j} for j in range(count)]
        target = spec.get("target") or {}
        self.spec = {"subtype": sub, "reach_m": float(spec["reach_m"]), "heading": self.heading,
                     "follow_m": float(target["follow_m"]) if sub == "moving" else None}

    @classmethod
    def build(cls, base):
        """(marks or None, why or None). A mark that cannot be declared costs the marks, never the robot."""
        try:
            spec = _nav_spec(base.cfg)
            return (cls(spec) if spec is not None else None), None
        except Exception as exc:  # noqa: BLE001
            return None, "%s: %s" % (type(exc).__name__, exc)

    def read(self, base, i: int, origin, offset):
        """(n, 4) float32 for env ``i``; every slot unused until the first goal is drawn."""
        import math
        import torch
        out = torch.zeros(len(self.decl), MARK_FLOATS, dtype=torch.float32)
        s = getattr(base, "_up_nav", None)
        if s is None:
            return out
        shift = origin[:2].detach().cpu().double()
        if offset is not None:
            shift = shift - offset[:2].detach().cpu().double()
        wp = s.wp[i].detach().cpu().double()
        n, cur, arrived = int(s.wp_n[i]), int(s.wp_i[i]), bool(s.arrived[i])
        yaw = 0.0
        if self.sub == "point" and self.heading:
            yaw = float(s.goal_yaw[i])
        elif self.sub == "moving":
            v = s.tgt_vel[i]
            yaw = math.atan2(float(v[1]), float(v[0]))
        for j in range(min(n, len(self.decl))):
            state = 3.0 if j < cur or (j == cur and arrived) else 2.0 if j == cur else 1.0
            x, y = (wp[j] - shift).tolist()
            out[j] = torch.tensor([x, y, state, yaw], dtype=torch.float32)
        return out


#: What a viewer needs of each sensor in ``deploy_meta.sensor_specs`` to draw where it sits and what it scans (TS-D25).
SENSOR_KEYS = ("id", "kind", "pattern", "mount", "range", "alignment")
SENSOR_KINDS = ("lidar", "height_scanner")


def _sensor_decl(config_dir):
    """(sensors or None, why or None): the exteroceptive sensors this run trains with, for ``hello`` (TS-D25).

    The compiler's own record, ``deploy_meta.sensor_specs`` (env_cfg_compiler._deploy_sensor_specs), read from the
    run directory the compiled config sits in -- never re-derived here, never the canvas. A compile writes the key
    only when the run has a sensor, so its absence is an empty list. A file that cannot be read costs the sensors,
    never the stream: the viewer is told why.
    """
    if not config_dir:
        return None, "this trainer was not told where its compiled config is"
    path = Path(config_dir) / "deploy_meta.json"
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "this run has no deploy_meta.json beside its compiled config"
    except (OSError, ValueError) as exc:
        return None, f"deploy_meta.json could not be read: {type(exc).__name__}: {exc}"
    specs = meta.get("sensor_specs") if isinstance(meta, dict) else None
    if specs is None:
        return [], None
    if not isinstance(specs, list):
        return None, "deploy_meta.sensor_specs is not a list"
    return [{k: s[k] for k in SENSOR_KEYS if k in s} for s in specs
            if isinstance(s, dict) and s.get("kind") in SENSOR_KINDS], None


def _episode_decl(base):
    """(decl or None, why or None): the reward and termination term names this env reports (TS-D24)."""
    try:
        rm, tm = base.reward_manager, base.termination_manager
        if getattr(rm, "_step_reward", None) is None:
            return None, "this trainer does not keep each step's reward per term"
        for need in ("episode_length_buf", "reset_buf"):
            if getattr(base, need, None) is None:
                return None, "this trainer does not expose %s" % need
        return {"rewards": [str(n) for n in rm.active_terms], "terms": [str(n) for n in tm.active_terms]}, None
    except Exception as exc:  # noqa: BLE001 - lose the episode summary, keep the robot
        return None, "%s: %s" % (type(exc).__name__, exc)


class _Episode:
    """One env's episode as the training env scores it (TS-D24): reward per term, length, what ended it.

    UPDATED EVERY STEP, READ ONLY WHEN SENT. ``step()`` is a few device ops with no host sync; ``read()`` is one
    small copy. Isaac Lab resets inside ``step()``, so the reward and terminations of the step that ended an episode
    belong to that episode, while the pose of the same step is already the next episode's first: the step's reward
    is added BEFORE the reset is applied here. Tracking that starts mid-episode says so (``p``, partial).
    """

    def __init__(self, base, i: int, decl) -> None:
        import torch
        self._base, self._i = base, int(i)
        self._rm, self._tm = base.reward_manager, base.termination_manager
        self._terms = list(decl["terms"])
        dev = _as_torch(self._rm._step_reward).device
        nr = len(decl["rewards"])
        cur = _as_torch(base.episode_length_buf)[self._i].detach().long().clone().to(dev)
        self._acc = torch.zeros(nr, dtype=torch.float32, device=dev)
        self._start = cur.clone()
        self._prev = cur.clone()
        self._last_r = torch.zeros(nr, dtype=torch.float32, device=dev)
        self._last_f = torch.zeros(len(self._terms), dtype=torch.bool, device=dev)
        self._last_len = torch.zeros((), dtype=torch.long, device=dev)
        self._last_start = torch.zeros((), dtype=torch.long, device=dev)
        self._n = torch.zeros((), dtype=torch.long, device=dev)
        self._first = True

    def step(self) -> None:
        import torch
        b, i = self._base, self._i
        dev = self._acc.device
        acc = self._acc + _as_torch(self._rm._step_reward)[i].to(device=dev, dtype=torch.float32) * float(b.step_dt)
        done = _as_torch(b.reset_buf)[i].to(dev).bool()
        # The first step's reset ended an episode this tracker never saw: it clears, it is not reported.
        seen = torch.zeros_like(done) if self._first else done
        self._first = False
        if self._terms:
            flags = torch.stack([_as_torch(self._tm.get_term(n))[i].to(dev).bool() for n in self._terms])
            self._last_f = torch.where(seen, flags, self._last_f)
        self._last_r = torch.where(seen, acc, self._last_r)
        self._last_len = torch.where(seen, self._prev + 1, self._last_len)
        self._last_start = torch.where(seen, self._start, self._last_start)
        self._n = self._n + seen.long()
        self._acc = torch.where(done, torch.zeros_like(acc), acc)
        self._start = torch.where(done, torch.zeros_like(self._start), self._start)
        self._prev = _as_torch(b.episode_length_buf)[i].detach().long().to(dev).clone()

    def read(self) -> Dict[str, Any]:
        """The current episode so far and the last one that ended, rounded for the wire."""
        import torch
        nr, nt = self._acc.numel(), len(self._terms)
        flat = torch.cat((self._acc, self._last_r, self._last_f.float(),
                          torch.stack((self._prev, self._start, self._last_len, self._last_start, self._n)).float()))
        v = flat.detach().cpu().tolist()
        k = 2 * nr + nt
        prev, start, last_len, last_start, n = (int(round(x)) for x in v[k:k + 5])
        # Partial = tracking began after the episode's first rewarded step (length 1).
        out: Dict[str, Any] = {"len": prev, "r": [round(x, 4) for x in v[:nr]], "p": start > 1, "n": n}
        if n > 0:
            out["last"] = {"len": last_len, "r": [round(x, 4) for x in v[nr:2 * nr]], "p": last_start > 1,
                           "end": [self._terms[j] for j in range(nt) if v[2 * nr + j] >= 0.5]}
        return out


class _Segments:
    """A clip's episodes, cut where the followed env reset (TS-D24): frames [from, to), the length at the first
    frame (``len0``) and at the last (``len``), the reward inside the clip per term (``r``, in ``hello.episode``
    order), and the terms that ended it (``end``; None = the clip ended first). The tracker starts with the clip,
    so the first segment's reward counts from the clip's first frame."""

    def __init__(self, base, i: int, decl) -> None:
        self._ep = _Episode(base, i, decl)
        self.out: List[Dict[str, Any]] = []
        self._cur: Optional[Dict[str, Any]] = None
        self._n = 0

    def frame(self, index: int) -> None:
        self._ep.step()
        e = self._ep.read()
        if self._cur is None:
            self._n = e["n"]
            self._cur = {"from": index, "len0": e["len"]}
        elif e["n"] != self._n:
            last = e.get("last") or {}
            self._close(index, last.get("len", 0), last.get("r", []), last.get("end") or [])
            self._n = e["n"]
            self._cur = {"from": index, "len0": e["len"]}
        self._cur["len"], self._cur["r"] = e["len"], e["r"]

    def _close(self, to: int, length: int, r, end) -> None:
        c = self._cur
        if c is None:
            return
        self.out.append({"from": c["from"], "to": to, "len0": c["len0"], "len": int(length),
                         "r": [round(float(x), 4) for x in r], "end": end})
        self._cur = None

    def finish(self, frames: int) -> List[Dict[str, Any]]:
        c = self._cur
        if c is not None:
            self._close(frames, c.get("len", c["len0"]), c.get("r", []), None)
        return self.out


class _Control:
    """The subscriber latch, as a file plus a bool.

    A FILE AND NOT A MESSAGE for the same reason ``_stop_control`` uses one: the
    trainer has no inbound channel. The agent writes {"on": bool} and this reads
    it.

    THE DEFAULT IS THE ABSENCE OF THE PATH, NOT THE ABSENCE OF THE FILE.

      * No path configured -> ON. Nobody is driving this run (a desktop run, a
        helper run, the dev box), so there is nothing that could ever turn the
        stream on and refusing to start would mean it never ran at all.
      * A path configured -> OFF until told otherwise. A control plane exists,
        and it says "on" the moment somebody is actually watching.

    THIS USED TO DEFAULT ON IN BOTH CASES, and the cost of that was paid before
    anyone had opened a panel: a run dispatched with the feature enabled began
    streaming at 10 Hz immediately, and the subscriber lease could only take it
    away AFTER a viewer had arrived and left. So the one period guaranteed to
    have no viewer -- between dispatch and the first subscribe -- was the one
    period that always streamed.
    """

    def __init__(self, path: Optional[str]) -> None:
        self._path = path or None
        self._on = self._path is None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    @property
    def on(self) -> bool:
        return self._on

    def start(self) -> None:
        path = self._path
        if not path:
            return

        def _loop() -> None:
            while not self._stop.wait(CONTROL_POLL_S):
                try:
                    if not os.path.exists(path):
                        # The agent has not said anything yet. Do not invent a
                        # verdict from a missing file: the last thing it DID say
                        # stands.
                        continue
                    with open(path, "r", encoding="utf-8") as fh:
                        payload = json.load(fh)
                    self._on = bool(payload.get("on", True))
                except (OSError, ValueError):
                    # Half-written or unreadable. Keep the current state rather
                    # than guessing: guessing "off" would silently stop a stream
                    # the user is watching, and guessing "on" would bill them.
                    continue
                except Exception:  # noqa: BLE001 - never kill the run over this
                    continue

        self._thread = threading.Thread(
            target=_loop, name="unitport-viz-control", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()


class VizStepMixin:
    """The step() hook, written once for both training paths.

    ONE IMPLEMENTATION, TWO WRAPPERS. The PPO branch and the AMP branch build
    different env wrappers, and the stop-control check already had to be
    repeated across both. This exists so the sample point does not become the
    second thing spelled twice — a sampler that fires on one path and not the
    other is a feature that works right up until someone turns on AMP.

    AFTER super().step(), not before: the frame a viewer sees should be the
    state the action produced, not the state it was about to leave.
    """

    #: Set by the launcher once the producer exists (it needs the wrapper first,
    #: so the wrapper cannot be handed one at construction time). None means the
    #: feature is off, which is the overwhelmingly common case and must cost a
    #: single attribute read per step.
    unitport_viz = None

    def step(self, actions):  # type: ignore[override]
        out = super().step(actions)  # type: ignore[misc]
        viz = self.unitport_viz
        if viz is not None:
            viz.on_step()
        return out


def engine_label(env) -> str:
    """Which engine actually stepped this state, read off the live cfg.

    NOT from an argument and not from the canvas. The compiler picks the physics
    subclass -- NewtonCfg or PhysxCfg -- and writes it into the generated
    SimulationCfg (env_cfg_compiler.py, `physics=`), so the object in front of us
    is the only thing that knows what really ran. A label carried down from the
    request would say what was ASKED FOR, and those are the same right up until
    the moment it matters.

    Unknown is reported as unknown. A viewer showing the wrong engine name while
    comparing training against simulation is worse than one showing none.
    """
    try:
        sim_cfg = getattr(env.unwrapped.cfg, "sim", None)
        if sim_cfg is not None and not hasattr(sim_cfg, "physics"):
            # Isaac Lab 2.3: no `physics` field, PhysX is its only engine.
            from application.training.isaac_lab import il_compat
            return "isaac_lab/" + il_compat.backend_name(env.unwrapped)
        physics = getattr(sim_cfg, "physics", None)
        name = type(physics).__name__ if physics is not None else ""
    except Exception:  # noqa: BLE001
        return "isaac_lab/unknown"
    if "Newton" in name:
        return "isaac_lab/newton"
    if "Physx" in name or "PhysX" in name:
        return "isaac_lab/physx"
    return "isaac_lab/unknown"


def _as_torch(value):
    from application.training.amp.utils.torch_bridge import as_torch
    return as_torch(value)


class VizStream:
    """The producer. One per run; ``None`` when the feature is off."""

    #: The obstacle slots and scene entities streamed with the robot (TS-D22); None = the run moves none.
    _bodies: Optional[_Bodies] = None
    _bodies_broken = False
    #: A Navigation run's goal marks (D5); None = the run sends the robot nowhere in particular.
    _marks: Optional[_Marks] = None
    _marks_broken = False
    #: The reward / termination term names of the episode summary (TS-D24); None = this trainer cannot give one.
    _episode: Optional[Dict[str, Any]] = None
    _episode_broken = False
    _live_ep: Optional[_Episode] = None

    def __init__(self, *, env, robot_sku, engine, hz, env_index, log_dir,
                 clip_interval, clip_length, num_steps_per_env, note, config_dir="") -> None:
        self._note = note
        self._env = env
        self._env_index = int(env_index)
        self._log_dir = Path(log_dir)
        self._num_steps_per_env = max(1, int(num_steps_per_env))
        self._clip_interval = max(0, int(clip_interval))
        self._clip_length = max(0, int(clip_length))

        base = env.unwrapped
        robot = base.scene["robot"]
        self._robot = robot
        self._base = base

        joint_names = [str(n) for n in robot.joint_names]
        self._njoints = len(joint_names)

        physics_dt = float(base.cfg.sim.dt)
        decimation = int(base.cfg.decimation)
        control_dt = float(base.step_dt)

        # HOW OFTEN, IN STEPS — never in wall-clock. A wall-clock throttle would
        # keep firing while the loop was stalled inside one long step, which is
        # exactly the liveness lie this file exists to prevent.
        target_hz = float(hz) if hz else 10.0
        self._stride = max(1, int(round((1.0 / target_hz) / max(control_dt, 1e-9))))
        self._effective_hz = 1.0 / (self._stride * control_dt) if control_dt > 0 else target_hz

        self._control = _Control(os.environ.get(VIZ_CONTROL_ENV))
        self._control.start()

        self._step = 0
        self._seq = 0
        self._dropped = 0
        self._closed = False

        # Clip recording state (form B). One recording per Task item while a
        # multi-item run records, each following an env that trains that item.
        self._clip_iteration: Optional[int] = None
        self._recs: List[Dict[str, Any]] = []

        # The ground under this env (TS-D21): one map, a window per stream.
        self._rel = None
        self._origin = None
        self._was_on = False
        self._ground = None
        self._live_ground = GroundTrack()
        self._clip_ground = GroundTrack()
        self._clip_grounds: List[Dict[str, Any]] = []

        self._assert_quaternion_is_sane()
        self._bodies, bodies_why = _Bodies.build(base)
        self._marks, marks_why = _Marks.build(base)
        self._episode, episode_why = _episode_decl(base)
        sensors, sensors_why = _sensor_decl(config_dir)

        self._hello: Dict[str, Any] = {
            "kind": "hello",
            "run_id": os.environ.get("UNITPORT_RUN_ID", ""),
            "robot_sku": str(robot_sku or ""),
            "joint_names": joint_names,
            "root_convention": "pos3+quat_wxyz",
            "source_quat_order": "xyzw",
            "dt": physics_dt,
            "decimation": decimation,
            "control_frequency_hz": (1.0 / control_dt) if control_dt > 0 else None,
            "n_envs": int(base.num_envs),
            "env_index": self._env_index,
            "engine": str(engine or ""),
            "viz_hz": self._effective_hz,
            "stride_steps": self._stride,
            "iteration": 0,
            "ground": "stream",
            "bodies": list(self._bodies.decl) if self._bodies is not None else [],
            "body_floats": BODY_FLOATS,
            "marks": list(self._marks.decl) if self._marks is not None else [],
            "mark_floats": MARK_FLOATS,
        }
        if self._marks is not None:
            self._hello["mark_spec"] = self._marks.spec
        if marks_why:
            self._hello["marks_why"] = marks_why
        if self._episode is not None:
            self._hello["episode"] = self._episode
        if episode_why:
            self._hello["episode_why"] = episode_why
        if self._bodies is not None and self._bodies.scene_world:
            self._hello["scene_world"] = self._bodies.scene_world
        if bodies_why:
            self._hello["bodies_why"] = bodies_why
        if sensors is not None:
            self._hello["sensors"] = sensors
        if sensors_why:
            self._hello["sensors_why"] = sensors_why
        if len(VIZ_MARKER + json.dumps(self._hello, allow_nan=False)) > MAX_LINE_BYTES:
            # Never handed to the agent: an over-long line breaks its stdout pump. The robot still streams.
            self._bodies = None
            self._hello.pop("scene_world", None)
            self._hello.update(bodies=[], bodies_why="this run moves too many bodies to declare them in the stream")
        self._emit(self._hello)
        self._ground = GroundSource(base, note)

    # ── construction ───────────────────────────────────────────────────────
    @classmethod
    def create(cls, env, *, enabled, robot_sku, engine, hz, env_index, log_dir,
               clip_interval, clip_length, num_steps_per_env, note=print, config_dir=""):
        """Build one, or return None — and NEVER raise into the training loop.

        A visualisation that cannot start must cost the user nothing. The run
        goes on, the reason is printed once, and the browser is told the picture
        is unavailable rather than being shown an empty panel (TS-D6).
        """
        if not enabled:
            return None
        try:
            return cls(env=env, robot_sku=robot_sku, engine=engine, hz=hz,
                       env_index=env_index, log_dir=log_dir,
                       clip_interval=clip_interval, clip_length=clip_length,
                       num_steps_per_env=num_steps_per_env, note=note, config_dir=config_dir)
        except Exception as exc:  # noqa: BLE001
            note("[UnitPort][VIZ][OFF] training visualisation could not start "
                 f"and has been switched off for this run: {type(exc).__name__}: {exc}",
                 flush=True)
            return None

    def _assert_quaternion_is_sane(self) -> None:
        """Refuse to stream a quaternion we cannot vouch for.

        The [3, 0, 1, 2] roll below is only correct if what we read really is
        canonical (x, y, z, w) — ``il_compat.quat_from_sim`` guarantees that on
        both generations. Skip it on a (w, x, y, z) stack and the roll
        produces a perfectly unit quaternion pointing the wrong way — a robot
        that renders, looks plausible, and is wrong, which is the worst outcome
        available. A norm check cannot tell the two apart, so it is not claimed
        to: what it catches is the OTHER failure, a buffer that is not a
        quaternion at all (uninitialised, or the wrong field entirely).
        """
        q = _as_torch(self._robot.data.root_quat_w)[self._env_index]
        n = float((q * q).sum().item()) ** 0.5
        if not (0.9 < n < 1.1):
            raise ValueError(
                "robot.data.root_quat_w[%d] has norm %.4f, which is not a unit "
                "quaternion — refusing to stream an orientation that cannot be "
                "trusted rather than rendering a plausible-looking wrong pose"
                % (self._env_index, n))

    # ── the sample point ───────────────────────────────────────────────────
    def on_step(self) -> None:
        """Called from the env wrapper's ``step()``. Must stay cheap and must
        never raise: it runs inside the training loop, and an exception here
        would end a paid run over a picture."""
        if self._closed:
            return
        try:
            self._step += 1
            want_clip = self._clip_wants_this_step()
            self._track_live()
            if not want_clip and (self._step % self._stride) != 0:
                return
            if not want_clip and not self._control.on:
                # Nobody is watching. Count it so the next frame that DOES go
                # out can say how many were skipped; a consumer must never have
                # to infer a gap (SA-R1's rule, applied here).
                self._dropped += 1
                self._was_on = False
                return
            q = None
            if want_clip:
                for rec in self._recs:
                    rq, rel, origin = self._read_env(rec["env"])
                    rec["rel"], rec["origin"] = rel, origin
                    self._note_clip_ground(len(rec["frames"]), rec)
                    self._clip_episode(rec)
                    rec["frames"].append(rq)
                    if rec["env"] == self._env_index:
                        q, self._rel, self._origin = rq, rel, origin
                self._maybe_finish_clip()
            if (self._step % self._stride) == 0:
                if self._control.on:
                    if q is None:
                        q = self._read_qpos()
                    self._emit_ground()
                    self._emit_state(q)
                else:
                    self._was_on = False
        except Exception as exc:  # noqa: BLE001
            self._fail(f"{type(exc).__name__}: {exc}")

    # ── reading ────────────────────────────────────────────────────────────
    def _read_qpos(self) -> bytes:
        """root pos (env-relative) + root quat wxyz + joint angles, as f32.

        POSITION IS RELATIVE TO THIS ENV'S ORIGIN. Isaac Lab lays thousands of
        environments out on a grid in one world, so the absolute root position
        of env 4095 is hundreds of metres from the origin; the browser would
        render a robot far outside its own camera. Same subtraction the startup
        diagnostics already make (training_diagnostics.py:77-79).
        """
        q, self._rel, self._origin = self._read_env(self._env_index)
        return q

    def _read_env(self, i: int):
        """One env's frame bytes, plus its env-relative root and its origin."""
        import torch
        from application.training.isaac_lab import il_compat

        data = self._robot.data
        continuous_position = getattr(self._base, "unitport_unwrapped_root_position", None)
        root_pos = continuous_position() if continuous_position is not None else data.root_pos_w
        origin = _as_torch(self._base.scene.env_origins)[i]
        pos = _as_torch(root_pos)[i] - origin
        quat_xyzw = il_compat.quat_from_sim(_as_torch(data.root_quat_w)[i])
        quat_wxyz = quat_xyzw[[3, 0, 1, 2]]
        joints = _as_torch(data.joint_pos)[i]
        flat = torch.cat((pos, quat_wxyz, joints)).to(torch.float32)
        if self._bodies is not None:
            flat = torch.cat((flat, self._read_bodies(i, origin, flat.device).reshape(-1)))
        if self._marks is not None:
            flat = torch.cat((flat, self._read_marks(i, origin, flat.device).reshape(-1)))
        return (flat.detach().cpu().numpy().tobytes(), pos.detach().cpu().double().numpy(),
                origin.detach().cpu().double().numpy())

    def _read_bodies(self, i: int, origin, device):
        """The body records of env ``i`` (TS-D22), in the robot's frame of reference.

        A periodic terrain moves the robot AND everything placed around it back by the same shift, and the robot's
        streamed root adds the accumulated shift back; the bodies add the same ``unitport_world_offset``.
        A read that fails parks every body for the rest of the run and says so once: the robot keeps streaming.
        """
        if not self._bodies_broken:
            try:
                offset = getattr(self._base, "unitport_world_offset", None)
                offset = None if offset is None else _as_torch(offset)[i]
                return self._bodies.read(self._base, i, origin, offset).to(device)
            except Exception as exc:  # noqa: BLE001 - lose the bodies, keep the robot
                self._bodies_broken = True
                self._note("[unitport] the live view stopped drawing this run's obstacles and scene objects: "
                           "%s: %s. Training is unaffected." % (type(exc).__name__, exc), flush=True)
        return self._bodies.parked().to(device)

    def _read_marks(self, i: int, origin, device):
        """The goal marks of env ``i`` (D5), in the bodies' frame of reference; a failed read parks them once."""
        if not self._marks_broken:
            try:
                offset = getattr(self._base, "unitport_world_offset", None)
                offset = None if offset is None else _as_torch(offset)[i]
                return self._marks.read(self._base, i, origin, offset).to(device)
            except Exception as exc:  # noqa: BLE001 - lose the marks, keep the robot
                self._marks_broken = True
                self._note("[unitport] the live view stopped drawing this run's goal: %s: %s. Training is unaffected."
                           % (type(exc).__name__, exc), flush=True)
        import torch
        return torch.zeros(len(self._marks.decl), MARK_FLOATS, dtype=torch.float32, device=device)

    # ── live frames (form A) ───────────────────────────────────────────────
    def _emit_state(self, q: bytes) -> None:
        self._seq += 1
        frame = {
            "kind": "state",
            "seq": self._seq,
            "t": round(self._step * float(self._base.step_dt), 4),
            "iteration": self._iteration(),
            "q": base64.b64encode(q).decode("ascii"),
            "drop": self._dropped,
        }
        if self._live_ep is not None:
            try:
                frame["ep"] = self._live_ep.read()
            except Exception as exc:  # noqa: BLE001 - lose the episode summary, keep the robot
                self._episode_broke(exc)
        self._dropped = 0
        self._emit(frame)

    # ── the episode summary (TS-D24) ───────────────────────────────────────
    def _track_live(self) -> None:
        """Step the live episode every step someone watches; nobody watching drops it, so the next one starts fresh."""
        if self._episode is None or self._episode_broken or not self._control.on:
            self._live_ep = None
            return
        try:
            if self._live_ep is None:
                self._live_ep = _Episode(self._base, self._env_index, self._episode)
            self._live_ep.step()
        except Exception as exc:  # noqa: BLE001 - lose the episode summary, keep the robot
            self._episode_broke(exc)

    def _clip_episode(self, rec: Dict[str, Any]) -> None:
        if self._episode is None or self._episode_broken:
            return
        try:
            if "seg" not in rec:
                rec["seg"] = _Segments(self._base, rec["env"], self._episode)
            rec["seg"].frame(len(rec["frames"]))
        except Exception as exc:  # noqa: BLE001 - lose the episode summary, keep the clip
            self._episode_broke(exc)

    def _episode_broke(self, exc: Exception) -> None:
        self._episode_broken = True
        self._live_ep = None
        self._note("[unitport] the live view stopped reporting rewards, episode length and terminations: "
                   "%s: %s. Training is unaffected." % (type(exc).__name__, exc), flush=True)

    def _now(self) -> float:
        return round(self._step * float(self._base.step_dt), 4)

    def _emit_ground(self) -> None:
        """The live window, sent BEFORE the pose of the same step (TS-D21 ③).

        Cut anew when the env moved to another tile or walked off the window;
        the current one is resent when a viewer arrives after nobody watched,
        and every RESEND_S of sim time for viewers a relay instance forgot.
        """
        if self._ground is None or self._rel is None:
            return
        track, t = self._live_ground, self._now()
        if not self._was_on:
            track.failed = False
        try:
            frame = track.cut(self._ground, self._origin, self._rel, t)
        except Exception as exc:  # noqa: BLE001 - lose the ground, keep the robot
            self._ground_broke(exc)
            frame = {"kind": "ground", "ok": False, "t": t,
                     "why": "%s: %s" % (type(exc).__name__, exc)}
        if frame is None and track.frame is not None and (
                not self._was_on or t - (track.sent_t or 0.0) >= RESEND_S
                or t < (track.sent_t or 0.0)):
            frame = dict(track.frame, t=t)
        self._was_on = True
        if frame is None:
            return
        line = VIZ_MARKER + json.dumps(frame, allow_nan=False)
        if len(line) > MAX_LINE_BYTES:
            # Never handed to the agent: an over-long line breaks its stdout pump.
            frame = {"kind": "ground", "ok": False, "t": t,
                     "why": "the ground window is too large to send"}
            line = VIZ_MARKER + json.dumps(frame, allow_nan=False)
        track.sent_t = t
        self._note(line, flush=True)

    def _ground_broke(self, exc: Exception) -> None:
        self._ground = None
        self._note("[unitport] the live view stopped drawing this run's ground: "
                   "%s: %s. Training is unaffected." % (type(exc).__name__, exc), flush=True)

    def _note_clip_ground(self, index: int, rec: Optional[Dict[str, Any]] = None) -> None:
        """A clip carries its own grounds, keyed by frame index (TS-D21 ⑥).

        ``rec`` is one recording of a multi-item clip set; without it the single
        recording's fields on the stream itself are used.
        """
        rel = rec["rel"] if rec is not None else self._rel
        origin = rec["origin"] if rec is not None else self._origin
        if self._ground is None or rel is None:
            return
        if index == 0:
            if rec is not None:
                rec["track"] = GroundTrack()
                rec["grounds"] = []
            else:
                self._clip_ground.reset()
                self._clip_grounds = []
        track = rec["track"] if rec is not None else self._clip_ground
        grounds = rec["grounds"] if rec is not None else self._clip_grounds
        try:
            frame = track.cut(self._ground, origin, rel, index * float(self._base.step_dt))
        except Exception as exc:  # noqa: BLE001 - lose the ground, keep the clip
            self._ground_broke(exc)
            return
        if frame is not None:
            grounds.append(dict(frame, frame=index))

    def _iteration(self) -> int:
        """Which learning iteration this step belongs to.

        DERIVED, NOT REPORTED. rsl_rl offers no hook that could tell us, but it
        also does not need to: an iteration is exactly ``num_steps_per_env``
        environment steps, which is the same arithmetic the runner itself does.
        """
        return self._step // self._num_steps_per_env

    def _emit(self, frame: Dict[str, Any]) -> None:
        self._note(VIZ_MARKER + json.dumps(frame, allow_nan=False), flush=True)

    # ── checkpoint clips (form B) ──────────────────────────────────────────
    def _clip_wants_this_step(self) -> bool:
        if self._clip_interval <= 0 or self._clip_length <= 0:
            return False
        if self._recs:
            return True  # a clip is in progress; finish it before judging again
        it = self._iteration()
        if it == self._clip_iteration:
            return False  # already recorded this one
        if it == 0 or (it % self._clip_interval) != 0:
            return False
        self._clip_iteration = it
        self._recs = [{"env": env, "item": item, "frames": [], "track": GroundTrack(),
                       "grounds": [], "rel": None, "origin": None}
                      for env, item in self._clip_envs()]
        return True

    def _clip_envs(self):
        """Which envs this clip set follows: one per Task item, or env_index alone.

        A multi-item run (two or more items on the velocity command term) records
        one clip per item, each on an env that is training that item when the clip
        starts -- the episode owner where the term has one, else the commanded
        item. env_index keeps its item when it already trains one. An item no env
        is training right now gets no clip this time; it is never faked.
        """
        try:
            term = self._base.command_manager.get_term("base_velocity")
            ids = [str(i) for i in getattr(term, "_item_ids_list", [])]
            if len(ids) < 2:
                return [(self._env_index, None)]
            owner = getattr(term, "_owner", None)
            owner = _as_torch(owner if owner is not None else term._current_item_id)
            out = []
            for k, item in enumerate(ids):
                hits = (owner == k).nonzero().flatten()
                if not int(hits.numel()):
                    continue
                env = self._env_index if int(owner[self._env_index]) == k else int(hits[0])
                out.append((env, "".join(c if (c.isalnum() or c == "_") else "_" for c in item)))
            return out or [(self._env_index, None)]
        except Exception:  # noqa: BLE001 - a clip set falls back, never ends a run
            return [(self._env_index, None)]

    def _maybe_finish_clip(self) -> None:
        if not self._recs or len(self._recs[0]["frames"]) < self._clip_length:
            return
        recs = self._recs
        self._recs = []
        it = self._clip_iteration or 0
        for rec in recs:
            frames = rec["frames"]
            try:
                name, size = self._write_clip(it, frames, rec)
            except OSError as exc:
                # Said, not swallowed, and NOT fatal: a clip that could not be
                # written costs the user a replay, not a run.
                self._note(f"[UnitPort][VIZ] could not write the replay clip for "
                           f"iteration {it}: {exc}", flush=True)
                continue
            meta = {
                "iteration": it,
                "file_name": name,
                "frames": len(frames),
                "duration_s": round(len(frames) * float(self._base.step_dt), 4),
                "bytes": size,
            }
            if rec["item"]:
                meta["item"] = rec["item"]
            self._note(VIZ_CLIP_MARKER + json.dumps(meta, allow_nan=False), flush=True)

    def _write_clip(self, iteration: int, frames: List[bytes],
                    rec: Optional[Dict[str, Any]] = None):
        """One clip, written whole and renamed into place.

        ATOMIC BECAUSE SOMETHING ELSE IS WATCHING. The agent uploads the file
        the moment it is told about it; a reader that can see a half-written
        clip will eventually upload one. Write to .part, then os.replace, and
        only then announce it.

        THE ITERATION IS IN THE NAME because the agent asks the platform to sign
        an upload BY BASENAME (executor.py `_upload_one`), so two clips sharing a
        name are one clip in the user's storage, silently.
        """
        out_dir = self._log_dir / "viz"
        out_dir.mkdir(parents=True, exist_ok=True)
        item = rec["item"] if rec is not None else None
        # The item rides in the NAME too: the clip list is built from names
        # before any file is fetched, and nothing between here and the page
        # forwards a field it does not already know.
        name = ("viz_iter_%06d__%s.upvz" % (iteration, item)) if item else ("viz_iter_%06d.upvz" % iteration)
        header = dict(self._hello)
        header.update({
            "kind": "clip",
            "iteration": iteration,
            "frames": len(frames),
            "frame_floats": 7 + self._njoints + (BODY_FLOATS * len(self._bodies.decl) if self._bodies is not None else 0)
            + (MARK_FLOATS * len(self._marks.decl) if self._marks is not None else 0),
            "frame_dt": float(self._base.step_dt),
            "grounds": rec["grounds"] if rec is not None else self._clip_grounds,
        })
        seg = rec.get("seg") if rec is not None else None
        if seg is not None and not self._episode_broken:
            header["episodes"] = seg.finish(len(frames))
        if rec is not None:
            header["env_index"] = int(rec["env"])
        if item:
            header["item"] = item
        blob = json.dumps(header, allow_nan=False).encode("utf-8")
        # Frames are f32: pad the header so they start on a 4-byte boundary.
        blob += b" " * ((-(10 + len(blob))) % 4)
        tmp = out_dir / (name + ".part")
        with open(tmp, "wb") as fh:
            fh.write(UPVZ_MAGIC)
            fh.write(struct.pack("<HI", UPVZ_VERSION, len(blob)))
            fh.write(blob)
            for f in frames:
                fh.write(f)
        size = tmp.stat().st_size
        os.replace(tmp, out_dir / name)
        return name, size

    # ── shutdown ───────────────────────────────────────────────────────────
    def _fail(self, detail: str) -> None:
        self._note(f"[UnitPort][VIZ][OFF] training visualisation stopped: {detail}. "
                   "Training is unaffected.", flush=True)
        self.close("crashed", detail)

    def close(self, reason: str = "run_ended", detail: str = "") -> None:
        if self._closed:
            return
        self._closed = True
        self._control.close()
        try:
            self._emit({"kind": "end", "reason": reason, "detail": detail})
        except Exception:  # noqa: BLE001
            pass
