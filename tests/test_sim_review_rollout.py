"""`sim_review.build()` returns the one rollout that `run()` and the platform render job both drive.

Equivalence: `run(headless_steps=N)` and N calls of `Rollout.step()` end at the same base pose (the headless line
prints it), and the Rollout exposes what a renderer needs (model, data, spawn, command vector).

    python -m pytest _local_helper/tests/test_sim_review_rollout.py
"""
import contextlib
import io
import json
import math
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
np = pytest.importorskip("numpy")
mujoco = pytest.importorskip("mujoco")

from unitport import sim_review  # noqa: E402

ROBOT = """<mujoco model="probe">
  <option timestep="0.005"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="base" pos="0 0 0.45">
      <freejoint/>
      <geom type="box" size="0.2 0.1 0.05" mass="4"/>
      <body name="l" pos="0 0.1 -0.05"><joint name="j1" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.35" size="0.03" mass="0.5"/></body>
      <body name="r" pos="0 -0.1 -0.05"><joint name="j2" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.35" size="0.03" mass="0.5"/></body>
    </body>
  </worldbody>
  <actuator><motor joint="j1" gear="1"/><motor joint="j2" gear="1"/></actuator>
</mujoco>"""
TERMS = [{"name": "projected_gravity", "dim": 3, "scale": 1.0, "clip": None, "history_length": 1},
         {"name": "joint_pos", "dim": 2, "scale": 2.0, "clip": [-0.5, 0.5], "history_length": 1},
         {"name": "velocity_command", "dim": 3, "scale": 1.0, "clip": None, "history_length": 1},
         {"name": "last_action", "dim": 2, "scale": 1.0, "clip": [-5, 5], "history_length": 1}]


class Session:
    def __init__(self, path, providers=None):
        self.k = 0

    def get_inputs(self):
        return [types.SimpleNamespace(name="obs", shape=[1, 10])]

    def get_outputs(self):
        return [types.SimpleNamespace(name="actions", shape=[1, 2])]

    def run(self, names, feeds):
        self.k += 1
        return [np.array([[0.4 * math.sin(self.k), -0.3]], dtype=np.float32)]


@pytest.fixture()
def fixture(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=Session))
    b = tmp_path / "bundle"
    b.mkdir()
    deploy = {"joint_sdk_names": ["j1", "j2"], "default_joint_pos": [0.1, -0.1], "mujoco_pd_gains": [20.0, 20.0],
              "mujoco_pd_damping": [0.5, 0.5], "effort_limit": [15.0, 15.0], "velocity_limit": [20.0, 20.0],
              "decimation": 4, "control_frequency_hz": 50.0, "action_scale": 0.25, "obs_terms": TERMS,
              "obs_dim": 10, "action_dim": 2, "robot_sku": "probe"}
    (b / "deploy.json").write_text(json.dumps(deploy), encoding="utf-8")
    (b / "policy.onnx").write_bytes(b"stand-in")
    model = tmp_path / "model.xml"
    model.write_text(ROBOT, encoding="utf-8")
    return b, model


def test_rollout_steps_equal_the_headless_run(fixture):
    b, model = fixture
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert sim_review.run(b, str(model), "flat_ground", 7) == 0
    line = [ln for ln in out.getvalue().splitlines() if "headless 7 control steps" in ln][0]
    r = sim_review.build(b, str(model), "flat_ground", 0)
    assert isinstance(r, sim_review.Rollout)
    zmin = 9.0
    for _ in range(7):
        r.step()
        zmin = min(zmin, float(r.d.qpos[2]))
    want = f"base_z end={float(r.d.qpos[2]):.3f} min={zmin:.3f} x={float(r.d.qpos[0]):.2f}"
    assert want in line, (want, line)
    # Equality alone is vacuous if both sides stand still: the rollout really stepped 7 control periods (0.02 s each)
    assert abs(float(r.d.time) - 7 * 0.02) < 1e-9, float(r.d.time)
    assert np.abs(r.d.qpos[7:9] - np.array([0.1, -0.1])).max() > 1e-3, "the policy moved no joint"


def test_rollout_exposes_what_a_renderer_needs(fixture):
    b, model = fixture
    r = sim_review.build(b, str(model), "flat_ground", 0)
    assert r.m.nq == 9 and r.cmd.shape == (3,) and r.deploy["control_frequency_hz"] == 50.0
    r.cmd[0] = 0.5
    r.step()
    r.spawn()
    assert abs(float(r.d.qpos[2]) - 0.45) < 1e-6 and float(r.d.time) == 0.0
