"""The local review drives the joints the policy names, found by name.

Until 2026-09-26 `sim_review` turned a policy role into a model joint name by
rearranging the string — `hip_FL` -> `FL_hip_joint` — and then assumed the
model's layout on top of it: `qpos[7:]`, `qvel[6:]`, `jnt_range[1:]` and
`ctrl[i] == joint i`. That is Unitree's spelling and Unitree's body tree. The
page deleted its copy of the same heuristic; this one shipped.

The fixture is deliberately none of those things: its joints are addressed by
IRA address, its tree order is not its address order, and its actuators are
declared in a third order. If any of the four assumptions comes back, one of
these assertions fails.

    python _local_helper/tests/test_sim_review_slots.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import mujoco  # noqa: F401
    import numpy as np
except ImportError:                                    # pragma: no cover
    print("SKIP  mujoco/numpy are not installed in this interpreter")
    raise SystemExit(0)

from unitport.sim_review import _physical_names, _slots     # noqa: E402

MJCF = """<mujoco>
  <worldbody>
    <body name="base" pos="0 0 1"><freejoint name="root"/><geom type="sphere" size=".1" mass="1"/>
      <body name="thigh"><joint name="hip" axis="0 1 0" limited="true" range="-0.1 0.1"/><geom type="sphere" size=".05" mass=".5"/>
        <body name="shin"><joint name="knee" axis="0 1 0" limited="true" range="-0.2 0.2"/><geom type="sphere" size=".05" mass=".5"/></body>
      </body>
      <body name="neck_link"><joint name="neck" axis="0 0 1" limited="true" range="-0.3 0.3"/><geom type="sphere" size=".05" mass=".2"/>
        <body name="head_link"><joint name="head" axis="0 1 0" limited="true" range="-0.4 0.4"/><geom type="sphere" size=".05" mass=".2"/></body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="head"/><motor joint="hip"/><motor joint="neck"/><motor joint="knee"/>
  </actuator>
</mujoco>"""

#: The policy's roles, in address-sort order — which is neither the tree order
#: nor the actuator order, and shares no spelling with the joint names.
ROLES = ["head.a/0/pitch", "limb.L/0/pitch", "limb.L/1/pitch", "neck.a/0/yaw"]
TABLE = {"head.a/0/pitch": "head", "limb.L/0/pitch": "hip",
         "limb.L/1/pitch": "knee", "neck.a/0/yaw": "neck"}


class SlotsAreTheModelsAnswer(unittest.TestCase):
    def setUp(self):
        self.m = mujoco.MjModel.from_xml_string(MJCF)
        self.truth = {}
        for name in ("hip", "knee", "neck", "head"):
            jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.truth[name] = (int(self.m.jnt_qposadr[jid]), int(self.m.jnt_dofadr[jid]))
        self.drives = {mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT,
                                         int(self.m.actuator_trnid[a][0])): a
                       for a in range(self.m.nu)}

    def test_the_supplied_table_is_what_names_the_joints(self):
        self.assertEqual(_physical_names({}, ROLES, TABLE), ["head", "hip", "knee", "neck"])

    def test_no_table_and_no_bundle_mapping_means_the_roles_stand_as_names(self):
        # Not a guess: it tries the roles AS names, and `_slots` refuses them
        # by name when the model has no such joint.
        self.assertEqual(_physical_names({}, ROLES, None), ROLES)
        with self.assertRaises(SystemExit) as caught:
            _slots(self.m, _physical_names({}, ROLES, None), ROLES)
        self.assertIn("head.a/0/pitch", str(caught.exception))
        self.assertIn("the model declares", str(caught.exception))

    def test_the_bundle_may_carry_the_mapping_itself(self):
        deploy = {"pd_derivation": {"ira_execution": {
            "joints": [{"address": a, "name": n} for a, n in TABLE.items()]}}}
        self.assertEqual(_physical_names(deploy, ROLES, None), ["head", "hip", "knee", "neck"])

    def test_every_slot_comes_from_the_compiled_model(self):
        qa, va, ca, jids = _slots(self.m, _physical_names({}, ROLES, TABLE), ROLES)
        for i, role in enumerate(ROLES):
            name = TABLE[role]
            self.assertEqual(int(qa[i]), self.truth[name][0], f"{name} qpos slot")
            self.assertEqual(int(va[i]), self.truth[name][1], f"{name} qvel slot")
            self.assertEqual(int(ca[i]), self.drives[name], f"{name} actuator")
        # Not vacuous: the old rule would have used 7,8,9,10 in this order.
        self.assertNotEqual([int(x) for x in qa], [7, 8, 9, 10],
                            "the fixture must disagree with the positional rule, or it proves nothing")

    def test_the_ranges_follow_the_joints_rather_than_dropping_the_first(self):
        _, _, _, jids = _slots(self.m, _physical_names({}, ROLES, TABLE), ROLES)
        ranges = self.m.jnt_range[jids]
        self.assertEqual(ranges.shape, (len(ROLES), 2))
        # Distinct per joint on purpose: with equal ranges the two orderings
        # are indistinguishable and this row would pass without measuring.
        stale = self.m.jnt_range[1:]
        self.assertFalse(np.array_equal(ranges, stale[:len(ROLES)]),
                         "jnt_range[1:] assumed the base was joint 0 and the rest followed in order")

    def test_the_floating_base_is_never_one_of_the_driven_joints(self):
        with self.assertRaises(SystemExit) as caught:
            _slots(self.m, ["root"], ["base/0/yaw"])
        self.assertIn("root", str(caught.exception))

    def test_a_missing_role_in_the_table_is_named(self):
        partial = dict(TABLE)
        partial.pop("neck.a/0/yaw")
        with self.assertRaises(SystemExit) as caught:
            _physical_names({}, ROLES, partial)
        self.assertIn("neck.a/0/yaw", str(caught.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
