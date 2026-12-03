"""The launch plan of a Training Pipeline distillation run (training_pipeline_design.md §5.4-§5.5, step C4).

Stdlib only: the compile service, the bundle finalizer and the launcher read it; the learner itself is
``routed_distillation`` (torch). What it owns:

* ``teacher_paths`` -- ``--unitport_teachers``, the JSON ``{key: local checkpoint path}`` the machine that downloaded
  the teachers substituted for the compile's ``{{TEACHER_<key>}}`` placeholders;
* ``launch_plan`` -- the compiled module's ``UNITPORT_DISTILL`` checked against those paths: every Task category the
  policy routes on (``route.modes``, the ``task_mode`` one-hot order) is owned by exactly one teacher, a teacher only
  teaches categories the policy has, and with no route there is exactly one teacher;
* ``owner_table`` -- category column -> teacher index, the one routing table the learner uses;
* ``agent_dict`` -- the rsl_rl runner cfg retargeted from the PPO actor-critic to the routed learner: the student is
  the PPO path's actor cfg verbatim (so its checkpoint exports through ``onnx_export`` like any rsl_rl actor);
* ``provenance_experts`` -- ``manifest.training_provenance.experts`` from ``deploy_meta.distill``, cross-checked against the
  sha256 the run itself measured on the checkpoints it loaded (``RUN_RECORD``).
"""
from __future__ import annotations

import hashlib
import json
import os

SCHEMA = "unitport.distill@1"
ALGORITHM = "DISTILL"
CLASS_NAME = "application.training.routed_distillation:UnitportRoutedDistillation"
LOSSES = ("mse", "huber")
#: The run's own record of what it distilled from, written beside agent.yaml (``params/``).
RUN_RECORD = "unitport_distill.json"
RUN_SCHEMA = "unitport.distill_run@1"
_REQUIRED = ("loss", "learning_rate", "num_learning_epochs", "gradient_length")


class DistillPlanError(ValueError):
    """A distillation launch that cannot run as compiled; the message names the teacher or field."""


def teacher_paths(text):
    """``{key: path}`` from ``--unitport_teachers``; refuses an unsubstituted placeholder by name."""
    if not text:
        raise DistillPlanError("--unitport_teachers is empty: a DISTILL run needs the teacher checkpoints")
    try:
        raw = json.loads(text)
    except ValueError as exc:
        raise DistillPlanError(f"--unitport_teachers is not JSON: {exc}") from None
    if not isinstance(raw, dict) or not raw:
        raise DistillPlanError("--unitport_teachers must be a JSON object {teacher key: checkpoint path}")
    out = {}
    for key, path in raw.items():
        if not isinstance(key, str) or not key or not isinstance(path, str) or not path:
            raise DistillPlanError(f"--unitport_teachers has an invalid entry {key!r}: {path!r}")
        if "{{" in path or "}}" in path:
            raise DistillPlanError(f"teacher {key!r}: the checkpoint placeholder {path!r} was never replaced by the "
                                   "machine that should have downloaded it")
        out[key] = path
    return out


def _positive_int(cfg, name):
    value = cfg.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise DistillPlanError(f"UNITPORT_DISTILL.{name} must be a positive integer, got {value!r}")
    return value


def _positive_number(cfg, name):
    value = cfg.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise DistillPlanError(f"UNITPORT_DISTILL.{name} must be a positive number, got {value!r}")
    return float(value)


def launch_plan(cfg, paths):
    """The checked plan ``{student_group, route, teachers:[...], loss, learning_rate, num_learning_epochs,
    gradient_length, num_mini_batches, max_grad_norm}``; teachers keep the compiled order."""
    if not isinstance(cfg, dict) or cfg.get("schema") != SCHEMA:
        raise DistillPlanError(f"the compiled module has no UNITPORT_DISTILL of schema {SCHEMA!r}; it was not "
                               "compiled for a distillation run")
    missing = [k for k in _REQUIRED if k not in cfg]
    if missing:
        raise DistillPlanError(f"UNITPORT_DISTILL lacks {missing}")
    if cfg["loss"] not in LOSSES:
        raise DistillPlanError(f"UNITPORT_DISTILL.loss must be one of {list(LOSSES)}, got {cfg['loss']!r}")
    student_group = cfg.get("student_group")
    if not isinstance(student_group, str) or not student_group:
        raise DistillPlanError("UNITPORT_DISTILL.student_group must name the student's observation group")
    teachers_cfg = cfg.get("teachers")
    if not isinstance(teachers_cfg, dict) or not teachers_cfg:
        raise DistillPlanError("UNITPORT_DISTILL.teachers is empty")
    if set(teachers_cfg) != set(paths):
        raise DistillPlanError(f"the compiled teachers {sorted(teachers_cfg)} and the downloaded checkpoints "
                               f"{sorted(paths)} differ")
    teachers = []
    for key, row in teachers_cfg.items():
        if not isinstance(row, dict) or not isinstance(row.get("obs_group"), str) or not row["obs_group"]:
            raise DistillPlanError(f"teacher {key!r}: no observation group")
        modes = row.get("task_modes")
        if not isinstance(modes, list) or not modes or not all(isinstance(m, str) and m for m in modes):
            raise DistillPlanError(f"teacher {key!r}: task_modes must list the categories it teaches")
        dim = row.get("obs_dim")
        if dim is not None and (isinstance(dim, bool) or not isinstance(dim, int) or dim < 1):
            raise DistillPlanError(f"teacher {key!r}: obs_dim {dim!r}")
        # The checkpoint stores weights, not the activation between them; a guessed one labels with another network.
        if not isinstance(row.get("activation"), str) or not row["activation"]:
            raise DistillPlanError(f"teacher {key!r}: the compiled plan does not record the teacher network's "
                                   "activation (deploy_contract.policy_contract.activation of its bundle)")
        teachers.append({"key": key, "path": paths[key], "obs_group": row["obs_group"], "task_modes": list(modes),
                         "obs_dim": dim, "activation": row.get("activation"), "sha256": row.get("sha256")})
    route = cfg.get("route")
    if route is None:
        if len(teachers) != 1:
            raise DistillPlanError(f"{len(teachers)} teachers but no task_mode route to split the environments by")
    else:
        if not isinstance(route, dict) or not route.get("group") or not route.get("term"):
            raise DistillPlanError("UNITPORT_DISTILL.route must be {group, term, modes}")
        modes = route.get("modes")
        if not isinstance(modes, list) or not modes or len(set(modes)) != len(modes):
            raise DistillPlanError(f"UNITPORT_DISTILL.route.modes must list distinct categories, got {modes!r}")
        route = {"group": str(route["group"]), "term": str(route["term"]), "modes": list(modes)}
        owner_table(route["modes"], teachers)
    return {"student_group": student_group, "route": route, "teachers": teachers, "loss": cfg["loss"],
            "learning_rate": _positive_number(cfg, "learning_rate"),
            "num_learning_epochs": _positive_int(cfg, "num_learning_epochs"),
            "gradient_length": _positive_int(cfg, "gradient_length"),
            "num_mini_batches": _positive_int(cfg, "num_mini_batches") if "num_mini_batches" in cfg else 1,
            "max_grad_norm": _positive_number(cfg, "max_grad_norm") if cfg.get("max_grad_norm") is not None else None}


def owner_table(modes, teachers):
    """``[teacher index per task_mode column]``: each category owned by exactly one teacher, no teacher outside."""
    table = [None] * len(modes)
    for index, teacher in enumerate(teachers):
        for mode in teacher["task_modes"]:
            if mode not in modes:
                raise DistillPlanError(f"teacher {teacher['key']!r} teaches {mode!r}, which this policy does not "
                                       f"observe (its categories: {modes})")
            column = modes.index(mode)
            if table[column] is not None:
                raise DistillPlanError(f"category {mode!r} has two teachers: {teachers[table[column]]['key']!r} and "
                                       f"{teacher['key']!r}")
            table[column] = index
    orphans = [modes[i] for i, owner in enumerate(table) if owner is None]
    if orphans:
        raise DistillPlanError(f"no teacher labels the categories {orphans}")
    return table


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoints(plan):
    """sha256 of each teacher file as loaded; a pinned digest that differs is refused (the bytes changed)."""
    out = {}
    for teacher in plan["teachers"]:
        if not os.path.isfile(teacher["path"]):
            raise DistillPlanError(f"teacher {teacher['key']!r}: no checkpoint at {teacher['path']!r}")
        digest = sha256_file(teacher["path"])
        if teacher.get("sha256") and teacher["sha256"] != digest:
            raise DistillPlanError(f"teacher {teacher['key']!r}: checkpoint sha256 {digest} is not the "
                                   f"{teacher['sha256']} this run was compiled against")
        out[teacher["key"]] = digest
    return out


def agent_dict(base, plan, route_columns):
    """The rsl_rl runner cfg of the routed learner from the PPO path's cfg (``base``): ``actor`` becomes the student
    unchanged, the critic is dropped, the algorithm names ``CLASS_NAME`` with the plan."""
    if not isinstance(base, dict) or not isinstance(base.get("actor"), dict):
        raise DistillPlanError("the runner cfg has no actor model cfg to build the student from")
    out = {k: v for k, v in base.items() if k not in ("actor", "critic", "policy", "algorithm")}
    out["student"] = dict(base["actor"])
    out["obs_groups"] = {"student": [plan["student_group"]]}
    out["algorithm"] = {"class_name": CLASS_NAME, "rnd_cfg": None, "symmetry_cfg": None,
                        "loss_type": plan["loss"], "learning_rate": plan["learning_rate"],
                        "num_learning_epochs": plan["num_learning_epochs"],
                        "gradient_length": plan["gradient_length"],
                        "num_mini_batches": plan["num_mini_batches"], "max_grad_norm": plan["max_grad_norm"],
                        "teachers": [dict(t) for t in plan["teachers"]],
                        "route": None if plan["route"] is None else dict(plan["route"], **route_columns)}
    return out


def run_record(plan, digests):
    """``params/unitport_distill.json``: what this run distilled from, as measured when it loaded the teachers."""
    return {"schema": RUN_SCHEMA, "route": plan["route"], "loss": plan["loss"],
            "teachers": {t["key"]: {"obs_group": t["obs_group"], "task_modes": list(t["task_modes"]),
                                    "sha256": digests[t["key"]]} for t in plan["teachers"]}}


def provenance_experts(distill_meta, record=None):
    """``manifest.training_provenance.experts``: ``[{key, resource, file, sha256}]`` from ``deploy_meta.distill``. With the
    run's ``RUN_RECORD`` the sha256 the trainer measured must equal the compiled one for every teacher."""
    if not isinstance(distill_meta, dict) or distill_meta.get("schema") != SCHEMA:
        raise DistillPlanError(f"deploy_meta.distill is not a {SCHEMA} record")
    teachers = distill_meta.get("teachers")
    if not isinstance(teachers, dict) or not teachers:
        raise DistillPlanError("deploy_meta.distill lists no teachers")
    measured = None
    if record is not None:
        if not isinstance(record, dict) or record.get("schema") != RUN_SCHEMA:
            raise DistillPlanError(f"the run record is not a {RUN_SCHEMA} record")
        measured = record.get("teachers") or {}
        if set(measured) != set(teachers):
            raise DistillPlanError(f"the run distilled from {sorted(measured)}, the bundle was compiled for "
                                   f"{sorted(teachers)}")
    out = []
    for key, row in teachers.items():
        entry = {"key": key, "resource": row.get("resource"), "file": row.get("file"), "sha256": row.get("sha256")}
        if not all(isinstance(v, str) and v for v in entry.values()):
            raise DistillPlanError(f"deploy_meta.distill.teachers[{key!r}] lacks resource, file or sha256")
        if measured is not None and (measured.get(key) or {}).get("sha256") != entry["sha256"]:
            raise DistillPlanError(f"teacher {key!r}: the run loaded sha256 {(measured.get(key) or {}).get('sha256')}, "
                                   f"the bundle was compiled against {entry['sha256']}")
        out.append(entry)
    return out
