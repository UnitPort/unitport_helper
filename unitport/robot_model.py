# -*- coding: utf-8 -*-
"""The robot's MJCF, staged on this machine and converted for the trainer (E5).

WHY THIS EXISTS AND `robot_usd.py` IS NOT ENOUGH. Those two modules answer two
different questions and only one of them is "download a file".

  `robot_usd`  a USD the user generated in the model editor: ONE object, already
               a USD, handed to the trainer as-is.
  this module  a Newton run. The robot IS the user's own MJCF (A-R1) — a TREE of
               XML plus meshes — and there is no USD anywhere to hand over. The
               node makes one, at run start, and throws it away afterwards.

WHY THE CONVERSION HAPPENS HERE AND NOT IN THE TRAINER. `mujoco-usd-converter`
pins `mujoco>=3.11,<3.12`; an Isaac Lab install resolves `mujoco` to 3.8.1
(measured on the staging node, 2026-09-05). Running the converter inside the
trainer's interpreter would either fail on the pin or — worse — run against the
wrong mujoco and emit a plausible-looking WRONG asset, which is the failure this
whole chain is built to prevent. So it runs as its own process, in an
interpreter the USER declared, exactly like `convert.py` runs Isaac Lab's URDF
converter in the interpreter the user declared for Isaac Lab.

WHY NOTHING IS DERIVED, STORED OR SHIPPED BY US. §13 forbids UnitPort producing,
storing or distributing a USD derived from a third-party model. The bytes going
in are the user's own; the USD comes out inside a run directory that is deleted
with the run; nothing is uploaded and nothing is cached across runs. That is
what makes A-R5 legal rather than a loophole.

WHY DIGESTS ARE CHECKED AND NOT TRUSTED. Same red line as the clips and the USD:
the compile measured the bytes it compiled against. If storage changed between
compile and dispatch this machine would convert a DIFFERENT robot and train a
policy against joints the env-cfg never described — a run that completes at exit
0 and is wrong.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .errors import RunError

# Beside `_robot` and `_motions`, and dot-free for the same reason: it is quoted
# into a shell command and mounted into a container.
MODEL_DIR = "_robot_model"
# Where the converted USD lands, INSIDE the model dir so one cleanup covers
# both and no output can outlive its input.
CONVERTED_DIR = "_usd"

# The capability name the cloud gates on. Distinct from `robot_usd` because it
# is a distinct ability: taking delivery of a finished USD needs a network and a
# disk, while this needs a converter installed. A machine that has one and not
# the other is a real machine, and collapsing the two names is how a canvas
# passes the Run dialog and is refused on the node.
FILL_NAME = "robot_mjcf"

# The converter, as published: a plain pip wheel, no Isaac Sim and no Kit.
CONVERTER_PKG = "mujoco-usd-converter"
CONVERTER_CMD = "mujoco_usd_converter"
# Its own pin, restated here ONLY to say it in the error text. It is not
# enforced by us -- pip enforces it at install time, and re-checking it here
# would be a second opinion about someone else's dependency.
CONVERTER_MUJOCO_PIN = "mujoco>=3.11,<3.12"

MAX_MODEL_BYTES = 2_000_000_000


def _safe_rel(rel: str) -> str:
    """A relative path with no way out of the model directory.

    Every path here arrives over the wire. A containment bug is an arbitrary
    write on the user's own machine, so this refuses rather than sanitises: a
    'cleaned' path is a different file from the one whose digest we hold.
    """
    r = str(rel or "").replace("\\", "/").strip()
    if not r or r.startswith("/") or ":" in r:
        raise RunError(f"the robot's model list carries an unusable path {rel!r}")
    parts = [p for p in r.split("/") if p]
    if any(p in (".", "..") for p in parts):
        raise RunError(f"the robot's model list carries a path that escapes its "
                       f"own folder ({rel!r}); refusing to write it")
    return "/".join(parts)


def _digest(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stage(ref: Optional[Dict[str, Any]], *, run_dir: Path,
          fetch: Callable[[str], bytes],
          note: Callable[[str], None] = lambda _m: None) -> Path:
    """Download + verify the MJCF tree into ``<run_dir>/_robot_model``.

    Returns the model root. Raises on every failure: a Newton run that starts
    without its model trains against nothing, and a run that starts with the
    WRONG model trains against a robot nobody described.
    """
    if not isinstance(ref, dict) or not ref:
        raise RunError(
            "this run trains on the Newton solver, which builds the robot from "
            "your own model file, but the bundle carries no reference to it. "
            "Reload the canvas and press Run again.")
    files: List[Dict[str, Any]] = list(ref.get("files") or [])
    if not files:
        raise RunError("the bundle lists no model files for this robot, so there "
                       "is nothing to build it from.")
    total = int(ref.get("bytes") or 0)
    if total > MAX_MODEL_BYTES:
        raise RunError(f"this robot's model is {total / 1e6:.0f} MB; the limit "
                       f"for a single run is {MAX_MODEL_BYTES // 1_000_000} MB.")

    root = Path(run_dir) / MODEL_DIR
    root.mkdir(parents=True, exist_ok=True)
    sums: List[str] = []
    for item in files:
        rel = _safe_rel(item.get("path"))
        want = str(item.get("sha256") or "")
        if not want:
            raise RunError(f"{rel} arrived with no checksum, so this machine "
                           f"cannot confirm it is the file the run was prepared "
                           f"from. Refusing to start.")
        dst = root / rel
        if dst.is_file() and _digest(dst) == want:
            sums.append(f"{want}  {rel}")
            continue
        url = str(item.get("url") or "").strip()
        if not url:
            # The helper authenticates to the RELAY, not to storage, so the page
            # mints short-lived signed reads at dispatch. Their absence is an
            # older page or a failed signing step, and both must stop the run.
            raise RunError(
                f"no download link was prepared for {rel}, so this machine "
                f"cannot fetch the robot's model. Reload the canvas and press "
                f"Run again.")
        data = fetch(url)
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            raise RunError(
                f"{rel} does not match the copy this run was compiled against "
                f"(sha256 {got[:16]}... vs {want[:16]}...). The model changed "
                f"between preparing the run and starting it; nothing was "
                f"started.")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        sums.append(f"{want}  {rel}")
    (root / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    note(f"[helper] staged {len(files)} model file(s) for this robot "
         f"({total / 1e6:.1f} MB) and verified every one.")
    return root


def converter_command(python: Optional[str] = None) -> List[str]:
    """How to invoke the converter on this machine, or raise saying what to do.

    Two shapes, in order: the console script on PATH, or the module inside an
    interpreter the user declared. Nothing is installed automatically -- a
    daemon that pip-installs into someone's environment behind their back is a
    worse surprise than a refusal with an instruction.
    """
    if python:
        return [str(python), "-m", CONVERTER_CMD]
    exe = shutil.which(CONVERTER_CMD)
    if exe:
        return [exe]
    raise RunError(
        "this run trains on the Newton solver, which builds the robot by "
        f"converting your MJCF, and the converter is not installed on this "
        f"machine. Install it with `pip install {CONVERTER_PKG}` (it is a plain "
        f"wheel -- no Isaac Sim, no Kit), preferably in its own environment "
        f"because it pins {CONVERTER_MUJOCO_PIN} and an Isaac Lab install "
        f"resolves mujoco lower. Then point UnitPort at that interpreter and "
        f"press Run again. Nothing was started.")


def convert(model_root: Path, entry: str, *, python: Optional[str] = None,
            timeout: float = 900.0,
            note: Callable[[str], None] = lambda _m: None) -> Path:
    """MJCF -> a standalone USD inside the run directory. Returns its path."""
    src = Path(model_root) / _safe_rel(entry)
    if not src.is_file():
        raise RunError(
            f"the robot's model names {entry!r} as its entry file, but that file "
            f"is not in what was delivered. Nothing was started.")
    out = Path(model_root) / CONVERTED_DIR
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    cmd = converter_command(python) + [str(src), str(out)]
    note(f"[helper] converting {entry} for the Newton solver...")
    try:
        res = subprocess.run(cmd, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RunError(
            f"converting this robot's model took longer than {int(timeout)}s and "
            f"was stopped. Nothing was started.") from None
    except OSError as exc:
        raise RunError(f"the model converter could not be run: {exc}") from exc
    if res.returncode != 0:
        tail = ((res.stderr or "") + (res.stdout or "")).strip()[-1200:]
        raise RunError(
            "the model converter refused this robot, so the run was not "
            "started. It is the published `mujoco-usd-converter`, and its own "
            f"output follows:\n{tail}")
    found = sorted(list(out.rglob("*.usda")) + list(out.rglob("*.usd"))
                   + list(out.rglob("*.usdc")))
    if not found:
        raise RunError(
            "the model converter reported success but produced no USD. Nothing "
            "was started -- a run with no robot would train against an empty "
            "scene and exit cleanly.")
    # The converter writes one stage plus its payloads; the stage is the
    # shallowest file, and picking by depth rather than by name avoids guessing
    # at a naming convention that is not ours.
    stage_file = min(found, key=lambda p: (len(p.relative_to(out).parts), p.name))
    note(f"[helper] converted -> {stage_file.name} "
         f"({stage_file.stat().st_size / 1e6:.1f} MB, {len(found)} file(s))")
    return stage_file
