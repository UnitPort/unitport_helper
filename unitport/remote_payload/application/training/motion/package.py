# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0

"""MotionPackage ``unitport.motion/v1`` — the one on-disk reference-motion format.

A package is a directory::

    <package>/
      manifest.json   identity, timing, joint order, provenance, digests
      motion.npz      float32 per-frame arrays
      report.json     optional quality report (free-form; an import's is unitport.motion_report/v1)

``motion.npz`` arrays (``F`` frames, ``N`` joints, ``B`` bodies):

  * ``root_pos``    (F, 3)    world position of the free root
  * ``root_quat``   (F, 4)    root orientation, **wxyz** (MuJoCo qpos order)
  * ``joint_pos``   (F, N)    joint angles, columns in ``manifest.joint_names`` order
  * ``joint_vel``   (F, N)    joint rates; forward difference when the writer is given none
  * ``beats``       (F,)      optional: musical beat count at each frame
  * ``body_pos_w``  (F, B, 3) optional: world body positions, rows in ``manifest.bodies`` order
  * ``body_quat_w`` (F, B, 4) optional: world body orientations, wxyz

The quaternion order on disk is wxyz because that is how MuJoCo writes a free
joint, and ``manifest.quat_order`` says so explicitly. ``MotionClip`` carries
xyzw; the conversion belongs to the loader (``loaders/unitport_motion.py``),
never to this file, so a package's bytes are exactly the qpos they came from.

Readers verify ``manifest.sha256["motion.npz"]`` against the bytes and every
array shape against the manifest, and fail with :exc:`MotionPackageError`
naming the problem (``.code``). Arrays are read with ``allow_pickle=False``:
a package can never execute code on the machine that opens it.

The schema extends only additively. A reader keeps a manifest key or an npz
array it does not know (they reach the caller unvalidated) instead of refusing
the package, so a newer writer's package still opens here.

A second legal input is the qpos-style ``.npz`` (``qpos`` (F, 7+N) with the
root as position + wxyz quaternion, ``joint_names``, ``fps``; optional
``beats``, ``bpm``, ``spec``). :func:`import_qpos_npz` converts it into a
package losslessly: the package's root and joint arrays are the source
``qpos`` columns, byte for byte, when the source is float32.

numpy only; no torch, no MuJoCo. Importable by the compile container and by
the training payload.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np


SCHEMA = "unitport.motion/v1"
KIND = "motion"
MANIFEST = "manifest.json"
MOTION = "motion.npz"
REPORT = "report.json"

QUAT_ORDER = "wxyz"
LOOP_MODES = ("none", "loop")
#: Schema of the feasibility report an import or a retarget writes as ``report.json``.
MOTION_REPORT_SCHEMA = "unitport.motion_report/v1"
MOTION_REPORT_KEYS = frozenset({"schema", "checks", "feasible", "reasons", "modifications"})

#: Arrays every package carries, in the order they are written.
REQUIRED_ARRAYS = ("root_pos", "root_quat", "joint_pos", "joint_vel")
#: Arrays a package may carry.
OPTIONAL_ARRAYS = ("beats", "body_pos_w", "body_quat_w")

#: The key set that identifies a package's ``motion.npz`` by content.
PACKAGE_NPZ_KEYS = frozenset({"root_pos", "root_quat", "joint_pos"})
#: The key set that identifies a qpos-style ``.npz`` by content.
QPOS_NPZ_KEYS = frozenset({"qpos", "joint_names", "fps"})
#: Keys a qpos-style ``.npz`` may carry; anything else is refused on import.
QPOS_NPZ_OPTIONAL = frozenset({"beats", "bpm", "spec"})

#: The free joint's share of a qpos row: 3 position + 4 quaternion.
FREE_ROOT_QPOS = 7

_FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
_HEX = frozenset("0123456789abcdef")


class MotionPackageError(ValueError):
    """A package (or a qpos ``.npz`` being imported) is not what it claims.

    ``code`` names the failure for callers that branch on it:
    ``not_a_package`` · ``manifest`` · ``schema`` · ``sha256_mismatch`` ·
    ``missing_array`` · ``shape`` · ``dtype`` · ``non_finite`` ·
    ``not_qpos_npz`` · ``report`` · ``write``.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


# ---------------------------------------------------------------------------
# In-memory package
# ---------------------------------------------------------------------------


@dataclass
class MotionPackage:
    """A verified package: its manifest, its arrays and its optional report."""

    root: Path
    manifest: Dict[str, Any]
    arrays: Dict[str, np.ndarray]
    report: Optional[Dict[str, Any]] = None
    extra_arrays: List[str] = field(default_factory=list)

    @property
    def fps(self) -> float:
        return float(self.manifest["fps"])

    @property
    def frames(self) -> int:
        return int(self.manifest["frames"])

    @property
    def joint_names(self) -> List[str]:
        return list(self.manifest["joint_names"])

    @property
    def joint_addresses(self) -> List[Optional[str]]:
        return list(self.manifest["joint_addresses"])

    @property
    def bodies(self) -> List[str]:
        return list(self.manifest["bodies"])

    @property
    def loop(self) -> str:
        return str(self.manifest["loop"])

    @property
    def beats(self) -> Optional[np.ndarray]:
        return self.arrays.get("beats")

    def qpos(self) -> np.ndarray:
        """``(F, 7+N)`` MuJoCo qpos rows: root position, root wxyz, joints."""
        a = self.arrays
        return np.concatenate((a["root_pos"], a["root_quat"], a["joint_pos"]), axis=1)


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------


def forward_difference(values: np.ndarray, fps: float) -> np.ndarray:
    """Forward difference along axis 0 at ``fps``; the last row repeats the previous step."""
    v = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(v)
    if v.shape[0] >= 2:
        out[:-1] = (v[1:] - v[:-1]) * float(fps)
        out[-1] = out[-2]
    return out


def motion_stats(root_pos: np.ndarray, joint_pos: np.ndarray, fps: float) -> Dict[str, Any]:
    """Spread and height range of one clip, the inputs to the tracking defaults.

    The tracking task scales each reward's tolerance (its sigma) by how much the
    clip itself moves, and sets the fall limits from the heights the root
    actually visits, so the defaults fit the clip instead of a fixed robot;
    the user may still override each one.

    ``joint_pos_rms`` is the RMS deviation of every joint sample from that
    joint's mean; ``joint_vel_rms`` is the RMS of the ``F-1`` frame-to-frame
    rates (not the padded ``joint_vel`` array, whose repeated last row would
    weigh one step twice); ``root_z`` is the root height range.
    """
    q = np.asarray(joint_pos, dtype=np.float64)
    qd = np.diff(q, axis=0) * float(fps)
    z = np.asarray(root_pos, dtype=np.float64)[:, 2]
    return {
        "joint_pos_rms": float(np.sqrt(np.mean((q - q.mean(axis=0)) ** 2))),
        "joint_vel_rms": float(np.sqrt(np.mean(qd ** 2))) if qd.size else 0.0,
        "root_z": [float(z.min()), float(z.max())],
    }


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Validation (one implementation, used by the writer and the reader)
# ---------------------------------------------------------------------------


def _is_hex64(v: Any) -> bool:
    return isinstance(v, str) and len(v) == 64 and set(v) <= _HEX


def _finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _check_manifest(m: Any) -> None:
    if not isinstance(m, dict):
        raise MotionPackageError("manifest", "manifest.json is not a JSON object")
    if m.get("schema") != SCHEMA:
        raise MotionPackageError(
            "schema", f"manifest schema is {m.get('schema')!r}; this reader reads {SCHEMA!r}")
    if m.get("kind") != KIND:
        raise MotionPackageError("schema", f"manifest kind is {m.get('kind')!r}, expected {KIND!r}")
    if m.get("quat_order") != QUAT_ORDER:
        raise MotionPackageError(
            "schema", f"manifest quat_order is {m.get('quat_order')!r}; v1 stores {QUAT_ORDER!r}")
    if m.get("loop") not in LOOP_MODES:
        raise MotionPackageError("manifest", f"manifest loop is {m.get('loop')!r}, expected one of {LOOP_MODES}")
    fps = m.get("fps")
    if not _finite_number(fps) or float(fps) <= 0:
        raise MotionPackageError("manifest", f"manifest fps is {fps!r}; it must be a positive number")
    frames = m.get("frames")
    if not isinstance(frames, int) or isinstance(frames, bool) or frames < 2:
        raise MotionPackageError("manifest", f"manifest frames is {frames!r}; a motion needs at least 2")
    dur = m.get("duration_s")
    if not _finite_number(dur) or abs(float(dur) - frames / float(fps)) > 1e-6:
        raise MotionPackageError(
            "manifest", f"manifest duration_s is {dur!r}; {frames} frames at {fps} fps is {frames / float(fps)!r}")
    names = m.get("joint_names")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
        raise MotionPackageError("manifest", "manifest joint_names must be a non-empty list of joint names")
    if len(set(names)) != len(names):
        raise MotionPackageError("manifest", "manifest joint_names repeats a joint")
    addrs = m.get("joint_addresses")
    if not isinstance(addrs, list) or len(addrs) != len(names) or not all(
            a is None or (isinstance(a, str) and a) for a in addrs):
        raise MotionPackageError(
            "manifest", "manifest joint_addresses must list one address (or null) per joint name")
    bodies = m.get("bodies")
    if not isinstance(bodies, list) or not all(isinstance(b, str) and b for b in bodies):
        raise MotionPackageError("manifest", "manifest bodies must be a list of body names")
    if len(set(bodies)) != len(bodies):
        raise MotionPackageError("manifest", "manifest bodies repeats a body")
    tr = m.get("target_robot")
    if not isinstance(tr, dict) or set(tr) - {"asset_id", "source_sha256"} or \
            not (tr.get("asset_id") is None or (isinstance(tr.get("asset_id"), str) and tr["asset_id"])) or \
            not (tr.get("source_sha256") is None or _is_hex64(tr.get("source_sha256"))):
        raise MotionPackageError(
            "manifest", "manifest target_robot must be {asset_id: str|null, source_sha256: 64-hex|null}")
    src = m.get("source")
    if not isinstance(src, dict) or not isinstance(src.get("kind"), str) or not src["kind"]:
        raise MotionPackageError("manifest", "manifest source must be an object with a non-empty kind")
    if not isinstance(m.get("has_beats"), bool):
        raise MotionPackageError("manifest", "manifest has_beats must be true or false")
    st = m.get("stats")
    if st is not None:
        rz = st.get("root_z") if isinstance(st, dict) else None
        if not isinstance(st, dict) or not _finite_number(st.get("joint_pos_rms")) or \
                not _finite_number(st.get("joint_vel_rms")) or not isinstance(rz, list) or len(rz) != 2 or \
                not all(_finite_number(v) for v in rz) or rz[0] > rz[1]:
            raise MotionPackageError(
                "manifest", "manifest stats must be {joint_pos_rms, joint_vel_rms, root_z: [lo, hi]} or null")
    rs = m.get("report_summary")
    if rs is not None and not isinstance(rs, dict):
        raise MotionPackageError("manifest", "manifest report_summary must be an object or null")
    sha = m.get("sha256")
    if not isinstance(sha, dict) or not _is_hex64(sha.get(MOTION)):
        raise MotionPackageError("manifest", f"manifest sha256 must carry a 64-hex digest of {MOTION}")


def check_motion_report(doc: Any) -> Dict[str, Any]:
    """Check a ``unitport.motion_report/v1`` document; returns it.

    ``{schema, checks: {name: {value, tolerance, pass}}, feasible: true|false|"unknown", reasons: [...],
    modifications: {...}}``, those keys exactly. ``value`` / ``tolerance`` are finite numbers or null and
    ``pass`` is true, false or null (not judged: no limit on record). ``feasible`` follows the checks: false when
    one fails, "unknown" when none fails and one is not judged, true otherwise.
    """
    if not isinstance(doc, dict) or set(doc) != MOTION_REPORT_KEYS or doc.get("schema") != MOTION_REPORT_SCHEMA:
        raise MotionPackageError("report", f"a motion report is {{{', '.join(sorted(MOTION_REPORT_KEYS))}}} "
                                           f"with schema {MOTION_REPORT_SCHEMA!r}")
    checks = doc["checks"]
    if not isinstance(checks, dict):
        raise MotionPackageError("report", "report checks must be an object")
    for name, c in checks.items():
        if not isinstance(c, dict) or set(c) != {"value", "tolerance", "pass"} or \
                not all(c[k] is None or _finite_number(c[k]) for k in ("value", "tolerance")) or \
                c["pass"] not in (True, False, None):
            raise MotionPackageError("report", f"report check {name!r} must be {{value, tolerance, pass}}")
    if doc["feasible"] not in (True, False, "unknown"):
        raise MotionPackageError("report", "report feasible must be true, false or \"unknown\"")
    verdicts = [c["pass"] for c in checks.values()]
    want = False if False in verdicts else ("unknown" if None in verdicts else True)
    if doc["feasible"] != want:
        raise MotionPackageError("report", f"report feasible is {doc['feasible']!r} but its checks say {want!r}")
    if not isinstance(doc["reasons"], list) or not isinstance(doc["modifications"], dict):
        raise MotionPackageError("report", "report reasons must be a list and modifications an object")
    return doc


def _check_arrays(arrays: Mapping[str, np.ndarray], m: Mapping[str, Any]) -> None:
    F, N, B = int(m["frames"]), len(m["joint_names"]), len(m["bodies"])
    want = {"root_pos": (F, 3), "root_quat": (F, 4), "joint_pos": (F, N), "joint_vel": (F, N)}
    for key in REQUIRED_ARRAYS:
        if key not in arrays:
            raise MotionPackageError("missing_array", f"{MOTION} has no {key!r} array")
    if m["has_beats"] != ("beats" in arrays):
        raise MotionPackageError(
            "manifest", f"manifest has_beats={m['has_beats']} but {MOTION} "
                        f"{'carries' if 'beats' in arrays else 'has no'} a beats array")
    if "beats" in arrays:
        want["beats"] = (F,)
    if ("body_pos_w" in arrays or "body_quat_w" in arrays) and not B:
        raise MotionPackageError("manifest", f"{MOTION} carries body arrays but manifest bodies is empty")
    if B:
        for key, width in (("body_pos_w", 3), ("body_quat_w", 4)):
            if key not in arrays:
                raise MotionPackageError(
                    "missing_array", f"manifest lists {B} bodies but {MOTION} has no {key!r} array")
            want[key] = (F, B, width)
    for key, shape in want.items():
        a = arrays[key]
        if a.dtype != np.float32:
            raise MotionPackageError("dtype", f"{MOTION}[{key!r}] is {a.dtype}; v1 stores float32")
        if tuple(a.shape) != shape:
            raise MotionPackageError(
                "shape", f"{MOTION}[{key!r}] has shape {tuple(a.shape)}; the manifest implies {shape}")
        if not np.all(np.isfinite(a)):
            raise MotionPackageError("non_finite", f"{MOTION}[{key!r}] holds NaN or Inf")


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def _npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    """A deterministic ``.npz``: fixed member order, timestamp and attributes, deflate level 6.

    ``np.savez_compressed`` stamps the wall clock into every member, so the same
    motion would hash differently on every write; the content digest is what
    the compile and the trainer compare, so the bytes must follow the data.
    """
    order = [k for k in REQUIRED_ARRAYS + OPTIONAL_ARRAYS if k in arrays]
    order += sorted(k for k in arrays if k not in order)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for key in order:
            npy = io.BytesIO()
            np.lib.format.write_array(npy, np.ascontiguousarray(arrays[key]), allow_pickle=False)
            info = zipfile.ZipInfo(key + ".npy", date_time=_FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o644 << 16
            zf.writestr(info, npy.getvalue(), compresslevel=6)
    return buf.getvalue()


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def _f32(name: str, value: Any) -> np.ndarray:
    try:
        a = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise MotionPackageError("dtype", f"{name} is not numeric: {exc}") from exc
    return np.ascontiguousarray(a)


def write_motion_package(
    dest: Union[str, Path],
    *,
    fps: float,
    root_pos: Any,
    root_quat: Any,
    joint_pos: Any,
    joint_names: Sequence[str],
    source: Mapping[str, Any],
    joint_vel: Any = None,
    joint_addresses: Optional[Sequence[Optional[str]]] = None,
    beats: Any = None,
    bodies: Optional[Sequence[str]] = None,
    body_pos_w: Any = None,
    body_quat_w: Any = None,
    loop: str = "none",
    target_robot: Optional[Mapping[str, Any]] = None,
    stats: bool = False,
    report: Optional[Mapping[str, Any]] = None,
    report_summary: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Write a package into ``dest`` (created if absent) and return its manifest.

    ``root_quat`` is **wxyz**. ``joint_vel`` defaults to the forward
    difference of ``joint_pos``. ``stats=True`` fills ``manifest.stats``.
    ``source`` is required (``{"kind": ...}``): a package always says where
    it came from. ``motion.npz`` is written before ``manifest.json``, so a
    directory holding a manifest is a complete package.
    """
    arrays: Dict[str, np.ndarray] = {
        "root_pos": _f32("root_pos", root_pos),
        "root_quat": _f32("root_quat", root_quat),
        "joint_pos": _f32("joint_pos", joint_pos),
    }
    jp = arrays["joint_pos"]
    if jp.ndim != 2:
        raise MotionPackageError("shape", f"joint_pos must be 2-D (frames, joints), got shape {jp.shape}")
    arrays["joint_vel"] = (_f32("joint_vel", joint_vel) if joint_vel is not None
                           else forward_difference(jp, fps).astype(np.float32))
    if beats is not None:
        arrays["beats"] = _f32("beats", beats)
    if body_pos_w is not None:
        arrays["body_pos_w"] = _f32("body_pos_w", body_pos_w)
    if body_quat_w is not None:
        arrays["body_quat_w"] = _f32("body_quat_w", body_quat_w)

    names = [str(n) for n in joint_names]
    frames = int(jp.shape[0])
    tr = dict(target_robot or {})
    manifest: Dict[str, Any] = {
        "schema": SCHEMA,
        "kind": KIND,
        "target_robot": {"asset_id": tr.get("asset_id"), "source_sha256": tr.get("source_sha256")},
        "fps": float(fps),
        "frames": frames,
        "duration_s": frames / float(fps) if _finite_number(fps) and float(fps) > 0 else None,
        "loop": loop,
        "quat_order": QUAT_ORDER,
        "joint_names": names,
        "joint_addresses": (list(joint_addresses) if joint_addresses is not None else [None] * len(names)),
        "bodies": [str(b) for b in (bodies or [])],
        "source": dict(source) if isinstance(source, Mapping) else source,
        "has_beats": "beats" in arrays,
        "stats": motion_stats(arrays["root_pos"], jp, fps) if stats else None,
        "report_summary": dict(report_summary) if report_summary is not None else None,
        "sha256": {MOTION: "0" * 64},
    }
    _check_manifest(manifest)
    _check_arrays(arrays, manifest)
    if isinstance(report, Mapping) and report.get("schema") == MOTION_REPORT_SCHEMA:
        check_motion_report(json.loads(json.dumps(dict(report), allow_nan=False)))

    blob = _npz_bytes(arrays)
    manifest["sha256"] = {MOTION: hashlib.sha256(blob).hexdigest()}
    root = Path(dest)
    try:
        root.mkdir(parents=True, exist_ok=True)
        _atomic_write(root / MOTION, blob)
        if report is not None:
            _atomic_write(root / REPORT, json.dumps(dict(report), indent=2, allow_nan=False).encode("utf-8"))
        _atomic_write(root / MANIFEST, (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        raise MotionPackageError("write", f"could not write the package to {root}: {exc}") from exc
    return manifest


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


def package_root(path: Union[str, Path]) -> Path:
    """The package directory named by ``path``: the directory, its manifest or its motion.npz."""
    p = Path(path)
    if p.is_dir():
        root = p
    elif p.name in (MANIFEST, MOTION):
        root = p.parent
    else:
        raise MotionPackageError(
            "not_a_package", f"{p} is not a motion package (expected its directory, {MANIFEST} or {MOTION})")
    if not (root / MANIFEST).is_file():
        raise MotionPackageError("not_a_package", f"{root} has no {MANIFEST}")
    return root


def read_motion_package(path: Union[str, Path], *, verify_sha256: bool = True) -> MotionPackage:
    """Open and verify a package. Raises :exc:`MotionPackageError` on any defect."""
    root = package_root(path)
    try:
        manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MotionPackageError("manifest", f"{root / MANIFEST} is not readable JSON: {exc}") from exc
    pkg = read_motion_npz(root / MOTION, manifest, verify_sha256=verify_sha256)
    report = None
    if (root / REPORT).is_file():
        try:
            report = json.loads((root / REPORT).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise MotionPackageError("manifest", f"{root / REPORT} is not readable JSON: {exc}") from exc
    pkg.report = report
    return pkg


def read_motion_npz(path: Union[str, Path], manifest: Mapping[str, Any], *,
                    verify_sha256: bool = True) -> MotionPackage:
    """Verify a package's ``motion.npz`` against a manifest held elsewhere and open it.

    The same checks as :func:`read_motion_package` (manifest, content digest, every
    array against the manifest), for a ``motion.npz`` that travels without its
    ``manifest.json``: the training launch delivers one file per clip and the
    compiler freezes the manifest into the run, so the bytes are checked against
    exactly the manifest the run was compiled with.
    """
    npz_path = Path(path)
    manifest = json.loads(json.dumps(manifest))
    _check_manifest(manifest)
    if not npz_path.is_file():
        raise MotionPackageError("missing_array", f"{npz_path.parent} has no {MOTION}")
    if verify_sha256:
        got = sha256_file(npz_path)
        if got != manifest["sha256"][MOTION]:
            raise MotionPackageError(
                "sha256_mismatch",
                f"{npz_path} has sha256 {got}; the manifest records {manifest['sha256'][MOTION]}")
    try:
        z = np.load(str(npz_path), allow_pickle=False)
        if not hasattr(z, "files"):
            raise ValueError("a single numpy array, not an npz archive")
        with z:
            arrays = {k: z[k] for k in z.files}
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise MotionPackageError("missing_array", f"{npz_path} is not a readable npz: {exc}") from exc
    _check_arrays(arrays, manifest)
    known = set(REQUIRED_ARRAYS) | set(OPTIONAL_ARRAYS)
    return MotionPackage(root=npz_path.parent, manifest=manifest, arrays=arrays, report=None,
                         extra_arrays=sorted(k for k in arrays if k not in known))


def manifest_essentials(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    """The manifest a compiled run freezes for each clip: every key a reader checks, the provenance narrowed to its
    kind and the report summary dropped, so many clips fit the run's launch arguments. Checked like any manifest."""
    out = json.loads(json.dumps(dict(manifest)))
    out["source"] = {"kind": (manifest.get("source") or {}).get("kind")}
    out["report_summary"] = None
    _check_manifest(out)
    return out


def check_manifest(manifest: Any) -> Dict[str, Any]:
    """The manifest checks a reader applies, for a manifest that arrives without its bytes (a copy in a document)."""
    _check_manifest(manifest)
    return manifest


# ---------------------------------------------------------------------------
# Content probes
# ---------------------------------------------------------------------------


def npz_keys(path: Union[str, Path]) -> Optional[frozenset]:
    """The array names of an ``.npz`` without loading any array, or None when it is not one."""
    try:
        with np.load(str(path), allow_pickle=False) as z:
            return frozenset(z.files)
    except Exception:  # noqa: BLE001 - any unreadable file is simply "not an npz"
        return None


def is_package_npz_keys(keys: frozenset) -> bool:
    return PACKAGE_NPZ_KEYS <= keys


def is_qpos_npz_keys(keys: frozenset) -> bool:
    return QPOS_NPZ_KEYS <= keys and not PACKAGE_NPZ_KEYS <= keys


def is_package_manifest(path: Union[str, Path]) -> bool:
    p = Path(path)
    if p.name != MANIFEST or not p.is_file():
        return False
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("schema") == SCHEMA
    except (OSError, ValueError, AttributeError):
        return False


# ---------------------------------------------------------------------------
# qpos-style .npz import
# ---------------------------------------------------------------------------


def _scalar(z, key: str, p: Path) -> float:
    a = z[key]
    if a.shape != () or a.dtype.kind not in "fiu":
        raise MotionPackageError("not_qpos_npz", f"{p}[{key!r}] must be a numeric scalar, got {a.dtype} {a.shape}")
    v = float(a)
    if not math.isfinite(v) or v <= 0:
        raise MotionPackageError("not_qpos_npz", f"{p}[{key!r}]={v!r}; it must be a positive number")
    return v


def read_qpos_npz(path: Union[str, Path]) -> Dict[str, Any]:
    """Read a qpos-style ``.npz`` without pickle; refuse a key outside the known set.

    Returns ``qpos`` (as stored), ``joint_names``, ``fps`` and the optional
    ``beats`` / ``bpm`` / ``spec`` (``spec`` parsed as JSON when it is JSON text).
    """
    p = Path(path)
    try:
        z = np.load(str(p), allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        raise MotionPackageError("not_qpos_npz", f"{p} is not a readable npz: {exc}") from exc
    if not hasattr(z, "files"):
        raise MotionPackageError("not_qpos_npz", f"{p} is a single numpy array, not an npz archive")
    with z:
        keys = frozenset(z.files)
        if not QPOS_NPZ_KEYS <= keys:
            raise MotionPackageError(
                "not_qpos_npz", f"{p} lacks {sorted(QPOS_NPZ_KEYS - keys)}; a qpos npz carries {sorted(QPOS_NPZ_KEYS)}")
        unknown = keys - QPOS_NPZ_KEYS - QPOS_NPZ_OPTIONAL
        if unknown:
            raise MotionPackageError(
                "not_qpos_npz", f"{p} carries {sorted(unknown)}, which a qpos npz does not define; "
                                f"known keys are {sorted(QPOS_NPZ_KEYS | QPOS_NPZ_OPTIONAL)}")
        try:
            qpos = z["qpos"]
            names_raw = z["joint_names"]
        except ValueError as exc:
            raise MotionPackageError("dtype", f"{p} stores an object array (pickle), which is never read: {exc}") from exc
        if qpos.dtype.kind != "f":
            raise MotionPackageError("dtype", f"{p}['qpos'] is {qpos.dtype}; expected a float array")
        if names_raw.ndim != 1 or names_raw.dtype.kind not in "US":
            raise MotionPackageError(
                "not_qpos_npz", f"{p}['joint_names'] must be a 1-D string array, got {names_raw.dtype} {names_raw.shape}")
        names = [str(n) for n in names_raw.tolist()]
        n = len(names)
        if qpos.ndim != 2 or qpos.shape[1] != FREE_ROOT_QPOS + n:
            raise MotionPackageError(
                "shape", f"{p}['qpos'] has shape {tuple(qpos.shape)}; {n} joint names need (frames, {FREE_ROOT_QPOS + n})")
        if qpos.shape[0] < 2:
            raise MotionPackageError("shape", f"{p} has {qpos.shape[0]} frame(s); a motion needs at least 2")
        if not np.all(np.isfinite(qpos)):
            raise MotionPackageError("non_finite", f"{p}['qpos'] holds NaN or Inf")
        fps = _scalar(z, "fps", p)
        out: Dict[str, Any] = {"qpos": qpos, "joint_names": names, "fps": fps,
                               "beats": None, "bpm": None, "spec": None}
        if "beats" in keys:
            beats = z["beats"]
            if beats.dtype.kind != "f" or beats.shape != (qpos.shape[0],):
                raise MotionPackageError(
                    "shape", f"{p}['beats'] must be a float array of {qpos.shape[0]} frames, got {beats.dtype} {beats.shape}")
            out["beats"] = beats
        if "bpm" in keys:
            out["bpm"] = _scalar(z, "bpm", p)
        if "spec" in keys:
            s = z["spec"]
            if s.shape != () or s.dtype.kind not in "US":
                raise MotionPackageError("not_qpos_npz", f"{p}['spec'] must be a string scalar")
            text = str(s)
            try:
                out["spec"] = json.loads(text)
            except ValueError:
                out["spec"] = text
    return out


def import_qpos_npz(
    src: Union[str, Path],
    dest: Union[str, Path],
    *,
    target_robot: Optional[Mapping[str, Any]] = None,
    joint_addresses: Optional[Sequence[Optional[str]]] = None,
    loop: str = "none",
    stats: bool = True,
) -> Dict[str, Any]:
    """Convert a qpos-style ``.npz`` into a package at ``dest``; return the manifest.

    Lossless for a float32 source: ``root_pos`` / ``root_quat`` / ``joint_pos``
    are the source ``qpos`` columns 0:3, 3:7 and 7: unchanged (the quaternion
    stays wxyz). A float64 source is narrowed to float32, and the largest change
    that narrowing made is recorded as ``source.narrowing_max_abs``.
    """
    p = Path(src)
    d = read_qpos_npz(p)
    qpos = d["qpos"]
    q32 = qpos.astype(np.float32)
    source: Dict[str, Any] = {"kind": "import", "format": "mujoco_qpos_npz", "file": p.name,
                              "sha256": sha256_file(p), "dtype": str(qpos.dtype)}
    if qpos.dtype != np.float32:
        source["narrowing_max_abs"] = float(np.max(np.abs(q32.astype(np.float64) - qpos.astype(np.float64))))
    if d["bpm"] is not None:
        source["bpm"] = d["bpm"]
    if d["spec"] is not None:
        source["spec"] = d["spec"]
    return write_motion_package(
        dest,
        fps=d["fps"],
        root_pos=q32[:, 0:3],
        root_quat=q32[:, 3:FREE_ROOT_QPOS],
        joint_pos=q32[:, FREE_ROOT_QPOS:],
        joint_names=d["joint_names"],
        joint_addresses=joint_addresses,
        beats=d["beats"],
        loop=loop,
        target_robot=target_robot,
        source=source,
        stats=stats,
    )


__all__ = [
    "SCHEMA",
    "MANIFEST",
    "MOTION",
    "REPORT",
    "QUAT_ORDER",
    "LOOP_MODES",
    "MOTION_REPORT_SCHEMA",
    "check_motion_report",
    "REQUIRED_ARRAYS",
    "OPTIONAL_ARRAYS",
    "PACKAGE_NPZ_KEYS",
    "QPOS_NPZ_KEYS",
    "FREE_ROOT_QPOS",
    "MotionPackage",
    "MotionPackageError",
    "forward_difference",
    "motion_stats",
    "sha256_file",
    "write_motion_package",
    "read_motion_package",
    "read_motion_npz",
    "check_manifest",
    "manifest_essentials",
    "package_root",
    "npz_keys",
    "is_package_npz_keys",
    "is_qpos_npz_keys",
    "is_package_manifest",
    "read_qpos_npz",
    "import_qpos_npz",
]
