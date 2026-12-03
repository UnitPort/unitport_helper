"""Least-privilege boundary tests (C11 §7): own-canvas provenance + helper://
path-escape guard. These must fail LOUD, never degrade."""

from pathlib import Path

import pytest

from unitport import bundle as bundlemod
from unitport import config as cfgmod
from unitport import security
from unitport.errors import SecurityError, VerbError


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNITPORT_HOME", str(tmp_path))
    return tmp_path


def _bundle(uid, backend="isaac_lab", **extra):
    b = {
        "run_id": "r1",
        "backend": backend,
        "provenance": {"owner_uid": uid},
        "spec": {},
        "assets": [],
    }
    if backend == "isaac_lab" and not extra:
        b["env_cfg"] = {"source": "# cfg\n"}
    b.update(extra)
    return b


def test_foreign_bundle_rejected(home):
    cfgmod.set_workspace(str(home / "ws"))
    with pytest.raises(SecurityError):
        bundlemod.materialize(_bundle("someone-else"), paired_uid="me", cfg=cfgmod.load_config())


def test_missing_owner_rejected(home):
    b = _bundle("")
    with pytest.raises(SecurityError):
        bundlemod.materialize(b, paired_uid="me", cfg=cfgmod.load_config())


def test_helper_uri_inside_root_ok(home):
    root = home / "assets"
    root.mkdir()
    f = root / "go2.xml"
    f.write_text("<mujoco/>", encoding="utf-8")
    got = security.resolve_helper_uri(f"helper://{f.as_posix()}", [str(root)])
    assert got == f.resolve()


def test_helper_uri_escape_rejected(home):
    root = home / "assets"
    root.mkdir()
    outside = home / "secret.txt"
    outside.write_text("nope", encoding="utf-8")
    with pytest.raises(SecurityError):
        security.resolve_helper_uri(f"helper://{outside.as_posix()}", [str(root)])


def test_helper_uri_no_roots_rejected(home):
    with pytest.raises(SecurityError):
        security.resolve_helper_uri("helper:///anything", [])


def test_unknown_backend_rejected(home):
    cfgmod.set_workspace(str(home / "ws"))
    b = _bundle("me")
    b["backend"] = "tensorflow_magic"
    with pytest.raises(VerbError, match="unknown backend"):
        bundlemod.materialize(b, paired_uid="me", cfg=cfgmod.load_config())


# --- backend isolation (red line): isaac_lab is the only backend, and a RETIRED
# --- one must be refused with a reason the user can act on (D-P6).


def test_retired_sb3_bundle_refused(home):
    """A bundle built before the fixed pipeline names sb3_mujoco. It must be
    refused as RETIRED — never silently run as IsaacLab, and never reported as
    merely "unknown", which would send its owner hunting a corrupt payload
    instead of re-creating the project."""
    cfgmod.set_workspace(str(home / "ws"))
    b = _bundle("me", backend="sb3_mujoco", training_spec={"algorithm": "PPO"})
    with pytest.raises(VerbError) as exc:
        bundlemod.materialize(b, paired_uid="me", cfg=cfgmod.load_config())
    msg = str(exc.value)
    assert "retired" in msg and "IsaacLab" in msg
    assert "unknown backend" not in msg


def test_retired_webcanvas_doc_refused(home):
    """Same refusal when the retirement is carried by the raw canvas doc rather
    than the bundle header — checked BEFORE any compile is attempted."""
    cfgmod.set_workspace(str(home / "ws"))
    b = _bundle("me", backend="isaac_lab", webcanvas={"backend": "sb3_mujoco"})
    with pytest.raises(VerbError, match="retired"):
        bundlemod.materialize(b, paired_uid="me", cfg=cfgmod.load_config())


def test_webcanvas_backend_must_match_bundle(home):
    """A doc whose backend is not the bundle's is still refused loud — including
    the near-miss token `isaaclab`, which is not the canonical id."""
    cfgmod.set_workspace(str(home / "ws"))
    b = _bundle("me", backend="isaac_lab", webcanvas={"backend": "isaaclab"})
    with pytest.raises(VerbError, match="backend isolation"):
        bundlemod.materialize(b, paired_uid="me", cfg=cfgmod.load_config())


def test_isaac_env_cfg_materializes(home):
    cfgmod.set_workspace(str(home / "ws"))
    run = bundlemod.materialize(_bundle("me"), paired_uid="me", cfg=cfgmod.load_config())
    assert run.config_file.name == "unitport_env_cfg.py"
    assert run.config_file.exists()


def test_webcanvas_compile_route_writes_env_cfg(home, monkeypatch):
    """The local-compile route hands the compiler the env-cfg artifact name.

    Local direct-compile is a dev/offline opt-in now (B10); enable it so this
    route is exercised. The default-OFF refusal is covered separately below."""
    monkeypatch.setenv("UNITPORT_DEV_LOCAL_COMPILE", "1")
    cfgmod.set_workspace(str(home / "ws"))
    seen = {}

    def fake_compile(webdoc, out_dir, cfg=None, file_name=None):
        seen[webdoc["backend"]] = file_name
        return "# cfg\n"

    from unitport import compileshim

    monkeypatch.setattr(compileshim, "compile_webcanvas", fake_compile)

    il = _bundle("me", backend="isaac_lab", webcanvas={"backend": "isaac_lab"})
    run = bundlemod.materialize(il, paired_uid="me", cfg=cfgmod.load_config())
    assert run.config_file.name == "unitport_env_cfg.py"

    assert seen == {"isaac_lab": "unitport_env_cfg.py"}


def test_webcanvas_without_optin_refused(home):
    """DEFAULT (shipped path, B10 red line): a bundle carrying only a raw webcanvas
    — no cloud-precompiled env_cfg.source — is refused LOUD. The helper must never
    fall back to compiling the canvas locally (that needs the web backend tree on
    the user's machine). Cloud precompile (POST /api/export/env-cfg) is mandatory."""
    cfgmod.set_workspace(str(home / "ws"))
    b = _bundle("me", backend="isaac_lab", webcanvas={"backend": "isaac_lab"})
    b.pop("env_cfg", None)
    with pytest.raises(VerbError, match="cloud compile"):
        bundlemod.materialize(b, paired_uid="me", cfg=cfgmod.load_config())
