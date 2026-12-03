# -*- coding: utf-8 -*-
"""The shipped remote training payload (§15.12).

The promise being defended: a user's cloud host needs nothing but the official
NVIDIA / Isaac Lab Docker image. That holds only if the wheel actually carries
`il_train_launcher.py` plus everything it imports, laid out so the launcher's own
bootstrap still works, and only if the dispatcher launches from OUR copy rather
than hoping one is already on the box.
"""

import shlex

import pytest

from unitport import payload
from unitport.errors import RemoteError


def test_the_wheel_actually_carries_the_launcher():
    d = payload.local_dir()
    assert (d / payload.LAUNCHER_REL).is_file()
    text = (d / payload.LAUNCHER_REL).read_text(encoding="utf-8", errors="replace")
    assert "UnitPort-Custom-v0" in text, "this is the launcher that registers our compiled env-cfg"


def test_layout_preserves_the_launchers_own_bootstrap():
    """The launcher does `_SRC_ROOT = Path(__file__).resolve().parents[4]` and
    prepends it to sys.path. The payload mirrors the desktop src/ layout so that
    resolves to the payload root — which is why the launcher needs no patching
    and keeps behaving exactly as it does on the desktop."""
    d = payload.local_dir()
    assert (d / payload.LAUNCHER_REL).resolve().parents[4] == d.resolve()
    assert (d / "application").is_dir()


def test_no_app_import_sits_above_the_launchers_own_bootstrap():
    """Layout is not enough — ORDER matters, and it is invisible on the desktop.

    The launcher is executed as ``__main__`` (``isaaclab.sh -p <launcher>``), so
    at that moment sys.path holds its own directory and nothing else. Every
    ``application.*`` import therefore has to come BELOW the three lines that
    prepend ``_SRC_ROOT``. In the desktop app the same file works either way,
    because main.py put ``src/`` on sys.path long before anything imported the
    launcher — which is exactly why this shipped once (2026-08-26) and died on
    the GPU node with ``ModuleNotFoundError: No module named 'application'``,
    after the container had already spent its startup time.

    The sibling of this check lives in the payload BUILDER, which is a
    dev-machine-only tool. This one travels in the wheel, so it still runs on a
    fresh clone.
    """
    import ast

    src = (payload.local_dir() / payload.LAUNCHER_REL).read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src)

    boot = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "insert"
        and isinstance(n.func.value, ast.Attribute)
        and n.func.value.attr == "path"
    ]
    assert boot, "the launcher must bootstrap sys.path before it imports anything of ours"
    first_boot = min(boot)

    early = []
    for node in ast.iter_child_nodes(tree):          # module scope only
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names = [node.module]
        for name in names:
            if name.split(".")[0] in {"application", "registers"} and node.lineno < first_boot:
                early.append((node.lineno, name))

    assert not early, (
        "these imports run before sys.path knows where the payload is: "
        + ", ".join(f"line {ln}: {m}" for ln, m in early)
    )


def test_nothing_the_launcher_defines_sits_after_its_own_entry_block():
    """The same mistake as above, one step later, and it cost the same thing.

    ``isaaclab.sh -p <launcher>`` runs the file as ``__main__``, so ``main()``
    is called WHILE THE MODULE BODY IS STILL EXECUTING. A function defined after
    that call has not been defined yet when main() runs; the name does not
    exist. ``_unitport_learn`` was appended to the end of the file and died as
    ``NameError: name '_unitport_learn' is not defined``, inside main(), after a
    full Isaac Sim boot, on a paid GPU (2026-08-26).

    Once again invisible everywhere else: the desktop copy of that change had
    simply never run. And once again the layout/self-containment checks all
    passed, because the code was PRESENT — just unreachable at the moment it was
    needed.

    The rule is positional and absolute for this file, which is only ever
    executed and never imported: the entry block is the last thing in it.
    """
    import ast

    src = (payload.local_dir() / payload.LAUNCHER_REL).read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src)

    entry = [
        n.lineno
        for n in ast.iter_child_nodes(tree)
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Compare)
        and isinstance(n.test.left, ast.Name)
        and n.test.left.id == "__name__"
    ]
    assert entry, "the launcher must have an `if __name__ == '__main__'` entry block"
    last_entry = max(entry)

    after = [
        (n.lineno, getattr(n, "name", type(n).__name__))
        for n in ast.iter_child_nodes(tree)
        if n.lineno > last_entry
    ]
    assert not after, (
        "these are defined after the launcher already called main(), so main() cannot see them: "
        + ", ".join(f"line {ln}: {nm}" for ln, nm in after)
    )


def test_payload_never_reaches_for_a_desktop_install():
    """The Isaac Kit interpreter has neither PyQt6 nor the desktop tree — on the
    desktop either. Anything importing them at module scope would abort the run
    tens of seconds into an Isaac Sim boot, which is the worst place to find out.

    `unitport_sdk` is the one conditional case, and the condition is what this
    assertion is really about. The payload gained bundle_finalizer (the export
    half), which imports the SDK's log_* helpers at module scope — so it now
    ships the PyQt-free shim the web compile chain already vendors, and the
    import resolves INSIDE the payload. That is a different fact from "the
    string never appears", and it is the one that matters: with no shim present
    the same import is a leak like any other, and this test still says so.
    """
    import re

    d = payload.local_dir()
    has_shim = (d / "unitport_sdk" / "__init__.py").exists()
    bad = []
    for p in d.rglob("*.py"):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if re.match(r"^(from|import)\s+(PyQt6|registers)\b", line):
                bad.append((p.name, line.strip()))
            elif re.match(r"^(from|import)\s+unitport_sdk\b", line) and not has_shim:
                bad.append((p.name, line.strip() + "  [no shim shipped]"))
    assert not bad, bad[:5]


def test_the_sdk_shim_is_itself_pyqt_free():
    """The shim exists to REPLACE a PyQt-dragging dependency. One that imported
    PyQt6 itself would satisfy the test above and still fail on the machine."""
    import re

    shim = payload.local_dir() / "unitport_sdk"
    if not shim.exists():
        return  # nothing in the payload needs it; the test above covers that
    for p in shim.rglob("*.py"):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            assert not re.match(r"^(from|import)\s+PyQt6\b", line), (p.name, line)


# ---------------------------------------------------------------------------
# Self-containment — ONE rule, every import, every depth
# ---------------------------------------------------------------------------
# There used to be TWO overlapping rules here, and the gap between them is how
# the finalize half shipped unable to run:
#
#   * the general rule walked ``ast.iter_child_nodes`` (MODULE SCOPE ONLY) and
#     skipped every module whose first component was not ``application`` — so
#     ``from registers import robots`` and
#     ``from application.service.robot_assets.service import ...``, both
#     function-level inside bundle_finalizer, were invisible twice over;
#   * a second rule DID walk full depth, but only for two hand-listed
#     directories (amp/, motion/), and ``isaac_lab/bundle_finalizer.py`` was
#     never added to that list when the payload gained it.
#
# Both also resolved ``a.b.c`` against its PARENT package, so
# ``from application.training.isaac_lab.onnx_export import ...`` counted as
# resolved because ``application.training.isaac_lab`` was shipped — while
# onnx_export.py was not. That is the FIRST hard failure inside finalize.
#
# ONE rule now: every import that ACTUALLY EXECUTES, at every depth, in every
# shipped file, for every first-party top-level package, must resolve to a
# shipped module — unless the generator names it, with a reason, in the
# known-unreachable table it writes beside the tree.


def _contract():
    """The generator's own tables, as it wrote them next to the tree it built.

    Read from the payload rather than imported from ``_dev_tools``: that
    directory is untracked and dev-machine-only, so a guard importing it would
    be a guard that does not run on a fresh clone (CLAUDE.md GATE-INTEGRITY).
    The payload tree is tracked, and so is this file beside it. It still cannot
    disagree with the generator, because the generator writes it in the same
    run that writes the tree.
    """
    import json

    f = payload.local_dir() / "_payload_contract.json"
    assert f.is_file(), (
        "the payload carries no _payload_contract.json — it was built by a "
        "generator older than this guard. Re-run "
        "`python _dev_tools/build_remote_payload.py`."
    )
    return json.loads(f.read_text(encoding="utf-8"))


def _is_type_checking(node):
    import ast

    t = node.test
    if isinstance(t, ast.Name):
        return t.id == "TYPE_CHECKING"
    if isinstance(t, ast.Attribute):
        return t.attr == "TYPE_CHECKING"
    return False


def _executed_imports(path, own_pkg):
    """``(module, parent_or_None, lineno)`` for every import that RUNS.

    ``if TYPE_CHECKING:`` bodies are skipped — those imports never execute, and
    demanding them would force the payload to carry modules purely to satisfy
    an annotation (manifest_schema, motion/validator and motion_ir_mapping each
    have one, all pointing at modules a GPU node must not have).

    An ``ImportFrom``'s ``module`` is always a real module, so it is checked
    exactly, with NO parent fallback. Its imported NAMES are ambiguous
    (attribute or submodule) and are emitted with their parent so the caller
    can disambiguate against what the parent actually binds.
    """
    import ast

    out = []

    def resolve(node):
        if node.level:
            base = own_pkg[: len(own_pkg) - (node.level - 1)]
            return ".".join(base + ([node.module] if node.module else []))
        return node.module or ""

    def handle(ch):
        if isinstance(ch, ast.If) and _is_type_checking(ch):
            for sub in ch.orelse:              # the else: branch DOES run
                handle(sub)
            return
        if isinstance(ch, ast.Import):
            for a in ch.names:
                out.append((a.name, None, ch.lineno))
        elif isinstance(ch, ast.ImportFrom):
            mod = resolve(ch)
            if mod:
                out.append((mod, None, ch.lineno))
                for a in ch.names:
                    out.append((mod + "." + a.name, mod, ch.lineno))
        for sub in ast.iter_child_nodes(ch):
            handle(sub)

    for node in ast.iter_child_nodes(ast.parse(
            path.read_text(encoding="utf-8", errors="replace"))):
        handle(node)
    return out


def _bound_names(path):
    """Every name a module binds, over-approximated on purpose.

    Used only to tell ``from pkg import x`` (attribute of pkg) from
    ``from pkg import x`` (the submodule pkg.x). Over-approximating the bound
    names yields FEWER findings, never false ones.
    """
    import ast

    names = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8", errors="replace"))):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            names.add(n.id)
        elif isinstance(n, ast.alias):
            names.add((n.asname or n.name).split(".")[0])
    return names


def _dangling(d, own_toplevel):
    """Every first-party import in the payload that does not resolve inside it."""
    shipped = {}
    for p in d.rglob("*.py"):
        parts = list(p.relative_to(d).parts)
        parts[-1] = parts[-1][:-3]
        if parts[-1] == "__init__":
            parts = parts[:-1]
        shipped[".".join(parts)] = p

    found = {}
    for p in sorted(d.rglob("*.py")):
        parts = list(p.relative_to(d).parts)[:-1]
        rel = p.relative_to(d).as_posix()
        for mod, parent, lineno in _executed_imports(p, parts):
            if not mod or mod.split(".")[0] not in own_toplevel:
                continue
            if mod in shipped:
                continue
            if parent is not None:
                # `from parent import leaf`: a finding only when the parent IS
                # shipped and does not bind that name — then it can only have
                # meant the submodule. An unshipped parent is already reported
                # under its own entry.
                if parent not in shipped:
                    continue
                if mod.rsplit(".", 1)[1] in _bound_names(shipped[parent]):
                    continue
            found.setdefault(mod, []).append(rel + ":" + str(lineno))
    return found


def test_every_first_party_import_at_every_depth_resolves_inside_the_payload():
    d = payload.local_dir()
    c = _contract()
    unreachable = c["known_unreachable"]
    found = _dangling(d, set(c["own_toplevel"]))

    def tolerated(m):
        return any(m == k or m.startswith(k + ".") for k in unreachable)

    surprises = {m: w for m, w in found.items() if not tolerated(m)}
    assert not surprises, (
        "these first-party imports do not resolve inside the payload and are "
        "not on the generator's known-unreachable list — on a clean box each "
        "is a ModuleNotFoundError the moment its code path runs:\n"
        + "\n".join("  %s  <- %s" % (m, s[:4]) for m, s in sorted(surprises.items()))
    )


def test_the_known_unreachable_list_has_no_dead_entries():
    """An exclusion nobody needs any more is a hole waiting to open under it.

    The list is the payload's own statement of what it deliberately cannot do.
    An entry that no longer matches any import means the code moved and the
    statement is now about nothing — while still silently licensing whatever
    lands under that prefix next.
    """
    d = payload.local_dir()
    c = _contract()
    found = _dangling(d, set(c["own_toplevel"]))
    dead = [
        k for k in c["known_unreachable"]
        if not any(m == k or m.startswith(k + ".") for m in found)
    ]
    assert not dead, (
        "known_unreachable entries that no longer exclude anything — delete "
        "them from build_remote_payload.py: %s" % (dead,)
    )


def test_the_payload_carries_the_amp_clip_validator():
    """Named explicitly because it is the one that was missing, and a rule can
    be quietly narrowed without any generic check noticing."""
    assert (payload.local_dir() / "application/training/motion/validator.py").exists()


def test_a_stock_image_gets_the_paths_file_the_launcher_demands():
    """The launcher refuses an --unitport_config outside PROJECTS_DIR, and reads
    PROJECTS_DIR from ~/.unitport_paths.ini (written by the DESKTOP installer) or
    <payload>/config/system.ini. A stock NVIDIA image has neither, so the run
    died at "USER_CONFIG_DIR not configured" seconds after Isaac finished
    booting — i.e. §15.12's "needs nothing but the official image" was false.
    The generated ini names the run dir AS THE TRAINER SEES IT."""
    ini = payload.system_ini("/tmp/unitport/r1")
    assert "[Resources]" in ini
    assert "user_config_dir = /tmp/unitport/r1" in ini
    assert "projects_dir = /tmp/unitport/r1" in ini
    # …and it lands where the launcher's own bootstrap looks: parents[4]/config
    assert payload.remote_system_ini("/tmp/unitport/r1") == \
        "/tmp/unitport/r1/_payload/config/system.ini"
    launcher = payload.remote_launcher("/tmp/unitport/r1")
    src_root = launcher.rsplit("/", 5)[0]           # parents[4] of the launcher
    assert payload.remote_system_ini("/tmp/unitport/r1").startswith(src_root + "/config/")


def test_remote_launcher_path_is_composed_for_the_right_filesystem():
    # native: the host run dir; docker: the in-container run dir. Both just
    # append the staged payload subdir.
    assert payload.remote_launcher("/runs/r1") == \
        "/runs/r1/_payload/application/training/isaac_lab/launcher/il_train_launcher.py"
    assert payload.remote_launcher("/tmp/unitport/r1/") == \
        "/tmp/unitport/r1/_payload/application/training/isaac_lab/launcher/il_train_launcher.py"


def test_a_build_without_the_payload_fails_loud(monkeypatch, tmp_path):
    """Better a clear error at dispatch than a ModuleNotFoundError deep inside
    an Isaac Sim boot on someone else's GPU."""
    monkeypatch.setattr(payload, "__file__", str(tmp_path / "payload.py"))
    with pytest.raises(RemoteError, match="remote training payload"):
        payload.local_dir()


# --- the dispatcher must use OUR copy ----------------------------------------
class _Run:
    run_id = "r1"
    backend = "isaac_lab"
    config_file = "/local/run/unitport_env_cfg.py"
    spec = {"robot_sku": "go2"}
    run_dir = "/local/run"


def _runner():
    from unitport.runner import Runner

    return Runner(type("Ctx", (), {"cfg": {}})())


def test_isaac_command_launches_from_the_shipped_payload_native():
    cmd, env, cwd, pre, post, _stop = _runner()._build_isaac_remote(
        _Run(), {"python": "/usr/bin/python3", "isaaclab_sh": True, "isaac_lab_path": "/workspace/isaaclab"},
        "/remote/runs/r1", {"runtime": "native", "isaaclab_path": "/workspace/isaaclab"})
    assert "/remote/runs/r1/_payload/application/training/isaac_lab/launcher/il_train_launcher.py" in cmd
    assert "isaaclab.sh -p" in cmd, "run through the tree's own entry point when it exists"
    assert "--headless" in cmd


def test_isaac_command_uses_the_in_container_path_under_docker():
    cmd, env, cwd, pre, post, stop_extra = _runner()._build_isaac_remote(
        _Run(), {"python": "/usr/bin/python3", "isaaclab_sh": True, "isaac_lab_path": "/workspace/isaaclab"},
        "/remote/runs/r1", {"runtime": "docker", "container_name": "isaac-lab",
                            "isaaclab_path": "/workspace/isaaclab"})
    assert "/tmp/unitport/r1/_payload/" in cmd, "the container sees the copied-in path, not the host one"
    assert cmd.startswith("docker exec ")
    # the payload rides in with the run dir — no second staging mechanism
    assert any("docker cp /remote/runs/r1/." in line for line in pre), pre


def test_dispatch_no_longer_depends_on_a_launcher_being_on_the_box():
    """Before §15.12 this raised "remote Isaac launcher not found". A stock
    official image has never had our launcher and never will."""
    cmd, *_ = _runner()._build_isaac_remote(
        _Run(), {"python": "/usr/bin/python3"}, "/remote/runs/r1", {"runtime": "native"})
    assert "il_train_launcher.py" in cmd
