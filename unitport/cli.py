# -*- coding: utf-8 -*-
"""`unitport` command-line entrypoint (headless — design §10).

Subcommands: login · up/serve · status · config · doctor · logout, plus a hidden
`capabilities` for probing/debugging. There are deliberately NO pull/train/push
subcommands — those are *remote* verbs driven from the canvas (C11 §4).
"""

from __future__ import annotations

import argparse
import json
import sys

# Windows console defaults to a legacy code page; force UTF-8 (img_generate.py style).
try:  # pragma: no cover
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

from . import __version__
from . import capabilities as _caps
from . import config as _config
from . import doctor as _doctor
from . import term as _t
from .errors import UnitportError


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------
def _cmd_login(args: argparse.Namespace) -> int:
    from . import selfupdate  # lazy: one 3s-budget PyPI probe, stdlib only

    rc = selfupdate.check_on_login()
    if rc is not None:
        # Updated + re-ran this same command on the new version; pass through.
        return rc
    from . import pairing  # lazy: pulls no heavy deps, but keep startup lean

    pairing.login(base_url=args.base_url)
    if getattr(args, "no_serve", False):
        print(_t.dim("  (paired only — run `unitport up` when you want to connect)"))
        return 0
    # Stay connected right after login (design §10: login 完毕即保持联通状态). The
    # browser floating widget drives the machine from here; cmd stays available.
    from . import transport

    return transport.run(base_url=args.base_url)


def _cmd_up(args: argparse.Namespace) -> int:
    from . import transport  # lazy: imports websockets only on connect

    return transport.run(base_url=args.base_url)


def _cmd_status(_args: argparse.Namespace) -> int:
    cfg = _config.load_config()
    tok = None
    try:
        tok = _config.load_token()
    except UnitportError as exc:
        print(_t.bad(f"  token: ERROR ({exc})"))

    isaac = (cfg.get("installs", {}) or {}).get("isaac_lab", {}) or {}
    roots = (cfg.get("resource", {}) or {}).get("roots", []) or []

    print(_t.title(f"unitport v{__version__}"))
    print(f"  config dir : {_config.config_dir()}")
    print("  cloud      : " + _t.hl(_config.base_url(cfg)))
    print(f"  device_id  : {_config.get_or_create_device_id()}")
    if tok:
        print("  paired     : " + _t.good(f"yes (uid={tok.get('uid')})"))
        print(_t.dim(f"  token exp  : {tok.get('expires_at', '?')}"))
    else:
        print("  paired     : " + _t.warnc("no  (run `unitport login`)"))
    # Where the token lives is a security fact the user is entitled to see: it
    # also unlocks their bound SSH credentials, and on a machine with no
    # credential store we are quietly weaker. Say which it is (§15.11).
    from . import secretstore as _ss

    where = _config.token_backend()
    print("  token store: " + (_t.warnc(where) if _ss.backend() == "file" else _t.good(where)))
    isaac_py = isaac.get("python")
    print("  isaac py   : " + (_t.good(isaac_py) if isaac_py else _t.warnc("(not set - `unitport config isaac-autodetect`)")))
    print("  resource   : " + (_t.good(f"{len(roots)} root(s)") if roots else _t.dim("0 root(s)")))
    from . import compileshim as _cs

    cs = _cs.status(cfg)
    if cs["available"]:
        print("  compile    : " + _t.good("cloud") + _t.dim(f"  (+ dev-fallback wired: backend={cs['backend_dir']})"))
    else:
        print("  compile    : " + _t.good("cloud") + _t.dim("  (canvas compiles in the cloud; helper consumes env_cfg.source)"))
    return 0


# Engine install blocks the CLI can set. isaac_lab is the only TRAINING backend
# (SB3/MuJoCo training is retired); `mujoco` is the sim2sim review interpreter.
_ENGINE_FIELD_ACTIONS = {
    "isaac-python": ("isaac_lab", "python"),
    "isaac-launcher": ("isaac_lab", "launcher"),
    "isaac-path": ("isaac_lab", "isaac_lab_path"),
    "mujoco-python": ("mujoco", "python"),
}


def _cmd_config(args: argparse.Namespace) -> int:
    action = args.config_action
    if action == "show" or action is None:
        print(json.dumps(_config.load_config(), indent=2, ensure_ascii=False))
        return 0
    if action in _ENGINE_FIELD_ACTIONS:
        engine, field = _ENGINE_FIELD_ACTIONS[action]
        _config.set_engine_field(engine, field, args.path)
        print(_t.good(f"  {engine}.{field} set: {args.path}"))
        return 0
    if action == "workspace":
        _config.set_workspace(args.path)
        print(_t.good(f"  workspace set: {args.path}"))
        return 0
    if action == "cloudflared":
        # Escape hatch for the "the daemon's PATH isn't my terminal's PATH" case
        # (§15.8): pin the binary explicitly rather than debug environments.
        import os

        if not os.path.isfile(args.path):
            print(_t.bad(f"  no file at {args.path}"))
            return 1
        _config.set_tool("cloudflared", args.path)
        print(_t.good(f"  cloudflared pinned: {args.path}"))
        return 0
    if action == "add-root":
        cfg = _config.add_resource_root(args.path)
        roots = cfg["resource"]["roots"]
        print(_t.good(f"  resource roots ({len(roots)}): {', '.join(roots)}"))
        return 0
    if action == "isaac-autodetect":
        found = _caps.discover_isaac()
        did = 0
        for field, key in (("python", "python"), ("launcher", "launcher"), ("isaac_lab_path", "isaac_lab_path")):
            if found.get(field):
                _config.set_engine_field("isaac_lab", key, found[field])
                print(_t.good(f"  isaac_lab.{key} = {found[field]}"))
                did += 1
        if found.get("workspace"):
            _config.set_workspace(found["workspace"])
            print(_t.good(f"  workspace = {found['workspace']}"))
            did += 1
        if found.get("compile_python"):
            _config.set_compile_field("python", found["compile_python"])
            print(_t.good(f"  compile.python = {found['compile_python']}  (numpy+mujoco)"))
            did += 1
        if not did:
            print(_t.warnc("  no Isaac Sim install auto-detected. Set it manually:"))
            print("    " + _t.hl("unitport config isaac-python <.../python.exe>"))
            print("    " + _t.hl("unitport config isaac-launcher <.../il_train_launcher.py>"))
            return 1
        print(_t.dim(f"  ({did} field(s) set. Run `unitport doctor` to verify, then `unitport up`.)"))
        return 0
    if action in ("compile-backend", "compile-userdir", "compile-repo", "compile-python", "finalize-python"):
        field = {"compile-backend": "backend_dir", "compile-userdir": "user_config_dir", "compile-repo": "repo_dir", "compile-python": "python", "finalize-python": "finalize_python"}[action]
        _config.set_compile_field(field, args.path)
        print(_t.good(f"  compile.{field} set: {args.path}"))
        return 0
    if action == "base-url":
        _config.set_base_url(args.url)
        print(_t.good(f"  cloud base_url set: {args.url}"))
        return 0
    print(_t.bad(f"unknown config action: {action}"), file=sys.stderr)
    return 2


def _cmd_doctor(_args: argparse.Namespace) -> int:
    return _doctor.run()


def _cmd_capabilities(args: argparse.Namespace) -> int:
    manifest = _caps.build_manifest()
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def _cmd_logout(_args: argparse.Namespace) -> int:
    from . import pairing

    pairing.logout()
    print(_t.good("  logged out (helper token cleared)."))
    return 0


def _cmd_tunnel_test(args: argparse.Namespace) -> int:
    """Exercise ONLY the Cloudflare Access transport, with timings and whatever
    cloudflared printed. Added because "Transport ✗" in the canvas told nobody
    anything: this separates "cloudflared missing / not logged in / tunnel never
    listened" from "the tunnel is fine and the credential is wrong", without
    needing a credential at all."""
    import socket
    import time

    from . import ssh

    exe = ssh.find_cloudflared()
    print(_t.title(f"cloudflared transport test → {args.hostname}"))
    print("  binary     : " + (_t.good(exe) if exe else _t.bad("NOT FOUND (PATH + known locations)")))
    if not exe:
        print(_t.dim("  pin it with: unitport config cloudflared <path>"))
        return 1
    t0 = time.time()
    try:
        tun = ssh.Tunnel(args.hostname)
    except Exception as exc:  # noqa: BLE001 - this command's whole job is to print it
        print("  tunnel     : " + _t.bad("FAILED"))
        print(_t.dim(f"    {exc}"))
        return 1
    print("  local port : " + _t.hl(str(tun.port)))
    print("  listening  : " + _t.good(f"yes, after {time.time() - t0:.2f}s"))
    try:
        c = socket.create_connection(("127.0.0.1", tun.port), 20)
        c.settimeout(15)
        banner = (c.recv(128) or b"").decode("utf-8", "replace").strip()
        c.close()
        print("  ssh banner : " + (_t.good(banner) if banner.startswith("SSH-") else _t.warnc(banner or "(empty)")))
    except Exception as exc:  # noqa: BLE001
        print("  ssh banner : " + _t.bad(f"no banner ({exc})"))
        print(_t.dim(f"    cloudflared said: {tun.log_tail() or '(nothing)'}"))
        tun.close()
        return 1
    if tun.log_tail():
        print(_t.dim(f"  cloudflared: {tun.log_tail(3)}"))
    tun.close()
    print(_t.good("  transport OK — if Test connection still fails, the layer is auth or runtime."))
    return 0


def _cmd_forget_host(args: argparse.Namespace) -> int:
    """Un-pin a remembered SSH host key (§15.4 TOFU). Only run this when YOU
    rebuilt / re-provisioned the box — the whole value of pinning is that an
    unexplained key change stops the connection before the password is sent."""
    from . import ssh

    if ssh.forget_host(args.host, args.port):
        print(_t.good(f"  forgot the pinned host key for {args.host}:{args.port} — it will be re-pinned on the next connect."))
    else:
        print(_t.dim(f"  no pinned host key stored for {args.host}:{args.port} (nothing to do)."))
    return 0


def _cmd_finalize(args: argparse.Namespace) -> int:
    """Manually finalize an existing trained run dir into a policy bundle
    (onnx + DeployContract + manifest). Verifies S1 without retraining."""
    from pathlib import Path

    from . import finalize as _finalize
    from . import finalizeshim as _fs

    cfg = _config.load_config()
    st = _fs.status(cfg)
    print(_t.title("finalize (S1 policy export)"))
    print("  payload         : " + (_t.good(st.get("payload_root")) if st.get("payload_root") else _t.bad("MISSING from this install")))
    print("  finalize python : " + (_t.good(st.get("finalize_python")) if st.get("finalize_python") else _t.bad("NOT found (torch+onnxruntime+PyYAML)")))
    if not st.get("available"):
        print(_t.bad("  policy export not available: " + (st.get("reason") or "reason not reported")))
        print("    " + _t.hl("unitport config finalize-python <.../python.exe with torch+onnxruntime+PyYAML>"))
        return 1
    run_dir = Path(args.run_dir).expanduser()
    if not run_dir.is_dir():
        print(_t.bad(f"  run dir not found: {run_dir}"), file=sys.stderr)
        return 2
    # Name precedence: --name > the run's own spec (the Export node's Bundle
    # Name, captured at dispatch) > the run id. The run's spec comes SECOND
    # because a hand-run finalize is usually a repair of that same run.
    spec: dict = {}
    try:
        import json as _json

        _sj = run_dir / "spec.json"
        if _sj.is_file():
            spec = _json.loads(_sj.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001 - advisory
        spec = {}
    name = args.name or str(spec.get("bundle_name") or "").strip() or (run_dir.name + "-policy")
    try:
        report = _fs.finalize_run(run_dir, bundle_name=name, version=args.version, overwrite=True, cfg=cfg)
    except UnitportError as exc:
        print(_t.bad(f"  finalize failed: {exc}"), file=sys.stderr)
        return 1
    payload = _finalize.build_policy_results(
        report, run_id=run_dir.name, backend="isaac_lab", spec=spec
    )
    man = payload["manifest"]
    # Persist it, or this whole command is a no-op as far as the user's library
    # is concerned: the browser learns about an exported policy ONLY by reading
    # policy_results.json back out of the run dir on the next `sync-runs`
    # (results.py:160). Without this, `unitport finalize` rebuilt the bundle on
    # disk and it stayed invisible — which is the exact situation this command
    # exists to get someone out of.
    try:
        import json as _json

        (run_dir / "policy_results.json").write_text(
            _json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(_t.dim("  policy_results.json written — it registers on the canvas's next sync"))
    except OSError as exc:
        print(_t.bad(f"  could not write policy_results.json: {exc} — the canvas will not see this bundle"),
              file=sys.stderr)
        return 1
    print(_t.good(f"  policy bundle → {report['bundle_dir']}"))
    print(_t.good(f"  name          → {man.get('name')}"))
    print(_t.dim(f"  files: {', '.join(report.get('files') or [])}"))
    p = man["payload"]
    print(f"  obs_dim={p.get('obs_dim')} action_dim={p.get('action_dim')} "
          f"decimation={p.get('decimation')} format={p.get('policy_format')} sku={p.get('robot_sku')}")
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="unitport",
        description="UnitPort local helper — headless daemon (canvas is the remote control).",
    )
    p.add_argument("-V", "--version", action="version", version=f"unitport {__version__}")
    sub = p.add_subparsers(dest="command")

    sp = sub.add_parser("login", help="browser-approve device pairing (C10), then stay connected")
    sp.add_argument("--base-url", default=None, help="override cloud base URL")
    sp.add_argument("--no-serve", action="store_true", help="pair only; don't stay connected afterward")
    sp.set_defaults(func=_cmd_login)

    for name in ("up", "serve"):
        sp = sub.add_parser(name, help="dial out to the relay and serve the fixed verb set")
        sp.add_argument("--base-url", default=None, help="override cloud base URL")
        sp.set_defaults(func=_cmd_up)

    sp = sub.add_parser("status", help="connection / config / paired-account summary")
    sp.set_defaults(func=_cmd_status)

    sp = sub.add_parser("config", help="declare engine interpreters + resource roots")
    csub = sp.add_subparsers(dest="config_action")
    csub.add_parser("show", help="print effective config")
    for act, helptext in (
        ("isaac-python", "Isaac Sim venv python.exe"),
        ("isaac-launcher", "path to il_train_launcher.py"),
        ("isaac-path", "Isaac Lab root (subprocess cwd)"),
        ("mujoco-python", "MuJoCo probe python (sim2sim review, not training)"),
        ("workspace", "workspace root (Isaac: under PROJECTS_DIR)"),
        ("add-root", "add a resource scan root"),
        ("compile-backend", "web repo backend/ dir (local canvas compile)"),
        ("compile-userdir", "baked robot data dir (registers/robots_custom.json)"),
        ("compile-python", "interpreter for compiling env-cfg (needs numpy+mujoco)"),
        ("finalize-python", "interpreter for policy export (needs torch+mujoco)"),
        ("cloudflared", "cloudflared binary (Cloudflare Access transport)"),
    ):
        cp = csub.add_parser(act, help=helptext)
        cp.add_argument("path", help="filesystem path")
    csub.add_parser("isaac-autodetect", help="auto-find + set Isaac python/launcher/path in one shot")
    cp = csub.add_parser("base-url", help="set cloud base URL")
    cp.add_argument("url", help="e.g. https://svc.unitport.ai")
    sp.set_defaults(func=_cmd_config)

    sp = sub.add_parser("doctor", help="fail-loud self-check")
    sp.set_defaults(func=_cmd_doctor)

    sp = sub.add_parser("capabilities", help="print the capability manifest (debug)")
    sp.set_defaults(func=_cmd_capabilities)

    sp = sub.add_parser("logout", help="clear the stored helper token")
    sp.set_defaults(func=_cmd_logout)

    sp = sub.add_parser("finalize", help="export a trained run dir into a policy bundle (S1)")
    sp.add_argument("run_dir", help="the run directory (contains model_*.pt + params/env.yaml)")
    sp.add_argument("--name", default=None,
                    help="bundle name (default: the run's own Export-node name, else <run>-policy)")
    sp.add_argument("--version", default="v1", help="bundle version")
    sp.set_defaults(func=_cmd_finalize)

    sp = sub.add_parser("tunnel-test", help="test ONLY the Cloudflare Access transport to a hostname")
    sp.add_argument("hostname", help="the Access hostname, e.g. ssh.example.com")
    sp.set_defaults(func=_cmd_tunnel_test)

    sp = sub.add_parser(
        "forget-host",
        help="un-pin a cloud server's SSH host key after you legitimately rebuilt it",
    )
    sp.add_argument("host", help="the server host as registered in Settings → Cloud Docker")
    sp.add_argument("--port", type=int, default=22)
    sp.set_defaults(func=_cmd_forget_host)

    return p


def main(argv=None) -> int:
    _t.setup_stdout()   # before ANY output: see term.setup_stdout
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except UnitportError as exc:
        print(_t.bad(f"error: {exc}"), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n" + _t.dim("aborted."), file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
