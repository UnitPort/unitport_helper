# # UnitPort — Local GPU Connector for Robot Learning

[![PyPI](https://img.shields.io/pypi/v/unitport.svg)](https://pypi.org/project/unitport/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

`unitport` is a headless daemon that connects your own GPU machine — a
workstation or a cloud server you control — to the [UnitPort](https://unitport.ai)
cloud canvas. You build a robot-learning project in the browser; the helper runs
the training on your hardware with Isaac Lab and reports back. It has no GUI:
the canvas is the remote control, and the helper only prints to its terminal.

## What it is (and is not)

- **It is** an outbound-only WebSocket agent with a fixed set of verbs: report
  this machine's capabilities, publish an index of local assets, receive a
  training bundle from your own canvas, start / stop a run, stream progress and
  logs, push results back, and run a local MuJoCo review of a trained policy.
- **It is not** a remote shell. The cloud cannot send an arbitrary command —
  only the fixed verbs, only from a session paired to the **same account**, and
  only bundles that originate from that account's own canvas. Local files are
  reachable only under the resource roots you register.
- No inbound port is opened. The helper dials out to the relay; nothing dials in.

## Install

```
pip install -U unitport
```

Python 3.9+, Windows and Linux. Runtime dependencies: `websockets`, `paramiko`
(SSH to a bound cloud server; imported lazily) and, on Python < 3.11, `tomli`.
Everything else is the standard library.

Training needs an Isaac Lab installation on the same machine (Isaac Lab 2.3.x
or 3.0). The training launcher ships inside the wheel, so nothing else from
UnitPort has to be installed.

## Quick start

```
unitport login          # opens the browser to approve this device, then stays connected
unitport doctor         # self-check: interpreters, dependencies, cloud, token
```

After pairing, open your project on the canvas and pick this machine as the run
target. Later sessions only need `unitport up`.

**Keep the terminal window open.** Before a run from the canvas starts on this
machine, and before the canvas changes which programs the helper launches, the
helper asks in this window: type `y` and press Enter to allow it. Anything else,
or no answer within 3 minutes, refuses it. A helper started without a terminal
(redirected input, a background service) refuses every such request.

## Commands

| Command | Purpose |
|---|---|
| `unitport login` | Pair this device with your account in the browser, then stay connected (`--no-serve` to pair only) |
| `unitport up` (alias `serve`) | Connect to the relay and serve the fixed verb set |
| `unitport status` | Connection, run state, paired account and config summary |
| `unitport config …` | Set engine interpreters, resource roots and the cloud URL (`unitport config show` prints the effective config) |
| `unitport config isaac-autodetect` | Find and set the Isaac Lab interpreter, launcher and path in one step |
| `unitport doctor` | Fail-loud self-check |
| `unitport capabilities` | Print the capability manifest the helper reports |
| `unitport finalize <run_dir>` | Export a trained run directory into a policy bundle |
| `unitport logout` | Remove the stored helper token |
| `unitport tunnel-test <host>` / `unitport forget-host <host>` | Test the Cloudflare Access transport to a cloud server / un-pin a rebuilt server's SSH host key |

There are deliberately no local `train` / `pull` / `push` commands: those are
remote verbs, triggered from the canvas.

## Configuration

| Item | Where |
|---|---|
| Config directory | `%APPDATA%\unitport\` on Windows; `$XDG_CONFIG_HOME/unitport/` or `~/.config/unitport/` on POSIX. Override with `UNITPORT_HOME`. |
| `config.toml` | Cloud base URL, engine interpreter paths, resource roots, workspace. Human-editable; also written by `unitport config`. |
| Helper token | The OS credential store (Windows Credential Manager / macOS Keychain / Secret Service), with a `token.json` file fallback (`chmod 600` on POSIX). Never printed, never logged. |
| `device.json` | The persistent, non-secret device id. |

Environment variables:

| Variable | Effect |
|---|---|
| `UNITPORT_HOME` | Use this directory instead of the OS config directory |
| `UNITPORT_BASE_URL` | Override the cloud relay URL (default `https://relay.unitport.ai`) |
| `UNITPORT_NO_UPDATE_CHECK=1` | Skip the start-up check for a newer release |
| `NO_COLOR` / `UNITPORT_NO_COLOR` | Plain terminal output |
| `UNITPORT_SECRET_BACKEND=file` | Keep the token in the file store instead of the OS credential store |

## Repository layout

```
unitport/                  the helper package (CLI, pairing, transport, verbs, runner, local review)
unitport/remote_payload/   the Isaac Lab training launcher and its import closure, shipped in the wheel
  third_party/             unmodified BSD-3-Clause code (rsl-rl, Isaac Lab rl config), licences alongside
tests/                     pytest suite
```

`unitport/remote_payload/` is generated from the UnitPort platform sources and
fingerprinted (`_payload_contract.json`, `unitport/_payload_release.json`):
the launcher that compiled a bundle must be the launcher that runs it, so
changes to it are made upstream and regenerated rather than edited here.

## Development

```
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m pytest
```

The suite needs no GPU, Isaac Lab or cloud account. A few tests check this
package against contract files that live in the UnitPort platform repository
(the relay's verb list, shared protocol fixtures); outside it they are reported
as skipped with the missing path.

Build a release with `python -m build`.

## Security

Please report vulnerabilities privately — see [SECURITY.md](SECURITY.md).

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party
code under `unitport/remote_payload/third_party/` keeps its own BSD-3-Clause
licence.
