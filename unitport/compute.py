# -*- coding: utf-8 -*-
"""Compute-target credential client (§15.3, C12).

The helper never stores SSH credentials itself. When it needs to reach a bound
cloud server it asks the relay for the decrypted credential over an authenticated
HTTPS call (`GET /compute/targets/{id}/secret`, helper-access token as Bearer).
The relay verifies the token, checks the target belongs to this account, decrypts
with the server-only key, and returns it. We hold the plaintext only for the life
of the SSH connect and never write it to disk.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

from . import __version__
from . import config as _config
from .errors import RemoteError

_UA = f"unitport-helper/{__version__}"


def _access_token() -> str:
    tok = _config.load_token()
    if not tok or not tok.get("access_token"):
        raise RemoteError("not paired — run `unitport login` on this machine first")
    return str(tok["access_token"])


def _get_json(url: str, token: str, timeout: int = 20) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": _UA, "Authorization": f"Bearer {token}"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8") or "{}"
        return json.loads(raw)


def fetch_target_secret(target_id: str, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return {host, port, username, auth_type, secret} for one target. Refreshes
    the helper token once on a 401 (the access token is short-lived), then fails
    loud — the caller (runner/doctor) must never proceed without real creds."""
    if not target_id:
        raise RemoteError("no compute target id given")
    base = _config.base_url(cfg).rstrip("/")
    url = f"{base}/compute/targets/{urllib.parse.quote(str(target_id))}/secret"

    token = _access_token()
    try:
        return _validate(_get_json(url, token))
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            # Access token likely expired — refresh once and retry.
            from . import pairing

            try:
                fresh = pairing.refresh(base)
                token = str(fresh.get("access_token") or "")
            except Exception as rexc:  # noqa: BLE001
                raise RemoteError(f"credential fetch unauthorized and token refresh failed: {rexc}") from exc
            try:
                return _validate(_get_json(url, token))
            except urllib.error.HTTPError as exc2:
                raise _http_error(exc2, target_id) from exc2
        raise _http_error(exc, target_id) from exc
    except urllib.error.URLError as exc:
        raise RemoteError(f"cannot reach the relay to fetch credentials: {exc.reason}") from exc
    except (TypeError, ValueError) as exc:
        raise RemoteError(f"bad credential response from relay: {exc}") from exc


def _http_error(exc: urllib.error.HTTPError, target_id: str) -> RemoteError:
    detail = ""
    try:
        body = json.loads(exc.read().decode("utf-8") or "{}")
        detail = body.get("message") or body.get("error") or ""
    except Exception:  # noqa: BLE001
        pass
    if exc.code == 404:
        return RemoteError(f"compute target {target_id!r} not found for this account")
    if exc.code == 403:
        return RemoteError("not allowed to use that compute target (not your account's)")
    if exc.code == 503:
        return RemoteError("cloud-server binding is not configured on the relay (COMPUTE_CRED_KEY / SUPABASE_SERVICE_KEY)")
    return RemoteError(f"credential fetch failed (HTTP {exc.code}): {detail}")


def _validate(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize the released credential.

    This whitelist is load-bearing in BOTH directions, and getting it wrong is
    silent: it once listed only host/port/username/auth_type/secret, so the
    execution shape the relay sends — transport / runtime / container_name /
    isaaclab_path (§15.8) — was dropped on the floor. Every connection then fell
    back to `transport='direct'` and dialled the public SSH port of a server that
    has none, timing out after 20s and reporting "transport failed". The server
    was configured correctly the whole time; the field never survived the trip.

    So: when a field is added to the release payload it MUST be added here too.
    `test_release_shape_survives_validate` pins that.
    """
    if not isinstance(data, dict) or not data.get("host") or not data.get("secret"):
        raise RemoteError("relay returned an incomplete credential")
    out = {
        "host": data["host"],
        "port": int(data.get("port") or 22),
        "username": data.get("username") or "root",
        "auth_type": data.get("auth_type") or "ssh-pass",
        "secret": data["secret"],
        # Execution shape. Defaults match the DB defaults so an older relay
        # (which does not send them) still behaves exactly as before.
        "transport": data.get("transport") or "direct",
        "runtime": data.get("runtime") or "native",
        "container_name": data.get("container_name") or "",
        "isaaclab_path": data.get("isaaclab_path") or "",
    }
    return out
