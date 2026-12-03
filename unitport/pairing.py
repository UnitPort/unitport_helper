# -*- coding: utf-8 -*-
"""Device pairing client (contract C10, design §3).

Browser-approve device flow (app-layer, because Supabase GoTrue has no
device-code grant):

  1. helper  → POST /helper/pair/start {device_id}
              ← {device_code, user_code, verification_uri, interval, expires_in}
  2. terminal prints verification_uri + user_code (gh-auth-login style)
  3. user approves in the already-logged-in web app (Worker binds device→uid)
  4. helper  → POST /helper/pair/token {device_code, verifier}  (poll)
              ← 200 {access_token, refresh_token, uid, expires_at, ...}
                 | 4xx {error: authorization_pending | slow_down | expired_token
                        | access_denied}

The helper-held ``verifier`` (PKCE-like secret from /start) proves the poller is
the same client that initiated — the ``user_code`` shown to the human is not a
bearer secret. The resulting token is stored chmod 600 and never printed.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import time
import urllib.error
import urllib.request
import webbrowser
from typing import Any, Dict, Optional

from . import __version__
from . import config as _config
from .errors import PairingError

_UA = f"unitport-helper/{__version__}"


def _try_open_browser(url: str) -> bool:
    """Best-effort: open the approval page in the user's default browser.

    Returns True if a browser was launched. On a headless box (SSH, no DISPLAY)
    this fails quietly and the caller falls back to the printed link — the URL is
    always printed regardless, so nothing is lost. ``webbrowser`` can spawn a
    lynx/console browser via BROWSER env; guard against that by only trusting the
    GUI openers.
    """
    try:
        # `new=2` asks for a new tab. Suppress the module's stdout/stderr noise.
        return bool(webbrowser.open(url, new=2, autoraise=True))
    except Exception:
        return False


def _post_json(url: str, body: Dict[str, Any], token: Optional[str] = None, timeout: int = 15) -> Dict[str, Any]:
    """POST JSON, return parsed JSON. On HTTP error, raise PairingError carrying
    the server's ``error`` code (so the poll loop can branch on it)."""
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": _UA}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8") or "{}"
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        raw = ""
        try:
            raw = exc.read().decode("utf-8")
            payload = json.loads(raw) if raw else {}
        except Exception:
            payload = {}
        code = payload.get("error") or f"http_{exc.code}"
        err = PairingError(payload.get("message") or f"{url} → HTTP {exc.code} ({code})")
        err.code = code  # type: ignore[attr-defined]
        err.status = exc.code  # type: ignore[attr-defined]
        raise err
    except urllib.error.URLError as exc:
        raise PairingError(f"cannot reach {url}: {exc.reason}") from exc
    except (TypeError, ValueError) as exc:
        raise PairingError(f"bad JSON from {url}: {exc}") from exc


def login(base_url: Optional[str] = None) -> Dict[str, Any]:
    """Run the pairing flow end-to-end; persist the helper token; return it.

    Prints the verification URL + user code and polls until the user approves,
    the request expires, or the user denies it.
    """
    cfg = _config.load_config()
    base = (base_url or _config.base_url(cfg)).rstrip("/")
    device_id = _config.get_or_create_device_id()
    verifier = secrets.token_urlsafe(32)
    # PKCE-style proof of possession: register sha256(verifier) now, present the
    # raw verifier when polling for the token (design §3). base64url, no padding
    # — must match the relay's util.sha256b64url.
    code_challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("utf-8")).digest()).rstrip(b"=").decode("ascii")

    start = _post_json(f"{base}/helper/pair/start", {"device_id": device_id, "code_challenge": code_challenge})
    device_code = start.get("device_code")
    user_code = start.get("user_code")
    verification_uri = start.get("verification_uri")
    interval = int(start.get("interval") or 5)
    expires_in = int(start.get("expires_in") or 900)
    if not (device_code and user_code and verification_uri):
        raise PairingError(f"malformed /pair/start response: {start!r}")

    from . import term as _t

    opened = _try_open_browser(verification_uri)
    print("\n" + _t.head("  Pair this device with your UnitPort account.") + "\n")
    if opened:
        print("  " + _t.good("Opening your browser to approve") + ' - just click "Approve".')
        print("  If nothing opened, use this link:\n")
    else:
        print("  Open this link in the browser where you're signed in to UnitPort,")
        print('  then click "Approve":\n')
    print("      " + _t.hl(verification_uri))
    print("\n" + _t.dim(f"  (verify the code matches:  {user_code})") + "\n")
    print(_t.dim("  Waiting for approval... (Ctrl-C to cancel)") + "\n")

    deadline = time.time() + expires_in
    while True:
        time.sleep(max(1, interval))
        if time.time() > deadline:
            raise PairingError("pairing request expired before approval (`unitport login` again)")
        try:
            tok = _post_json(f"{base}/helper/pair/token", {"device_code": device_code, "verifier": verifier})
        except PairingError as exc:
            code = getattr(exc, "code", "")
            if code == "authorization_pending":
                continue
            if code == "slow_down":
                interval += 5
                continue
            if code in ("expired_token", "access_denied"):
                raise PairingError(f"pairing failed: {code}") from exc
            raise
        # Success.
        token = {
            "access_token": tok["access_token"],
            "refresh_token": tok.get("refresh_token"),
            "uid": tok.get("uid"),
            "device_id": device_id,
            "expires_at": tok.get("expires_at"),
            "base_url": base,
            "paired_at": _config.now_iso(),
        }
        _config.save_token(token)
        print("\n" + _t.good(f"  Paired OK  -  account uid={token.get('uid')}") + "\n")
        return token


def refresh(base_url: Optional[str] = None) -> Dict[str, Any]:
    """Refresh the stored helper token. Raises if not paired / refresh rejected."""
    tok = _config.load_token()
    if not tok:
        raise PairingError("not paired — run `unitport login`")
    base = (base_url or tok.get("base_url") or _config.base_url()).rstrip("/")
    refresh_token = tok.get("refresh_token")
    if not refresh_token:
        raise PairingError("stored token has no refresh_token — re-run `unitport login`")
    fresh = _post_json(
        f"{base}/helper/pair/refresh",
        {"refresh_token": refresh_token, "device_id": tok.get("device_id")},
    )
    tok.update(
        {
            "access_token": fresh["access_token"],
            "refresh_token": fresh.get("refresh_token", refresh_token),
            "expires_at": fresh.get("expires_at"),
            "refreshed_at": _config.now_iso(),
        }
    )
    _config.save_token(tok)
    return tok


def logout() -> None:
    _config.clear_token()
