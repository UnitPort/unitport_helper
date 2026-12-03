# -*- coding: utf-8 -*-
"""Least-privilege enforcement for bundle consumption (C11 §7, LH-D4).

Two hard boundaries, both fail-loud:

  * **Own-canvas provenance** — a ``receive-bundle`` is accepted ONLY if its
    provenance owner uid equals the paired account uid. (Defense in depth: the
    relay DO already authenticates both link ends as the same uid, so a bundle
    can only arrive from a same-account control session; this re-checks the
    field anyway. Cryptographic bundle signing is OLH3, deferred.)
  * **Registered-root asset resolution** — a ``helper://`` path must resolve to a
    real location INSIDE a declared ``resource_roots`` entry. Symlink / ``..``
    escapes are rejected (RS-8 doctrine).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .errors import SecurityError

HELPER_SCHEME = "helper://"


def assert_own_canvas(owner_uid: str, paired_uid: str) -> None:
    """Reject a bundle whose owner is not the paired account."""
    if not owner_uid:
        raise SecurityError("bundle provenance missing owner_uid — refusing (own-canvas rule)")
    if not paired_uid:
        raise SecurityError("helper is not paired to an account — refusing bundle")
    if owner_uid != paired_uid:
        raise SecurityError(
            f"bundle owner_uid {owner_uid!r} != paired uid {paired_uid!r} — "
            "helper runs ONLY bundles from the user's own canvas (C11 §7)"
        )


def resolve_helper_uri(uri: str, resource_roots: Iterable[str]) -> Path:
    """Resolve a ``helper://<path>`` asset URI to a real path, enforcing that it
    lands inside one of ``resource_roots``. Fail loud on escape / unknown scheme.
    """
    if not uri.startswith(HELPER_SCHEME):
        raise SecurityError(f"not a helper:// URI: {uri!r}")
    raw = uri[len(HELPER_SCHEME):]
    if not raw:
        raise SecurityError("empty helper:// path")
    roots = [Path(r).expanduser().resolve() for r in resource_roots]
    if not roots:
        raise SecurityError("no resource_roots declared — cannot resolve helper:// (run `unitport config add-root`)")
    target = Path(raw).expanduser()
    # Resolve symlinks/.. to a canonical path, then require containment.
    resolved = target.resolve()
    for root in roots:
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        if not resolved.exists():
            raise SecurityError(f"helper:// asset does not exist: {resolved}")
        return resolved
    raise SecurityError(
        f"helper:// path escapes registered roots ({uri!r}); "
        f"declared roots: {[str(r) for r in roots]}"
    )
