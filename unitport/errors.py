# -*- coding: utf-8 -*-
"""Fail-loud exception hierarchy (design §7 red line, §7 fail-loud doctrine).

Every failure path in the helper raises one of these — we never silently
degrade or produce a half-baked result (mirrors ``export_chain_design.md``
doctrine). ``SecurityError`` in particular is the least-privilege boundary
(C11 §7): unknown verb / unregistered path / provenance mismatch / cross-account
must all surface as a hard error, never a quiet skip.
"""

from __future__ import annotations


class UnitportError(Exception):
    """Base class for all helper errors."""


class ConfigError(UnitportError):
    """Malformed / missing / unwritable configuration."""


class PairingError(UnitportError):
    """Device pairing / token acquisition or refresh failed (C10)."""


class TransportError(UnitportError):
    """Outbound WebSocket link / relay handshake failed (LH-D2)."""


class ProtocolError(UnitportError):
    """Malformed envelope or protocol-level violation (§2 framing)."""


class SecurityError(UnitportError):
    """Least-privilege red line violation (C11 §7).

    Raised for: unknown/unauthorized verb, unregistered asset path (root
    escape), bundle provenance mismatch, or a cross-account session. These are
    responsibility boundaries — always fail loud, never degrade.
    """


class CapabilityError(UnitportError):
    """A required local capability (interpreter, baked data, GPU) is absent
    where it is *required* (as opposed to merely probed and reported absent)."""


class RunError(UnitportError):
    """Training subprocess launch / lifecycle failure (§9)."""


class RemoteError(RunError):
    """Remote (SSH) execution on a bound cloud server failed (§15, LH-D7):
    connect / auth / SFTP / remote launch. A subclass of RunError so existing
    run-failure handling still catches it, but distinguishable in tests and logs."""


# The doctor reports WHICH LAYER broke, so the layer has to be part of the error
# rather than something guessed from its wording. Sniffing substrings out of a
# message ("does it contain 'auth'?") is what produced the bug where a tunnel
# failure was reported as BOTH transport and auth failing — two independent
# faults where there was one, and the second one never even ran.
class RemoteTransportError(RemoteError):
    """Could not establish a channel to the box at all: no cloudflared, the
    tunnel never came up, TCP refused/timed out. Nothing was authenticated."""


class RemoteAuthError(RemoteError):
    """A channel was established but the credential was not accepted — or was
    deliberately not offered (a changed host key stops before authentication)."""


class VerbError(UnitportError):
    """A recognized verb could not be handled (bad payload, or handler not yet
    wired for the current build phase). Distinct from ``SecurityError`` (which is
    for verbs that must never be handled at all)."""
