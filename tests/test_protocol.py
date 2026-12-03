import pytest

from unitport import protocol
from unitport.errors import ProtocolError, SecurityError
from unitport.protocol import Verb


def test_envelope_roundtrip():
    env = protocol.make_req(Verb.RECEIVE_BUNDLE, id="1", payload={"a": 1}, run_id="r1")
    raw = protocol.dumps(env)
    back = protocol.parse_envelope(raw)
    assert back["verb"] == Verb.RECEIVE_BUNDLE
    assert back["run_id"] == "r1"
    assert back["kind"] == protocol.KIND_REQ
    assert back["v"] == protocol.PROTOCOL_VERSION


def test_parse_rejects_garbage():
    with pytest.raises(ProtocolError):
        protocol.parse_envelope("not json")
    with pytest.raises(ProtocolError):
        protocol.parse_envelope("[]")  # not an object
    with pytest.raises(ProtocolError):
        protocol.parse_envelope('{"v":999,"kind":"req"}')  # bad version


def test_gate_allows_cloud_to_helper_verb():
    env = protocol.make_req(Verb.RECEIVE_BUNDLE, id="1")
    assert protocol.assert_inbound_allowed(env) == Verb.RECEIVE_BUNDLE


def test_gate_rejects_unknown_verb():
    env = protocol.make_req("rm -rf /", id="1")
    with pytest.raises(SecurityError):
        protocol.assert_inbound_allowed(env)


def test_gate_rejects_wrong_direction_verb():
    # The cloud must not be able to *invoke* a helper→cloud-only verb.
    env = protocol.make_req(Verb.REPORT_CAPABILITIES, id="1")
    with pytest.raises(SecurityError):
        protocol.assert_inbound_allowed(env)


def test_gate_lets_responses_through():
    env = protocol.make_res(id="1", payload={"ok": True})
    assert protocol.assert_inbound_allowed(env) == ""


def test_gate_rejects_missing_verb_on_req():
    env = protocol.make_envelope(protocol.KIND_REQ, id="1")
    with pytest.raises(SecurityError):
        protocol.assert_inbound_allowed(env)


def test_relay_allowlist_mirrors_python():
    """The edge gate (workers/relay/src/protocol.ts) must mirror this module's
    verb partitions exactly (C11) — they are hand-kept in two languages and
    used to drift silently."""
    import re
    from pathlib import Path

    ts = Path(__file__).resolve().parents[2] / "workers" / "relay" / "src" / "protocol.ts"
    if not ts.exists():
        pytest.skip("relay source not checked out")
    src = ts.read_text(encoding="utf-8")

    def extract(name):
        m = re.search(name + r"\s*=\s*new Set\(\[(.*?)\]\)", src, re.S)
        assert m, f"{name} not found in protocol.ts"
        return frozenset(re.findall(r'"([^"]+)"', m.group(1)))

    assert extract("CLOUD_TO_HELPER") == protocol.CLOUD_TO_HELPER
    assert extract("HELPER_TO_CLOUD") == protocol.HELPER_TO_CLOUD
    assert extract("BIDIRECTIONAL") == protocol.BIDIRECTIONAL
