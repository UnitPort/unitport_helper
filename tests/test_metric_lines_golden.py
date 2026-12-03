"""The helper's stdout parser, against the golden BOTH parsers answer to.

See protocol/metric_lines.json for why a shared fixture rather than "keep the
regexes in sync": the other implementation is JavaScript in the browser
(shared/unitport-run.js.html::readLine), the two cannot import each other, and
the only thing that can hold them together is agreement about behaviour on real
lines.

This file asserts the PYTHON side. The JS side is asserted by the CDP run
harness against the same fixture.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

# The fixture lives in the web repo's protocol/ directory, beside
# agent_schema.json — it is a contract between two implementations, not a test
# resource belonging to either.
GOLDEN = Path(__file__).resolve().parents[2] / "protocol" / "metric_lines.json"


def _cases():
    if not GOLDEN.is_file():
        pytest.skip(f"golden not present at {GOLDEN}", allow_module_level=True)
    return json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]


def _parse(line: str):
    """Exactly the classification _emit_line performs, with the I/O left out.

    Kept as a transcription rather than a call into Runner._emit_line because
    that method emits and persists; what is under test is the decision, and a
    test that had to construct a Runner and a MaterializedRun would be pinning
    the plumbing instead.

    THE ORDER IS PART OF THE CONTRACT and is asserted by the fixture's own
    "the iteration header wins over the generic key:value rule" case.
    """
    from unitport import runner as R

    it = R._ITER_RE.search(line)
    if it:
        return {"kind": "progress", "iteration": int(it.group(1)), "total": int(it.group(2))}
    c = R._CMDMETRICS_RE.search(line)
    if c:
        return {"kind": "metric", "metric": R._parse_kv(c.group("body"))}
    f = R._FPS_RE.search(line)
    if f:
        return {"kind": "metric", "metric": {"fps": float(f.group(1))}}
    s = R._SHARE_RE.search(line)
    if s:
        return {"kind": "metric", "metric": {"share_status": s.group(1), "share_stage": int(s.group(2))}}
    d = R._DISC_ACC_RE.search(line)
    if d:
        return {"kind": "metric", "metric": {"accuracy_policy": float(d.group(1)),
                                            "accuracy_expert": float(d.group(2))}}
    m = R._METRIC_LINE_RE.match(line)
    if m:
        return {"kind": "metric", "metric": {m.group(1).strip(): R._num(m.group(2))}}
    return None


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c["line"][:48] or "<empty>")
def test_the_helper_reads_each_golden_line_the_way_both_sides_agreed(case):
    got = _parse(case["line"])
    want = case["expect"]
    if want is None:
        assert got is None, f"{case['line']!r} must not be read as telemetry, got {got}"
        return
    assert got is not None, f"{case['line']!r} should have been read as {want}"
    assert got["kind"] == want["kind"]
    if want["kind"] == "progress":
        assert (got["iteration"], got["total"]) == (want["iteration"], want["total"])
    else:
        assert {k: pytest.approx(v) for k, v in got["metric"].items()} == \
               {k: pytest.approx(v) for k, v in want["metric"].items()}


def test_the_emit_path_really_uses_these_rules():
    """The transcription above is only worth anything if _emit_line still routes
    through the same four expressions. Asserted against the SOURCE, because a
    fifth rule quietly added to _emit_line would leave every case above green
    while the two sides drifted."""
    import inspect

    from unitport import runner as R

    src = inspect.getsource(R.Runner._emit_line)
    for name in ("_ITER_RE", "_CMDMETRICS_RE", "_FPS_RE", "_SHARE_RE", "_DISC_ACC_RE", "_METRIC_LINE_RE"):
        assert name in src, f"_emit_line no longer uses {name} — this golden is stale"
