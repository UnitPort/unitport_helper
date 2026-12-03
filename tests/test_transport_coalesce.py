"""Telemetry coalescing (the log-flood link-drop fix): consecutive plain
tail-log frames merge into one; structured frames always pass 1:1."""

from unitport.transport import _is_plain_tail, coalesce_tail


def _tail(line, run_id="r1", **extra):
    return {"verb": "tail-logs", "run_id": run_id, "payload": {"line": line, **extra}}


def test_plain_runs_merge_in_order():
    out = coalesce_tail([_tail("a"), _tail("b"), _tail("c")])
    assert len(out) == 1
    assert out[0]["payload"]["line"] == "a\nb\nc"


def test_structured_frames_break_runs_and_pass_through():
    prog = _tail("iter", kind="progress")
    out = coalesce_tail([_tail("a"), prog, _tail("b"), _tail("c")])
    assert len(out) == 3
    assert out[0]["payload"]["line"] == "a"
    assert out[1] is prog
    assert out[2]["payload"]["line"] == "b\nc"


def test_done_and_other_verbs_never_merge():
    done = _tail("bye", done=True, status="completed")
    res = {"verb": "push-results", "run_id": "r1", "payload": {"checkpoint": "x"}}
    out = coalesce_tail([_tail("a"), done, res])
    assert len(out) == 3
    assert not _is_plain_tail(done) and not _is_plain_tail(res)


def test_different_runs_do_not_merge():
    out = coalesce_tail([_tail("a", "r1"), _tail("b", "r2")])
    assert len(out) == 2


def test_merge_does_not_mutate_originals():
    a, b = _tail("a"), _tail("b")
    coalesce_tail([a, b])
    assert a["payload"]["line"] == "a" and b["payload"]["line"] == "b"
