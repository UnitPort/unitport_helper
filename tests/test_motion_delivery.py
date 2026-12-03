# -*- coding: utf-8 -*-
"""AMP motion-clip delivery (training_design.md).

Every failure this module guards against belongs to the same family as the AMP
argv bug: the run FINISHES, exit 0, plausible metrics, wrong result. A clip that
silently vanished from the expert pool, a frame range applied to the wrong clip,
a truncated download — none of them raise anything by themselves. So the tests
below are mostly about what must NOT happen quietly.
"""

import hashlib
import io
import urllib.error
from pathlib import Path

import pytest

from unitport import motions, ssh
from unitport.bundle import MaterializedRun
from unitport.errors import RemoteError, RunError, SecurityError
from unitport.guards import LIVENESS_ALIVE, LIVENESS_DEAD, LIVENESS_UNKNOWN
from unitport.runner import Runner

DAY = 86400.0


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _ref(uri, url=None):
    r = {"uri": uri}
    if url:
        r["url"] = url
    return r


@pytest.mark.parametrize("field,want", [("sha256", "0" * 64), ("bytes", 99)])
@pytest.mark.parametrize("cached", [False, True])
def test_compiled_motion_version_is_checked_on_real_download_and_uri_cache(tmp_path, net, field, want, cached):
    body = b"COMPILED-MOTION"
    net.bodies["https://x/versioned"] = body
    good = dict(_ref("storage://user-data/u/web/motion.npy", "https://x/versioned"),
                sha256=_sha(body), bytes=len(body))
    bad = dict(good, **{field: want})
    with pytest.raises(motions.MotionError, match="compiled against"):
        motions.resolve_clips(([good] if cached else []) + [bad], run_dir=tmp_path)
    assert len(net.calls) == 1


@pytest.mark.parametrize("decl", [{"sha256": None}, {"sha256": ""}, {"sha256": "A" * 64},
                                 {"sha256": 7}, {"bytes": None}, {"bytes": True},
                                 {"bytes": 1.0}, {"bytes": 0}, {"bytes": -1}])
def test_invalid_compiled_version_declaration_refuses_before_transport(tmp_path, net, decl):
    with pytest.raises(motions.MotionError, match="motion reference"):
        motions.resolve_clips([dict(_ref("storage://u/w.npy", "https://x/unused"), **decl)], run_dir=tmp_path)
    assert net.calls == []


def test_matching_compiled_motion_versions_keep_duplicate_positions(tmp_path, net):
    body = b"EXACT-MOTION"
    net.bodies["https://x/exact"] = body
    ref = dict(_ref("storage://u/w.npy", "https://x/exact"), sha256=_sha(body), bytes=len(body))
    clips = motions.resolve_clips([ref, ref], run_dir=tmp_path)
    assert len(clips) == 2 and clips[0] == clips[1]
    assert clips[0].local_path.read_bytes() == body
    assert len(net.calls) == 1


def test_helper_local_motion_compares_compiled_version_with_source_bytes(tmp_path):
    source = tmp_path / "owned-motion.npy"
    source.write_bytes(b"LOCAL-VERSION")
    ref = {"uri": "helper://" + str(source), "sha256": _sha(source.read_bytes()), "bytes": source.stat().st_size}
    cfg = {"resource": {"roots": [str(tmp_path)]}}
    clips = motions.resolve_clips([ref], run_dir=tmp_path / "run", cfg=cfg)
    assert clips[0].local_path.read_bytes() == b"LOCAL-VERSION"
    source.write_bytes(b"NEW-VERSION")
    with pytest.raises(motions.MotionError, match="motion_resource_version_mismatch"):
        motions.resolve_clips([ref], run_dir=tmp_path / "run2", cfg=cfg)


def test_cached_motion_rechecks_file_bytes_instead_of_trusting_the_clip_record(tmp_path, net, monkeypatch):
    body = b"ORIGINAL"
    net.bodies.update({"https://x/a": body, "https://x/b": b"OTHER"})
    real = motions.urllib.request.urlopen
    def tamper(req, timeout=None):
        if req.full_url == "https://x/b":
            next((tmp_path / "_motions").glob("*/*.npy")).write_bytes(b"TAMPERED")
        return real(req, timeout=timeout)
    monkeypatch.setattr(motions.urllib.request, "urlopen", tamper)
    first = dict(_ref("storage://u/a.npy", "https://x/a"), sha256=_sha(body), bytes=len(body))
    with pytest.raises(motions.MotionError, match="motion_resource_version_mismatch"):
        motions.resolve_clips([first, _ref("storage://u/b.npy", "https://x/b"), first], run_dir=tmp_path)


def test_bypassing_expected_version_checks_would_accept_wrong_cached_bytes(tmp_path, net, monkeypatch):
    body = b"TRUE-MOTION"
    net.bodies["https://x/mutant"] = body
    ref = _ref("storage://u/w.npy", "https://x/mutant")
    monkeypatch.setattr(motions, "_verify_expected", lambda *a: None)
    clips = motions.resolve_clips([ref, dict(ref, bytes=999, sha256="0" * 64)], run_dir=tmp_path)
    assert clips[1].size != 999 and clips[1].sha256 != "0" * 64


@pytest.fixture
def net(monkeypatch):
    """Stub the one network call motions makes. `bodies` maps url -> bytes, or to
    an Exception instance to make that attempt fail."""
    bodies = {}
    calls = []

    class _Resp:
        def __init__(self, data):
            self._io = io.BytesIO(data)

        def read(self, n=-1):
            return self._io.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        calls.append(url)
        val = bodies[url]
        if isinstance(val, list):
            val = val.pop(0)
        if isinstance(val, Exception):
            raise val
        return _Resp(val)

    monkeypatch.setattr(motions.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(motions.time, "sleep", lambda _s: None)   # no real backoff in tests
    return type("Net", (), {"bodies": bodies, "calls": calls})()


# ---------------------------------------------------------------------------
# resolve_clips: the two dedup layers (§4)
# ---------------------------------------------------------------------------
def test_the_same_clip_twice_is_downloaded_once_and_listed_twice(tmp_path, net):
    """THE §4 rule, both halves at once. One clip with two different frame ranges
    is a normal canvas; the arg list must keep both positions (they are
    index-aligned with --unitport_amp_motion_ranges) while the wire carries the
    bytes once. Collapsing the list re-pairs every later range with the wrong
    clip — and training completes anyway."""
    net.bodies["https://x/walk"] = b"WALKDATA"
    refs = [_ref("storage://user-data/u/web/resource/motions/m1/walk.npy", "https://x/walk")] * 2

    clips = motions.resolve_clips(refs, run_dir=tmp_path, cfg={})

    assert len(clips) == 2, "the list is positional — never de-duplicated"
    assert clips[0].local_path == clips[1].local_path, "…but the file exists once"
    assert len(net.calls) == 1, "and it was fetched once"
    assert len(list((tmp_path / "_motions").glob("*/*.npy"))) == 1


def test_order_is_preserved_exactly_as_the_cloud_emitted_it(tmp_path, net):
    for i, name in enumerate(("a", "b", "c")):
        net.bodies[f"https://x/{name}"] = f"clip-{name}".encode()
    order = ["c", "a", "c", "b"]
    refs = [_ref(f"storage://user-data/u/web/resource/motions/m/{n}.npy", f"https://x/{n}")
            for n in order]

    clips = motions.resolve_clips(refs, run_dir=tmp_path, cfg={})

    assert [c.filename for c in clips] == ["c.npy", "a.npy", "c.npy", "b.npy"]
    assert clips[0].clip_key == clips[2].clip_key


def test_same_filename_different_content_never_collides(tmp_path, net):
    """`walk.npy` from two different Motion assets must coexist — the key is the
    content, so one cannot overwrite the other inside a run."""
    net.bodies["https://x/1"] = b"FIRST"
    net.bodies["https://x/2"] = b"SECOND"
    clips = motions.resolve_clips([
        _ref("storage://user-data/u/web/resource/motions/m1/walk.npy", "https://x/1"),
        _ref("storage://user-data/u/web/resource/motions/m2/walk.npy", "https://x/2"),
    ], run_dir=tmp_path, cfg={})

    assert clips[0].local_path != clips[1].local_path
    assert clips[0].local_path.read_bytes() == b"FIRST"
    assert clips[1].local_path.read_bytes() == b"SECOND"


def test_two_uris_with_identical_bytes_share_one_file(tmp_path, net):
    net.bodies["https://x/1"] = b"SAME"
    net.bodies["https://x/2"] = b"SAME"
    clips = motions.resolve_clips([
        _ref("storage://user-data/u/web/resource/motions/m1/walk.npy", "https://x/1"),
        _ref("storage://user-data/u/web/resource/motions/m2/walk.npy", "https://x/2"),
    ], run_dir=tmp_path, cfg={})
    assert clips[0].local_path == clips[1].local_path
    assert motions.total_bytes(clips) == 4, "distinct bytes, not summed twice"


def test_the_sums_manifest_covers_every_distinct_clip(tmp_path, net):
    net.bodies["https://x/1"] = b"AAA"
    net.bodies["https://x/2"] = b"BBB"
    clips = motions.resolve_clips([
        _ref("storage://user-data/u/web/resource/motions/m1/a.npy", "https://x/1"),
        _ref("storage://user-data/u/web/resource/motions/m2/b.npy", "https://x/2"),
        _ref("storage://user-data/u/web/resource/motions/m1/a.npy", "https://x/1"),
    ], run_dir=tmp_path, cfg={})
    text = (tmp_path / "_motions" / motions.SUMS_FILE).read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    assert len(lines) == 2, "one line per distinct clip, not per reference"
    for c in clips:
        assert f"{c.sha256}  {c.rel}" in lines


# ---------------------------------------------------------------------------
# resolve_clips: the two channels (§3) and the refusals (§7)
# ---------------------------------------------------------------------------
def test_helper_uri_channel_resolves_against_registered_roots(tmp_path):
    root = tmp_path / "assets"
    root.mkdir()
    (root / "walk.npy").write_bytes(b"LOCALCLIP")
    run = tmp_path / "run"
    clips = motions.resolve_clips([_ref("helper://" + str(root / "walk.npy"))],
                                  run_dir=run, cfg={"resource": {"roots": [str(root)]}})
    assert clips[0].local_path.read_bytes() == b"LOCALCLIP"
    assert clips[0].sha256 == _sha(b"LOCALCLIP")


def test_helper_uri_outside_the_roots_is_refused(tmp_path):
    (tmp_path / "elsewhere.npy").write_bytes(b"x")
    with pytest.raises(SecurityError):
        motions.resolve_clips([_ref("helper://" + str(tmp_path / "elsewhere.npy"))],
                              run_dir=tmp_path / "run",
                              cfg={"resource": {"roots": [str(tmp_path / "assets")]}})


def test_a_storage_clip_without_a_signed_url_stops_the_run(tmp_path):
    """The helper has no Supabase session; the page signs each clip at dispatch.
    A missing URL means an older page — training on the clips we happen to have
    is exactly the silent-smaller-pool failure."""
    with pytest.raises(RunError, match="no download URL"):
        motions.resolve_clips([_ref("storage://user-data/u/web/resource/motions/m/a.npy")],
                              run_dir=tmp_path, cfg={})


def test_a_pack_reference_says_what_to_do_instead(tmp_path):
    with pytest.raises(RunError, match="Resource"):
        motions.resolve_clips([_ref("pack:locomotion:walk.npy")], run_dir=tmp_path, cfg={})


def test_an_unknown_scheme_is_refused(tmp_path):
    with pytest.raises(RunError):
        motions.resolve_clips([_ref("ftp://somewhere/walk.npy")], run_dir=tmp_path, cfg={})


def test_an_empty_reference_is_refused(tmp_path):
    with pytest.raises(RunError, match="no uri"):
        motions.resolve_clips([{}], run_dir=tmp_path, cfg={})


def test_download_retries_then_aborts_the_run(tmp_path, net):
    boom = urllib.error.HTTPError("https://x/a", 503, "busy", None, None)
    net.bodies["https://x/a"] = [boom, boom, boom]
    with pytest.raises(RunError, match="could not download"):
        motions.resolve_clips([_ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/a")],
                              run_dir=tmp_path, cfg={})
    assert len(net.calls) == 3, "§7: three attempts, then stop — not forever"


def test_a_transient_download_failure_recovers(tmp_path, net):
    net.bodies["https://x/a"] = [OSError("connection reset"), b"GOOD"]
    clips = motions.resolve_clips(
        [_ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/a")],
        run_dir=tmp_path, cfg={})
    assert clips[0].local_path.read_bytes() == b"GOOD"


def test_an_empty_clip_is_refused(tmp_path, net):
    net.bodies["https://x/a"] = b""
    with pytest.raises(RunError, match="EMPTY"):
        motions.resolve_clips([_ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/a")],
                              run_dir=tmp_path, cfg={})


def test_an_oversized_clip_is_refused(tmp_path, net, monkeypatch):
    monkeypatch.setattr(motions, "MAX_CLIP_BYTES", 4)
    net.bodies["https://x/a"] = b"12345"
    with pytest.raises(RunError, match="per-clip limit"):
        motions.resolve_clips([_ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/a")],
                              run_dir=tmp_path, cfg={})


def test_the_per_run_total_is_capped(tmp_path, net, monkeypatch):
    monkeypatch.setattr(motions, "MAX_TOTAL_BYTES", 8)
    net.bodies["https://x/1"] = b"AAAAA"
    net.bodies["https://x/2"] = b"BBBBB"
    with pytest.raises(RunError, match="per-run limit"):
        motions.resolve_clips([
            _ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/1"),
            _ref("storage://user-data/u/web/resource/motions/m/b.npy", "https://x/2"),
        ], run_dir=tmp_path, cfg={})


def test_a_hostile_filename_cannot_escape_the_motions_dir(tmp_path, net):
    net.bodies["https://x/a"] = b"DATA"
    clips = motions.resolve_clips(
        [_ref("storage://user-data/u/web/resource/motions/m/..%2F..%2Fetc%2Fpasswd", "https://x/a")],
        run_dir=tmp_path, cfg={})
    assert (tmp_path / "_motions") in clips[0].local_path.parents
    assert "/" not in clips[0].filename and "\\" not in clips[0].filename


def test_the_staging_dir_never_survives(tmp_path, net):
    net.bodies["https://x/a"] = b"DATA"
    motions.resolve_clips([_ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/a")],
                          run_dir=tmp_path, cfg={})
    assert not (tmp_path / "_motions" / ".incoming").exists()


# ---------------------------------------------------------------------------
# Fake remote
# ---------------------------------------------------------------------------
class _Box:
    """A remote that answers `run_probe`. `table` maps a substring to
    (rc, stdout) or to a callable(cmd) -> (rc, stdout); `boom` makes matching
    commands raise, which is how a timeout actually reaches us."""

    def __init__(self, table=None, boom=()):
        self.table = table or {}
        self.boom = tuple(boom)
        self.seen = []

    def exec_command(self, cmd, timeout=None):
        self.seen.append(cmd)
        for needle in self.boom:
            if needle in cmd:
                raise TimeoutError("ssh: command timed out")
        for needle, val in self.table.items():
            if needle in cmd:
                rc, out = val(cmd) if callable(val) else val
                return (None, _S(out, rc), _S("", rc))
        return (None, _S("", 0), _S("", 0))

    def close(self):
        pass


class _S:
    def __init__(self, text, rc):
        self._t = text.encode()
        self._rc = rc
        self.channel = self

    def recv_exit_status(self):
        return self._rc

    def read(self):
        return self._t


def _clip(tmp_path, name, body):
    p = tmp_path / "_motions" / _sha(body)[:16] / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body)
    return motions.Clip(_sha(body)[:16], name, p, len(body), _sha(body))


# ---------------------------------------------------------------------------
# Verification + retransmit (§6/§7)
# ---------------------------------------------------------------------------
def test_the_digest_command_names_every_file_and_has_fallbacks():
    box = _Box({"UPSUM": (0, "")})
    motions.remote_digests(box, "/runs/r1/_motions", ["k1/a.npy", "k2/b.npy"])
    cmd = box.seen[-1]
    assert "sha256sum" in cmd and "shasum -a 256" in cmd and "openssl dgst" in cmd
    assert "k1/a.npy" in cmd and "k2/b.npy" in cmd


def test_the_digest_command_quotes_a_hostile_name():
    box = _Box({"UPSUM": (0, "")})
    motions.remote_digests(box, "/d", ["k1/a b; rm -rf /.npy"])
    assert "'k1/a b; rm -rf /.npy'" in box.seen[-1]


def test_remote_digests_parses_and_reports_an_unhashable_file():
    box = _Box({"UPSUM": (0, "UPSUM abc123 k1/a.npy\nUPSUM  k2/b.npy\nnoise\n")})
    got = motions.remote_digests(box, "/d", ["k1/a.npy", "k2/b.npy"])
    assert got["k1/a.npy"] == "abc123"
    assert got["k2/b.npy"] == "", "a host with no hashing tool must read as unverifiable"


def test_matching_clips_are_not_retransmitted(tmp_path, monkeypatch):
    c = _clip(tmp_path, "a.npy", b"DATA")
    monkeypatch.setattr(motions, "remote_digests", lambda *a, **k: {c.rel: c.sha256})
    puts = []
    monkeypatch.setattr(ssh, "sftp_put_file", lambda *a: puts.append(a))
    motions.verify_and_repair(_Box(), "/runs/r1/_motions", [c, c])
    assert puts == []


def test_a_mismatch_is_retransmitted_once_and_then_accepted(tmp_path, monkeypatch):
    """The red line is 'never continue with a clip that failed verification',
    NOT 'never retry' — transport corruption is usually a one-off and a needless
    abort costs the user the whole upload again."""
    c = _clip(tmp_path, "a.npy", b"DATA")
    answers = [{c.rel: "deadbeef"}, {c.rel: c.sha256}]
    monkeypatch.setattr(motions, "remote_digests", lambda *a, **k: answers.pop(0))
    puts = []
    monkeypatch.setattr(ssh, "sftp_put_file", lambda *a: puts.append(a[2]))
    motions.verify_and_repair(_Box(), "/runs/r1/_motions", [c])
    assert puts == ["/runs/r1/_motions/" + c.rel], "exactly the bad file, not the whole run dir"


def test_a_persistent_mismatch_aborts_and_prints_both_hashes(tmp_path, monkeypatch):
    c = _clip(tmp_path, "a.npy", b"DATA")
    monkeypatch.setattr(motions, "remote_digests", lambda *a, **k: {c.rel: "deadbeef" * 8})
    monkeypatch.setattr(ssh, "sftp_put_file", lambda *a: None)
    with pytest.raises(RemoteError) as exc:
        motions.verify_and_repair(_Box(), "/runs/r1/_motions", [c])
    msg = str(exc.value)
    assert c.sha256[:16] in msg and "deadbeef" in msg
    assert "refusing to start" in msg


def test_a_clip_the_remote_cannot_hash_aborts_rather_than_assuming_fine(tmp_path, monkeypatch):
    c = _clip(tmp_path, "a.npy", b"DATA")
    monkeypatch.setattr(motions, "remote_digests", lambda *a, **k: {c.rel: ""})
    monkeypatch.setattr(ssh, "sftp_put_file", lambda *a: None)
    with pytest.raises(RemoteError, match="could not hash"):
        motions.verify_and_repair(_Box(), "/runs/r1/_motions", [c])


# ---------------------------------------------------------------------------
# Disk precheck (§5) — two places under docker
# ---------------------------------------------------------------------------
_DF_BIG = "Filesystem 1024-blocks Used Available Capacity Mounted\n/dev/sda 100 1 99000000 1% /\n"
_DF_TINY = "Filesystem 1024-blocks Used Available Capacity Mounted\n/dev/sdb 100 99 10 99% /\n"


def test_disk_precheck_refuses_before_a_single_byte_moves():
    box = _Box({"df -Pk": (0, _DF_TINY)})
    with pytest.raises(RemoteError, match="not enough free space"):
        motions.preflight_disk(box, need_bytes=50 * 1024 * 1024, host_dir="/runs/r1",
                               shape={"runtime": "native"})


def test_docker_checks_the_container_filesystem_too():
    """The run dir lands on the HOST and `docker cp` copies it into the
    container's own overlay. A host-only check passes on a roomy host and the
    copy then fails after the entire upload has already happened."""
    def df(cmd):
        return (0, _DF_TINY if "docker exec" in cmd else _DF_BIG)

    box = _Box({"df -Pk": df})
    with pytest.raises(RemoteError, match="the container"):
        motions.preflight_disk(box, need_bytes=50 * 1024 * 1024, host_dir="/runs/r1",
                               shape={"runtime": "docker", "container_name": "isaac"})
    assert any("docker exec" in c and "df -Pk" in c for c in box.seen)


def test_a_roomy_box_passes_both_checks():
    box = _Box({"df -Pk": (0, _DF_BIG)})
    motions.preflight_disk(box, need_bytes=1024, host_dir="/runs/r1",
                           shape={"runtime": "docker", "container_name": "isaac"})


def test_an_unreadable_df_warns_but_does_not_block(monkeypatch):
    """Not being able to READ free space is not the same class of fact as not
    being able to VERIFY a clip: the checksum step still gates the run, so
    refusing here would only break odd-but-healthy hosts."""
    box = _Box({"df -Pk": (127, "df: not found")})
    notes = []
    motions.preflight_disk(box, need_bytes=1024, host_dir="/runs/r1",
                           shape={"runtime": "native"}, note=notes.append)
    assert any("could not read free space" in n for n in notes)


# ---------------------------------------------------------------------------
# Container-side verification lands in the launch script BEFORE the trainer
# ---------------------------------------------------------------------------
def test_container_verification_is_docker_only():
    assert motions.container_verify_commands({"runtime": "native"}, "/tmp/unitport/r1") == []


def test_container_verification_checks_hashes_and_repairs_permissions_once():
    cmds = motions.container_verify_commands(
        {"runtime": "docker", "container_name": "isaac"}, "/tmp/unitport/r1")
    assert len(cmds) == 1
    c = cmds[0]
    assert c.startswith("docker exec isaac bash -lc ")
    assert "sha256sum -c" in c and motions.SUMS_FILE in c
    assert "chmod -R a+rX" in c, "one repair attempt for a docker-cp ownership mismatch"
    assert c.count("sha256sum -c") == 2, "…then re-verify; never accept an unreadable clip"


# ---------------------------------------------------------------------------
# Cleanup (§8)
# ---------------------------------------------------------------------------
def test_cleanup_removes_only_the_scratch_dirs():
    box = _Box()
    motions.cleanup_remote(box, "/runs/r1", shape={"runtime": "native"})
    rm = [c for c in box.seen if c.startswith("rm -rf")][0]
    assert "/runs/r1/_motions" in rm and "/runs/r1/_payload" in rm
    for keep in ("run.log", "metrics.jsonl", "model_", "results.json"):
        assert keep not in rm, "the user paid for those"


def test_cleanup_also_clears_the_container_copy():
    box = _Box()
    motions.cleanup_remote(box, "/runs/r1", shape={"runtime": "docker", "container_name": "isaac"},
                           container_run_dir="/tmp/unitport/r1")
    assert any("docker exec" in c and "/tmp/unitport/r1/_motions" in c for c in box.seen)


def test_cleanup_failure_never_breaks_a_finished_run():
    notes = []
    motions.cleanup_remote(_Box(boom=("rm -rf",)), "/runs/r1", note=notes.append)
    assert any("could not clean up" in n for n in notes)


def test_local_cleanup_removes_the_helper_side_copy(tmp_path, net):
    net.bodies["https://x/a"] = b"DATA"
    motions.resolve_clips([_ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/a")],
                          run_dir=tmp_path, cfg={})
    assert (tmp_path / "_motions").exists()
    motions.cleanup_local(tmp_path)
    assert not (tmp_path / "_motions").exists(), "there is no cross-run cache, by design (§2)"


# ---------------------------------------------------------------------------
# Orphan reaping (§8) — fail-closed is the whole point
# ---------------------------------------------------------------------------
_SCAN = "UPRUN 1000 100000 /ws/training/runs/isaac_lab/r-old/\n"


def _reap_box(liveness_out, scan=_SCAN, boom=()):
    return _Box({"UPRUN": (0, scan), "UPLIVE": liveness_out}, boom=boom)


def test_a_dead_and_old_run_is_reaped():
    box = _reap_box((0, "UPLIVE dead"))
    removed = motions.reap_orphans(box, "/ws")
    assert removed == ["/ws/training/runs/isaac_lab/r-old"]
    assert any(c.startswith("rm -rf") and "_motions" in c for c in box.seen)


def test_a_live_run_is_never_reaped():
    box = _reap_box((0, "UPLIVE alive"))
    assert motions.reap_orphans(box, "/ws") == []
    assert not any(c.startswith("rm -rf") for c in box.seen)


def test_a_liveness_probe_TIMEOUT_deletes_nothing():
    """B4-b, exercised on the real code path rather than on `should_reap` alone.
    The probe raises the way a hung SSH command actually reaches us, and the
    directory is 99 days old — everything about it looks abandoned. It must
    still survive: 'we could not tell' is not 'it is gone', and the run whose
    clips we would delete may be mid-flight and paid for."""
    box = _reap_box((0, "UPLIVE dead"), boom=("UPLIVE",))
    assert motions.reap_orphans(box, "/ws") == []
    assert not any(c.startswith("rm -rf") for c in box.seen), "a timing-out probe deleted data"


def test_a_liveness_probe_that_fails_or_says_something_odd_deletes_nothing():
    for out in ((127, "tmux: not found"), (0, "UPLIVE maybe?"), (0, ""), (0, "garbage")):
        box = _reap_box(out)
        assert motions.reap_orphans(box, "/ws") == [], out
        assert not any(c.startswith("rm -rf") for c in box.seen), out


def test_a_dead_but_RECENT_run_is_left_alone():
    """Age is a secondary condition. A run that finished a minute ago may still
    be having its checkpoints pulled home."""
    box = _reap_box((0, "UPLIVE dead"), scan="UPRUN 99990 100000 /ws/training/runs/isaac_lab/r-new/\n")
    assert motions.reap_orphans(box, "/ws") == []


def test_age_alone_never_authorises_deletion():
    """RL training running past 24 h is normal, not evidence of death — so a very
    old directory whose run is alive stays."""
    box = _reap_box((0, "UPLIVE alive"),
                    scan="UPRUN 0 8640000 /ws/training/runs/isaac_lab/r-ancient/\n")
    assert motions.reap_orphans(box, "/ws") == []


def test_a_failed_scan_reaps_nothing():
    assert motions.reap_orphans(_Box(boom=("UPRUN",)), "/ws") == []


def test_a_run_dir_with_an_unreadable_mtime_is_skipped():
    box = _reap_box((0, "UPLIVE dead"), scan="UPRUN x 100000 /ws/training/runs/isaac_lab/r/\n")
    assert motions.reap_orphans(box, "/ws") == []


def test_the_scan_only_lists_dirs_that_still_hold_scratch():
    box = _Box({"UPRUN": (0, "")})
    motions.scan_candidates(box, "/ws")
    cmd = box.seen[-1]
    assert "_motions" in cmd and "_payload" in cmd
    assert "/ws'/training/runs/*/*/" in cmd or "/ws/training/runs/*/*/" in cmd


def test_liveness_uses_the_runs_own_control_files_on_the_TRAINING_machine():
    """Not tmux: remote runs are detached with `setsid nohup`, so no tmux session
    exists for any of them and `has-session` would answer 'no such session' for
    every live run — the fail-open catastrophe §8 exists to prevent. And not a
    LOCAL pid check either: the process is on the remote."""
    box = _Box({"UPLIVE": (0, "UPLIVE alive")})
    assert motions.probe_liveness(box, "/runs/r1") == LIVENESS_ALIVE
    cmd = box.seen[-1]
    assert "/runs/r1/run.exit" in cmd and "/runs/r1/run.pid" in cmd and "kill -0" in cmd
    assert "tmux" not in cmd


def test_liveness_maps_every_uncertain_answer_to_unknown():
    assert motions.probe_liveness(_Box({"UPLIVE": (0, "UPLIVE dead")}), "/r") == LIVENESS_DEAD
    assert motions.probe_liveness(_Box({"UPLIVE": (1, "UPLIVE dead")}), "/r") == LIVENESS_UNKNOWN
    assert motions.probe_liveness(_Box(boom=("UPLIVE",)), "/r") == LIVENESS_UNKNOWN
    assert motions.probe_liveness(_Box({"UPLIVE": (0, "UPLIVE ???")}), "/r") == LIVENESS_UNKNOWN


# ---------------------------------------------------------------------------
# Runner integration: the paths that actually reach the launcher
# ---------------------------------------------------------------------------
AMP_ARGS = ["--task", "UnitPort-Custom-v0", "--unitport_config", "{{CONFIG}}",
            "--log_dir", "{{LOG_DIR}}", "--headless",
            "--unitport_algorithm", "AMP_PPO",
            "--unitport_amp_obs_fields", "joint_pos,joint_vel,root_height",
            "--unitport_amp_motion_files", "{{MOTIONS}}",
            "--unitport_amp_motion_ranges", "0:120,-"]


def _amp_run(tmp_path, refs, args=None):
    cfg_file = tmp_path / "unitport_env_cfg.py"
    cfg_file.write_text("amp_obs = 1\nreset_from_reference_motion\n", encoding="utf-8")
    spec = {"algorithm": "AMP_PPO",
            "launch": {"args": list(args or AMP_ARGS), "motion_refs": refs}}
    return MaterializedRun("r-amp", "isaac_lab", tmp_path, cfg_file, spec)


def _runner(cfg=None):
    return Runner(type("Ctx", (), {"cfg": cfg or {}, "emit": staticmethod(lambda _e: None)})())


def test_remote_amp_emits_CONTAINER_paths_index_aligned_with_the_ranges(tmp_path, net):
    """The end the whole subsystem exists for: `--unitport_amp_motion_files` is
    read by a process inside the container, so the paths must be the container's
    — and there must be exactly as many of them as there are ranges."""
    net.bodies["https://x/a"] = b"AAA"
    net.bodies["https://x/b"] = b"BBB"
    refs = [_ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/a"),
            _ref("storage://user-data/u/web/resource/motions/m/b.npy", "https://x/b")]
    run = _amp_run(tmp_path, refs)
    r = _runner()

    cmd, *_rest = r._build_isaac_remote(
        run, {"python": "/usr/bin/python3"}, "/remote/runs/r-amp",
        {"runtime": "docker", "container_name": "isaac"})

    files = cmd.split("--unitport_amp_motion_files ")[1].split()[0].strip("'")
    paths = files.split(",")
    ranges = cmd.split("--unitport_amp_motion_ranges ")[1].split()[0].strip("'").split(",")
    assert len(paths) == len(ranges) == 2
    assert all(p.startswith("/tmp/unitport/r-amp/_motions/") for p in paths), paths
    assert [p.rsplit("/", 1)[1] for p in paths] == ["a.npy", "b.npy"]
    assert "{{" not in cmd


def test_the_amp_guard_sees_the_real_argv_under_docker(tmp_path, net):
    """Measured on the real box. Under docker the trainer invocation is ONE
    quoted argument to `docker exec … bash -lc`, so shlex.split(command) returns
    five tokens and every --unitport_* flag vanishes — the guard then read the
    argv as plain PPO and refused a correctly-assembled AMP run. Fail-closed, so
    nothing wrong trained; but docker + AMP was impossible."""
    import shlex as _shlex

    net.bodies["https://x/a"] = b"AAA"
    run = _amp_run(tmp_path, [_ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/a")],
                   args=[a for a in AMP_ARGS if a not in ("--unitport_amp_motion_ranges", "0:120,-")])
    r = _runner()
    cmd, *_ = r._build_isaac_remote(run, {"python": "/p"}, "/remote/r",
                                    {"runtime": "docker", "container_name": "isaac"})

    assert "--unitport_algorithm" not in _shlex.split(cmd), "the trap, pinned"
    argv = r._dispatch_argv[run.run_id]
    assert argv[argv.index("--unitport_algorithm") + 1] == "AMP_PPO"
    r._guard_amp(run, argv)          # must NOT raise


def test_remote_native_emits_HOST_paths(tmp_path, net):
    net.bodies["https://x/a"] = b"AAA"
    run = _amp_run(tmp_path, [_ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/a")],
                   args=[a for a in AMP_ARGS if a not in ("--unitport_amp_motion_ranges", "0:120,-")])
    cmd, *_ = _runner()._build_isaac_remote(
        run, {"python": "/usr/bin/python3"}, "/remote/runs/r-amp", {"runtime": "native"})
    assert "/remote/runs/r-amp/_motions/" in cmd


def test_the_docker_stage_verifies_the_clips_after_docker_cp_and_before_training(tmp_path, net):
    net.bodies["https://x/a"] = b"AAA"
    run = _amp_run(tmp_path, [_ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/a")],
                   args=[a for a in AMP_ARGS if a not in ("--unitport_amp_motion_ranges", "0:120,-")])
    r = _runner()
    _cmd, _env, _cwd, pre, _post, _stop = r._build_isaac_remote(
        run, {"python": "/usr/bin/python3"}, "/remote/runs/r-amp",
        {"runtime": "docker", "container_name": "isaac"})
    cp = [i for i, p in enumerate(pre) if "docker cp" in p][0]
    ver = [i for i, p in enumerate(pre) if "sha256sum -c" in p][0]
    assert cp < ver, "verify the copy, not the thing you copied from"
    # build_launch_script turns every `pre` line into `... || _up_fail 98 <why>`
    script = ssh.build_launch_script("train", None, None, "/remote/runs/r-amp", pre=pre)
    assert script.index("sha256sum -c") < script.index("train >>")
    assert "|| _up_fail 98" in script


def test_a_dash_leading_range_list_reaches_the_launcher_intact(tmp_path, net):
    """Measured on the real box: `_flatten_clip_paths_ranges` writes "-" for a
    whole-file clip, so a canvas whose FIRST clip is whole-file and whose second
    is a segment produces `--unitport_amp_motion_ranges -,0:40`. argparse reads
    a `-`-leading value as another option and the launcher dies at parse time.
    The `--flag=value` form is unambiguous — and `guards._argv_value` already
    understands it, so the AMP guard is unaffected."""
    net.bodies["https://x/a"] = b"AAA"
    ref = _ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/a")
    args = [a if a != "0:120,-" else "-,0:40" for a in AMP_ARGS]
    run = _amp_run(tmp_path, [ref, dict(ref)], args=args)
    r = _runner()
    r._build_isaac_remote(run, {"python": "/p"}, "/remote/r", {"runtime": "native"})
    argv = r._dispatch_argv[run.run_id]
    assert "--unitport_amp_motion_ranges=-,0:40" in argv
    assert "--unitport_amp_motion_ranges" not in argv, "no bare flag left to be misparsed"
    r._guard_amp(run, argv)          # the guard still reads AMP_PPO out of it


def test_only_the_known_dash_value_flag_is_collapsed():
    """A generic 'next token starts with -' rule would fuse a store_true flag
    with the option after it (`--headless=--seed`)."""
    from unitport.runner import _argparse_safe

    assert _argparse_safe(["--headless", "--unitport_algorithm", "AMP_PPO"]) == \
        ["--headless", "--unitport_algorithm", "AMP_PPO"]


def test_the_copy_back_cannot_overwrite_the_finished_runs_log(tmp_path):
    """Measured on the real box: `pre` copies the host run dir INTO the container
    while run.log is still empty; the trainer then writes to the HOST log; and
    the wholesale copy-back at the end restored that empty snapshot over it.
    Every docker run lost its log, and a failing one became undiagnosable."""
    run = MaterializedRun("r1", "isaac_lab", tmp_path, tmp_path / "cfg.py", {})
    _pre, post, _stop = _runner()._docker_stage(
        {"runtime": "docker", "container_name": "isaac"}, run, "/runs/r1")
    rm = [p for p in post if p.startswith("docker exec")][0]
    cp = [p for p in post if "docker cp" in p][0]
    for name in (ssh.LOG_NAME, ssh.PID_NAME, ssh.EXIT_NAME, ssh.LAUNCH_SCRIPT):
        assert f"/tmp/unitport/r1/{name}" in rm, name
    assert post.index(rm) < post.index(cp), "prune the container copy BEFORE copying back"


def test_the_disk_precheck_walks_up_to_a_directory_that_exists():
    """It runs BEFORE the transfer, so the run dir does not exist yet — `df` on
    it fails and the whole check degrades to a warning (seen on the real box)."""
    seen = {}

    def df(cmd):
        seen["cmd"] = cmd
        return (0, _DF_BIG)

    motions.preflight_disk(_Box({"df -Pk": df}), need_bytes=1024,
                           host_dir="/runs/does/not/exist/yet", shape={"runtime": "native"})
    assert "dirname" in seen["cmd"] and "[ ! -d " in seen["cmd"]


def test_a_ppo_run_gets_no_motion_machinery_at_all(tmp_path):
    run = MaterializedRun("r-ppo", "isaac_lab", tmp_path, tmp_path / "cfg.py",
                          {"launch": {"args": ["--task", "x", "--unitport_config", "{{CONFIG}}",
                                               "--log_dir", "{{LOG_DIR}}"]}})
    (tmp_path / "cfg.py").write_text("nothing amp here", encoding="utf-8")
    r = _runner()
    cmd, *_ = r._build_isaac_remote(run, {"python": "/p"}, "/remote/r", {"runtime": "native"})
    assert "_motions" not in cmd
    assert not (tmp_path / "_motions").exists()
    assert r._clip_plans == {}


def test_a_ranges_length_mismatch_refuses_to_dispatch(tmp_path, net):
    """Positional pairing is invisible at runtime: a wrong-length range list
    simply applies each range to a different clip and trains to completion."""
    net.bodies["https://x/a"] = b"AAA"
    run = _amp_run(tmp_path, [_ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/a")],
                   args=AMP_ARGS)   # 1 clip, 2 ranges
    with pytest.raises(RunError, match="do not line up"):
        _runner()._build_isaac_remote(run, {"python": "/p"}, "/remote/r", {"runtime": "native"})


def test_one_clip_used_twice_with_two_ranges_is_legal(tmp_path, net):
    """The case that makes de-duplication illegal: the same walk clip, two frame
    windows. Two paths out, both pointing at one file."""
    net.bodies["https://x/a"] = b"AAA"
    ref = _ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/a")
    run = _amp_run(tmp_path, [ref, dict(ref)], args=AMP_ARGS)   # 2 clips, 2 ranges
    cmd, *_ = _runner()._build_isaac_remote(run, {"python": "/p"}, "/remote/r", {"runtime": "native"})
    files = cmd.split("--unitport_amp_motion_files ")[1].split()[0].strip("'").split(",")
    assert len(files) == 2 and files[0] == files[1]


def test_an_amp_bundle_with_no_refs_at_all_refuses(tmp_path):
    run = _amp_run(tmp_path, [])
    with pytest.raises(RunError, match="empty expert pool"):
        _runner()._build_isaac_remote(run, {"python": "/p"}, "/remote/r", {"runtime": "native"})


def test_local_dispatch_materializes_clips_into_the_run_dir(tmp_path, net, monkeypatch):
    """Local runs used to hand the launcher the raw `storage://…` string as if it
    were a path. Same resolution, same layout — the only difference is that
    work_dir is this machine's run dir."""
    net.bodies["https://x/a"] = b"AAA"
    py = tmp_path / "python.exe"
    py.write_text("", encoding="utf-8")
    launcher = tmp_path / "il_train_launcher.py"
    launcher.write_text("", encoding="utf-8")
    run = _amp_run(tmp_path, [_ref("storage://user-data/u/web/resource/motions/m/a.npy", "https://x/a")],
                   args=[a for a in AMP_ARGS if a not in ("--unitport_amp_motion_ranges", "0:120,-")])
    r = _runner({"installs": {"isaac_lab": {"python": str(py), "launcher": str(launcher)}}})
    cmd, _kw = r._build_isaac(run)
    val = cmd[cmd.index("--unitport_amp_motion_files") + 1]
    assert "storage://" not in val
    assert Path(val).exists() and Path(val).read_bytes() == b"AAA"
    assert r._clip_plans == {}, "no remote transfer is pending for a local run"
