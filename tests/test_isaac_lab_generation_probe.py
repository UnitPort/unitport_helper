# -*- coding: utf-8 -*-
"""The helper reports which Isaac Lab generation each lane trains on (isaaclab_targets_design.md IT-D11).

The page compiles for that generation, so a wrong answer here compiles a run the
trainer then refuses. The version is read from the installed distribution's
metadata (no Kit boot); the mapping comes from the payload's own table.
"""
from __future__ import annotations

import sys

import pytest

from unitport import capabilities as caps


def _cfg(tmp_path):
    return {"installs": {"isaac_lab": {"python": sys.executable}},
            "remote_targets": {"srv-1": {"isaac_lab_target": "il2", "probed": True},
                               "srv-2": {"probed": True}}}


@pytest.mark.parametrize("printed, gen, engines", [
    ("28.0.0", "il3", ["newton", "physx"]),
    ("0.54.2", "il2", ["physx"]),
    ("some banner\n0.47.2", "il2", ["physx"]),
])
def test_the_measured_version_becomes_a_generation(monkeypatch, tmp_path, printed, gen, engines):
    monkeypatch.setattr(caps, "_run", lambda cmd, timeout: printed)
    got = caps.detect_isaac_lab(_cfg(tmp_path))
    assert got["version"] == printed.splitlines()[-1]
    assert got["generation"] == gen and got["engines"] == engines


def test_a_beta_is_reported_with_its_reason_not_guessed(monkeypatch, tmp_path):
    monkeypatch.setattr(caps, "_run", lambda cmd, timeout: "6.1.16")
    got = caps.detect_isaac_lab(_cfg(tmp_path))
    assert got["generation"] is None and "not supported" in got["generation_reason"]


def test_no_version_means_no_generation(monkeypatch, tmp_path):
    monkeypatch.setattr(caps, "_run", lambda cmd, timeout: None)
    got = caps.detect_isaac_lab(_cfg(tmp_path))
    assert got["version"] is None and got["generation"] is None


def test_the_manifest_carries_each_lane(monkeypatch, tmp_path):
    monkeypatch.setattr(caps, "_run", lambda cmd, timeout: "28.0.0")
    lanes = caps._lane_generations(_cfg(tmp_path), caps.detect_isaac_lab(_cfg(tmp_path)))
    assert lanes == {"local": "il3", "remote": {"srv-1": "il2"}}, lanes
