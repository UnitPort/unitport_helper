"""`convert-asset` — U1 §4/§5 的 fail-loud 与最小权限约束。

这里**没有 Isaac**，所以不测"转换出正确的 USD"（那要真机，验收 #7 在真机上跑）。
能在这里证明、且必须证明的是另一类事实：拒绝路径全部响亮、沙箱不可逃逸、
产物不上传即视为失败、以及**子进程真的被轮询并心跳**——最后一条是隐形红线：
云端对一条 pending 请求的空闲超时是 90s，而 Kit 光启动就不止 90s，
没有心跳的话浏览器会把一个跑得好好的任务判死，用户随即在同一块 GPU 上再开一个。
"""

import json
import sys
import time
from pathlib import Path

import pytest

from unitport import convert, protocol, verbs
from unitport.errors import VerbError


def _cfg(tmp_path, python=None):
    cfg = {"workspace": {"dir": str(tmp_path / "ws")}}
    if python:
        cfg["installs"] = {"isaac_lab": {"python": str(python)}}
    return cfg


def _payload(**over):
    p = {
        "robot_id": "rig",
        "urdf": '<robot name="rig"><link name="base"/></robot>',
        "meshes": [],
        "config": {"converter": {"fix_base": False}},
        "upload": {"url": "https://example.invalid/put"},
    }
    p.update(over)
    return p


# ── ① 解释器：只认用户自己声明的那一个 ────────────────────────────────────────
def test_isaac_python_must_be_declared_by_the_user(tmp_path):
    """payload 里绝不能带解释器路径——那等于给云端一个"任意可执行文件"的口子。
    没声明就响亮拒绝，且 code 必须是 UI 有屏幕的那个。"""
    with pytest.raises(convert.ConvertError) as e:
        convert.isaac_python(_cfg(tmp_path))
    assert e.value.code == "target_no_isaac"


def test_isaac_python_rejects_a_declared_path_that_does_not_exist(tmp_path):
    with pytest.raises(convert.ConvertError) as e:
        convert.isaac_python(_cfg(tmp_path, tmp_path / "nope" / "python.exe"))
    assert e.value.code == "target_no_isaac"
    assert "does not exist" in str(e.value)


# ── ② 沙箱：payload 选的文件名是这条链上唯一的路径注入面 ──────────────────────
@pytest.mark.parametrize("bad", ["../x.stl", "/etc/passwd", "a/../../b.stl",
                                 "C:/Windows/x.stl", "", None])
def test_mesh_paths_that_escape_are_refused_not_sanitised(bad):
    """不做"清洗后继续"：改过的文件名不再与引用它的 URDF 对得上，
    转换器会在几百行之后报一个 mesh not found，把真因埋掉。"""
    with pytest.raises(convert.ConvertError):
        convert._safe_rel(bad)


def test_a_plain_relative_mesh_path_is_accepted():
    assert convert._safe_rel("meshes/leg.stl") == "meshes/leg.stl"
    assert convert._safe_rel("meshes\\leg.stl") == "meshes/leg.stl"


# ── ③ U3：不许依赖转换器默认值 ───────────────────────────────────────────────
def test_a_payload_without_an_explicit_converter_block_is_refused(tmp_path):
    """缺 config.converter 时**不能**用 IsaacLab 自己的默认值兜底：
    那样产物形状取决于这台机器上装的是哪个版本，正是 U3 要防的不可复现 bundle。"""
    with pytest.raises(convert.ConvertError) as e:
        convert.convert_asset(_payload(config={}), _cfg(tmp_path, sys.executable))
    assert e.value.code == "build_failed"
    assert "defaults" in str(e.value)


def test_a_payload_without_a_robot_id_or_urdf_is_refused(tmp_path):
    with pytest.raises(convert.ConvertError):
        convert.convert_asset(_payload(robot_id=""), _cfg(tmp_path, sys.executable))
    with pytest.raises(convert.ConvertError) as e:
        convert.convert_asset(_payload(urdf=""), _cfg(tmp_path, sys.executable))
    assert e.value.code == "build_failed"


def test_a_mesh_without_a_download_url_stops_the_job(tmp_path):
    """helper 没有 Supabase 会话（C11），所以每个 mesh 的 URL 是页面签的。
    少一个就说明页面是旧的或签名失败——两种都必须停，不能"少几块几何"照转。"""
    with pytest.raises(convert.ConvertError) as e:
        convert.convert_asset(
            _payload(meshes=[{"path": "meshes/leg.stl"}]),
            _cfg(tmp_path, sys.executable))
    assert e.value.code == "build_failed"
    assert "download URL" in str(e.value)


# ── ④ 产物：上传不了 == 任务失败，绝不报成功 ──────────────────────────────────
def test_an_artifact_with_nowhere_to_go_is_a_failure(tmp_path):
    """"compile outputs die in the temp dir" 这一课的同型：转换烧了一次 GPU，
    产物没落地却报成功，用户几小时后才发现手上什么都没有。"""
    with pytest.raises(convert.ConvertError) as e:
        convert._upload_artifact(None, b"x", "robot.usd", None)
    assert e.value.code == "build_failed"
    assert "nowhere to put it" in str(e.value)
    with pytest.raises(convert.ConvertError):
        convert._upload_artifact({"url": "  "}, b"x", "robot.usd", None)


# ── ⑤ 真子进程：轮询、心跳、结果文件、错误映射 ───────────────────────────────
def test_a_real_subprocess_without_isaaclab_maps_to_target_no_isaac(tmp_path):
    """用本机 python 当"Isaac 解释器"跑一次：runner 会在 import isaaclab 处失败，
    写出 result.json，convert_asset 必须把它映射成 target_no_isaac（而不是
    job_failed），因为这两条在 UI 上是两块完全不同的屏。"""
    beats = []
    with pytest.raises(convert.ConvertError) as e:
        convert.convert_asset(_payload(), _cfg(tmp_path, sys.executable),
                              note=beats.append)
    assert e.value.code == "target_no_isaac"
    # trace 必须回传：否则用户只看到"没有 IsaacLab"，看不到到底 import 到哪一步炸的
    assert any("Traceback" in d or "ModuleNotFoundError" in d for d in e.value.detail)
    assert any("staging" in b for b in beats)


def test_the_subprocess_is_polled_and_heartbeats(tmp_path, monkeypatch):
    """心跳是活性信号，不是进度条：云端 90s 空闲就把 pending 请求判超时，
    而 Kit 启动本身就超过 90s。这里把心跳间隔压到 0.2s，用一个睡 1s 的
    假"解释器"跑，断言真的发出了多拍。"""
    monkeypatch.setattr(convert, "HEARTBEAT_S", 0.2)
    monkeypatch.setattr(convert, "POLL_S", 0.05)
    # 一个"解释器"：忽略 runner 脚本，睡一会再退出，不写 result.json
    fake = tmp_path / "fake_python.py"
    fake.write_text("import time,sys\ntime.sleep(1.0)\nsys.exit(0)\n", encoding="utf-8")

    real_popen = convert.subprocess.Popen

    def popen(argv, **kw):
        return real_popen([sys.executable, str(fake)], **kw)

    monkeypatch.setattr(convert.subprocess, "Popen", popen)
    beats = []
    with pytest.raises(convert.ConvertError) as e:
        convert.convert_asset(_payload(), _cfg(tmp_path, sys.executable), note=beats.append)
    # 没写 result.json → job_failed，且必须带上退出码，而不是一句"失败了"
    assert e.value.code == "job_failed"
    assert "without writing a result" in str(e.value)
    ticks = [b for b in beats if "converting…" in b]
    assert len(ticks) >= 2, f"心跳没发够：{beats}"


def test_a_hung_converter_is_killed_at_the_timeout(tmp_path, monkeypatch):
    """有限超时，因为没人收的 Kit 会一直占着 GPU。"""
    monkeypatch.setattr(convert, "CONVERT_TIMEOUT_S", 0.4)
    monkeypatch.setattr(convert, "HEARTBEAT_S", 10.0)
    monkeypatch.setattr(convert, "POLL_S", 0.05)
    fake = tmp_path / "hang.py"
    fake.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    real_popen = convert.subprocess.Popen
    monkeypatch.setattr(convert.subprocess, "Popen",
                        lambda argv, **kw: real_popen([sys.executable, str(fake)], **kw))
    t0 = time.monotonic()
    with pytest.raises(convert.ConvertError) as e:
        convert.convert_asset(_payload(), _cfg(tmp_path, sys.executable))
    assert e.value.code == "timeout"
    assert time.monotonic() - t0 < 30, "超时没有真的杀掉子进程"


def test_the_sandbox_is_removed_even_when_the_job_fails(tmp_path):
    """沙箱是草稿纸：每次失败都留一份，工作区会悄悄按机器人份数长大。"""
    with pytest.raises(convert.ConvertError):
        convert.convert_asset(_payload(), _cfg(tmp_path, sys.executable))
    base = tmp_path / "ws" / "conversions"
    assert not base.exists() or not list(base.iterdir()), \
        f"沙箱没清理：{list(base.iterdir())}"


# ── ⑥ 动词层：失败是"答案是否"，不是协议错误 ─────────────────────────────────
def test_a_conversion_refusal_is_a_res_frame_not_an_error_frame(tmp_path):
    """"这台机器没有 IsaacLab"是一次成功往返、答案为否；
    走 make_error 会把每一种都压成 bad_request，浏览器就只能靠解析句子
    去区分"升级 helper"和"你的机器人有问题"。"""
    import asyncio

    ctx = verbs.HelperContext(cfg=_cfg(tmp_path), device_id="dev-test")
    env = protocol.make_req(protocol.Verb.CONVERT_ASSET, "c1", _payload())
    out = asyncio.run(verbs.handle_inbound(ctx, env))
    assert out["kind"] == protocol.KIND_RES, out
    assert out["payload"]["ok"] is False
    assert out["payload"]["code"] == "target_no_isaac"


def test_convert_asset_is_dispatched_at_all(tmp_path):
    """动词进了 allowlist 却没进 _INBOUND，就是一条"合法但永远无人接"的口子。"""
    assert protocol.Verb.CONVERT_ASSET in verbs._INBOUND
    assert protocol.Verb.CONVERT_ASSET in protocol.CLOUD_TO_HELPER
    assert protocol.Verb.CONVERT_ASSET not in protocol.HELPER_TO_CLOUD
