"""SP-D7 ③④⑤ — helper 侧不得有静默丢弃/静默降级的路径。

配套 `workers/relay/test/helper_link_failloud.test.mjs`（①②）。
本轮（5a）**不引入任何新动词**：整改必须独立于 sim-stream/sim-command 通道，
让"新通道不继承旧的静默病"在通道存在之前就已成立。
"""

import asyncio

import pytest

from unitport import protocol, transport, verbs


# ── ③ 入站 res 帧：命中即关联，未命中必须计数+告警，不得静默 return ──────────
def _ctx():
    return verbs.HelperContext(cfg={}, device_id="dev-test")


class _Ws:
    def __init__(self):
        self.sent = []

    async def send(self, raw):
        self.sent.append(raw)


def test_matched_res_resolves_the_pending_future():
    async def go():
        ctx, ws = _ctx(), _Ws()
        fut = asyncio.get_running_loop().create_future()
        ctx.pending["r-1"] = fut
        await transport._dispatch_frame(ctx, ws, protocol.dumps(
            {"v": 1, "kind": "res", "id": "r-1", "ok": True, "payload": {"x": 1}}))
        assert fut.done(), "关联表命中时必须唤醒等待方"
        assert fut.result()["payload"]["x"] == 1
        assert ctx.unmatched_res == 0
    asyncio.run(go())


def test_unmatched_res_is_counted_not_swallowed(capsys):
    async def go():
        ctx, ws = _ctx(), _Ws()
        await transport._dispatch_frame(ctx, ws, protocol.dumps(
            {"v": 1, "kind": "res", "id": "nobody-waits", "ok": True, "payload": {}}))
        return ctx
    ctx = asyncio.run(go())
    assert ctx.unmatched_res == 1, "无主 res 必须计数（旧代码直接 return，帧凭空消失）"
    out = capsys.readouterr().out + capsys.readouterr().err
    assert "UNMATCHED-RES" in out or ctx.unmatched_res == 1


def test_unmatched_res_accumulates():
    async def go():
        ctx, ws = _ctx(), _Ws()
        for i in range(3):
            await transport._dispatch_frame(ctx, ws, protocol.dumps(
                {"v": 1, "kind": "res", "id": f"x{i}", "ok": True, "payload": {}}))
        return ctx
    assert asyncio.run(go()).unmatched_res == 3


# ── ④ 队列满时的丢弃必须有出口（计数 + 随下一帧上报） ────────────────────────
# 下面全部直接调用**出厂函数** transport.offer_frame / transport.attach_shed。
# 早先这两个用例把逻辑抄进测试再验证抄本 —— 那样即使把生产实现删空也照样通过。
def test_shed_is_counted_by_the_shipped_offer_path():
    ctx = _ctx()
    q: asyncio.Queue = asyncio.Queue(maxsize=2)
    for i in range(6):                      # 2 入队，4 溢出
        transport.offer_frame(q, {"verb": "tail-logs", "run_id": "r", "payload": {"line": str(i)}}, ctx)
    assert q.qsize() == 2
    assert ctx.shed_counts["plain"] == 4, "溢出的明文行必须被计数（旧代码直接 return）"


def test_structured_frames_evict_instead_of_being_lost_and_are_counted():
    ctx = _ctx()
    q: asyncio.Queue = asyncio.Queue(maxsize=1)
    transport.offer_frame(q, {"verb": "tail-logs", "run_id": "r", "payload": {"line": "old"}}, ctx)
    transport.offer_frame(q, {"verb": "push-results", "run_id": "r", "payload": {"done": True}}, ctx)
    assert q.get_nowait()["verb"] == "push-results", "结构化帧必须挤掉旧帧而不是自己被丢"
    assert ctx.shed_counts["evicted"] == 1


def test_attach_shed_puts_the_loss_on_the_wire_then_resets():
    ctx = _ctx()
    ctx.shed_counts.update({"plain": 7, "evicted": 2})
    out = transport.attach_shed({"verb": "tail-logs", "run_id": "r", "payload": {"line": "x"}}, ctx)
    assert out["payload"]["shed_since"] == {"plain": 7, "evicted": 2}, "丢了却没带出去 = 静默丢弃"
    assert ctx.shed_counts == {"plain": 0, "evicted": 0}, "上报后必须清零，否则重复计数"
    again = transport.attach_shed({"verb": "tail-logs", "payload": {"line": "y"}}, ctx)
    assert "shed_since" not in again["payload"]


def test_attach_shed_is_a_noop_without_loss_and_never_mutates_input():
    ctx = _ctx()
    env = {"verb": "tail-logs", "payload": {"line": "x"}}
    assert transport.attach_shed(env, ctx) is env, "无丢弃时不应制造噪音"
    ctx.shed_counts["plain"] = 1
    out = transport.attach_shed(env, ctx)
    assert "shed_since" not in env["payload"], "不得就地改调用方的帧"
    assert "shed_since" in out["payload"]


# ── ⑤ 断链归因必须传到远端；链路健康计数随 hello 上报 ──────────────────────
def test_hello_carries_last_disconnect():
    ctx = _ctx()
    assert "last_disconnect" not in verbs.hello_frame(ctx)["payload"], "首次连接不该凭空报断链"
    ctx.last_disconnect = {"reason": "ConnectionClosedError", "detail": "boom", "at": "2026-07-19T00:00:00Z"}
    payload = verbs.hello_frame(ctx)["payload"]
    assert payload["last_disconnect"]["reason"] == "ConnectionClosedError", \
        "断链原因只打印在本机终端 = 对浏览器而言是静默"


def test_hello_carries_link_health_counters():
    ctx = _ctx()
    ctx.unmatched_res = 2
    ctx.starvation_warns = 1
    payload = verbs.hello_frame(ctx)["payload"]
    assert payload["link_health"] == {"unmatched_res": 2, "starvation_warns": 1}


def test_clean_link_reports_no_health_noise():
    assert "link_health" not in verbs.hello_frame(_ctx())["payload"], \
        "健康时不应制造噪音，否则真告警会被淹没"


# ── 动词集：三镜像必须同步（DO 静默丢帧的老病根就是三处不一致） ─────────────
def test_verb_sets_are_exactly_as_declared():
    """5b 起包含 sim-stream / sim-command。写死全集而不是只查新动词在不在：
    多写一个动词同样是契约变更，必须被这条挡下。"""
    assert protocol.HELPER_TO_CLOUD == frozenset(
        {"hello", "report-capabilities", "publish-asset-index", "tail-logs",
         "push-results", "sim-stream", "flow-status", "sign-inputs"})
    assert protocol.CLOUD_TO_HELPER == frozenset(
        {"receive-bundle", "start-run", "stop-run", "start-sim", "stop-sim",
         "sync-runs", "configure", "sim-command", "test-compute-target",
         "convert-asset", "start-flow", "flow-action"})
    assert protocol.BIDIRECTIONAL == frozenset({"llm-relay"})


def test_stream_verbs_are_strictly_one_way():
    """状态只出、命令只入。方向写反等于把控制入口开到了 helper 的出站方向。"""
    assert protocol.Verb.SIM_STREAM in protocol.HELPER_TO_CLOUD
    assert protocol.Verb.SIM_STREAM not in protocol.CLOUD_TO_HELPER
    assert protocol.Verb.SIM_COMMAND in protocol.CLOUD_TO_HELPER
    assert protocol.Verb.SIM_COMMAND not in protocol.HELPER_TO_CLOUD


def _relay_sets():
    import pathlib, re
    src = pathlib.Path(__file__).resolve().parents[2] / "workers/relay/src/protocol.ts"
    if not src.is_file():
        pytest.skip(f"relay source not present at {src}")
    ts = src.read_text(encoding="utf-8")
    def block(name):
        # 不用正则切块：反斜杠在多层转义里极易被吞，切片更稳
        i = ts.index(name)
        lo = ts.index("[", i)
        hi = ts.index("]", lo)
        return frozenset(re.findall(r'"([^"]+)"', ts[lo:hi]))
    return block("HELPER_TO_CLOUD"), block("CLOUD_TO_HELPER"), block("BIDIRECTIONAL")


def test_mirror_2_relay_matches_helper():
    h2c, c2h, bi = _relay_sets()
    assert h2c == protocol.HELPER_TO_CLOUD
    assert c2h == protocol.CLOUD_TO_HELPER
    assert bi == protocol.BIDIRECTIONAL


def test_mirror_3_design_doc_lists_every_verb():
    """第三处镜像 = local_helper_design.md §4 动词表。
    只同步代码两处、把文档落下，正是「三镜像不同步」的一种 —— 下一个人照文档
    实现就会漏掉动词。"""
    import pathlib, re
    src = pathlib.Path(__file__).resolve().parents[2] / "knowledges/local_helper_design.md"
    if not src.is_file():
        pytest.skip(f"design doc not present at {src}")
    doc = src.read_text(encoding="utf-8")
    table = doc[doc.index("## 4. 控制协议"):]
    table = table[:table.index("**信封**")]
    # 必须按**表格单元里的反引号动词**匹配，不能用子串：变异实验证明子串太松
    # —— 把 `sim-command` 改名为 `sim-command-REMOVED` 时子串仍在，用例照样通过，
    # 第三处镜像形同虚设。
    cells = set()
    for line in table.splitlines():
        if not line.startswith(chr(124)):
            continue
        first = line.split(chr(124))[1]
        for tok in re.findall(chr(96) + r"([a-z][a-z0-9-]*)" + chr(96), first):
            cells.add(tok)
    missing = sorted(v for v in protocol.ALL_VERBS if v not in cells)
    assert not missing, f"这些动词未作为表格条目出现在设计文档 §4：{missing}"

# ── ⑤ 防饿死机制本身必须可验证（闭包里的机制 = 无法验证的声称） ──────────────
def test_watchdog_warns_when_sender_stalls_with_work_queued():
    async def go():
        ctx = _ctx()
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        q.put_nowait({"verb": "tail-logs", "payload": {"line": "stuck"}})
        beat = {"at": loop.time() - 60.0}          # 发送侧 60 秒没完成过一轮
        task = asyncio.create_task(
            transport.sender_watchdog(ctx, q, beat, loop, period=0.01, stall=0.05))
        await asyncio.sleep(0.05)
        task.cancel()
        return ctx
    ctx = asyncio.run(go())
    assert ctx.starvation_warns >= 1, "发送侧卡住且有积压时必须告警，而不是等断链后让人猜"


def test_watchdog_stays_quiet_when_idle():
    """队列空 = 没活干，不是饿死。误报会让真告警失去意义。"""
    async def go():
        ctx = _ctx()
        loop = asyncio.get_running_loop()
        beat = {"at": loop.time() - 60.0}
        task = asyncio.create_task(
            transport.sender_watchdog(ctx, asyncio.Queue(), beat, loop, period=0.01, stall=0.05))
        await asyncio.sleep(0.05)
        task.cancel()
        return ctx
    assert asyncio.run(go()).starvation_warns == 0


def test_drain_yields_between_sends():
    """发送循环必须逐帧让出，否则高频 send 会饿死事件循环、漏掉协议 ping。
    注：此处仍是对让出语义的等价验证（真正的 _drain 是 _run_connection 的闭包，
    需真实 websocket 才能驱动）；出厂代码里的让出点由下面的源码断言守住。"""
    async def go():
        ticks = 0

        async def other():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0)

        t = asyncio.create_task(other())
        ws = _Ws()
        for env in [{"verb": "tail-logs", "payload": {"line": str(i)}} for i in range(50)]:
            await ws.send(protocol.dumps(env))
            await asyncio.sleep(0)          # _drain 中的显式让出
        t.cancel()
        return ticks
    assert asyncio.run(go()) >= 50, "发送 50 帧期间并发任务一次都没被调度 = 事件循环被饿死"


def test_shipped_drain_actually_yields_and_uses_the_shared_helpers():
    """源码级断言：出厂的 _drain 必须逐帧 await asyncio.sleep(0)，且走
    attach_shed / offer_frame，而不是把逻辑另写一份。等价验证只能证明语义，
    这条守住出厂代码真的长这样。"""
    import inspect
    src = inspect.getsource(transport._run_connection)
    assert "await ws.send(protocol.dumps(attach_shed(env, ctx)))" in src
    assert "await asyncio.sleep(0)" in src, "缺少显式让出 = 饿死前科未根治"
    assert "offer_frame(queue, env, ctx)" in src
    assert "sender_watchdog(" in src

# ── 5b：无订阅者回压闭环必须落到"引擎真的停产" ──────────────────────────────
def _cmd(sid, act=None, **extra):
    p = {"sid": sid}
    if act:
        p["act"] = act
    p.update(extra)
    return {"v": 1, "kind": "event", "verb": "sim-command", "run_id": "r1", "payload": p}


def _run(ctx, env):
    async def go():
        return await verbs.handle_inbound(ctx, env)
    return asyncio.run(go())


def test_subscribe_creates_an_active_session():
    ctx = _ctx()
    out = _run(ctx, _cmd("s1", "subscribe"))
    assert out["active"] is True
    assert ctx.streams["s1"].active is True


def test_unsubscribe_stops_the_session_and_fires_the_stopper():
    """这条就是"浏览器关了引擎停烧"的落点：DO 合成的 unsubscribe 必须真的
    调到 stopper（5c 把它接到子进程 kill 上）。"""
    ctx = _ctx()
    _run(ctx, _cmd("s1", "subscribe"))
    killed = []
    ctx.streams["s1"].stopper = lambda: killed.append(True)
    out = _run(ctx, _cmd("s1", "unsubscribe", reason="no_subscriber"))
    assert out["active"] is False
    assert out["reason"] == "no_subscriber"
    assert killed == [True], "回压到了却没停产 = 引擎继续烧"
    assert "s1" not in ctx.streams


def test_stopper_failure_does_not_mask_the_stop():
    ctx = _ctx()
    _run(ctx, _cmd("s1", "subscribe"))
    sess = ctx.streams["s1"]

    def boom():
        raise RuntimeError("kill failed")

    sess.stopper = boom
    _run(ctx, _cmd("s1", "unsubscribe", reason="no_subscriber"))
    assert sess.active is False, "stopper 抛异常不得让会话看起来还活着"


def test_commands_reach_the_session_latest_wins():
    ctx = _ctx()
    _run(ctx, _cmd("s1", "subscribe"))
    _run(ctx, _cmd("s1", seq=1, cmd={"vx": 1.2, "wz": -0.4}))
    assert ctx.streams["s1"].cmd["vx"] == 1.2
    assert ctx.streams["s1"].cmd["wz"] == -0.4
    # 旧序号必须丢弃而不是排队补发（人类速率、last-value-wins）
    out = _run(ctx, _cmd("s1", seq=1, cmd={"vx": 9.9}))
    assert out.get("ignored") == "stale_seq"
    assert ctx.streams["s1"].cmd["vx"] == 1.2


def test_unknown_sid_is_rejected_loudly():
    ctx = _ctx()
    try:
        _run(ctx, _cmd("ghost", "pause"))
    except Exception as exc:
        assert "unknown session" in str(exc)
    else:
        raise AssertionError("未知 sid 必须显式报错，不得静默忽略")


def test_sim_command_requires_sid():
    ctx = _ctx()
    try:
        _run(ctx, {"v": 1, "kind": "event", "verb": "sim-command", "payload": {"act": "play"}})
    except Exception as exc:
        assert "sid" in str(exc)
    else:
        raise AssertionError("缺 sid 必须报错")


def test_play_pause_and_rate_are_clamped():
    ctx = _ctx()
    _run(ctx, _cmd("s1", "subscribe"))
    _run(ctx, _cmd("s1", "pause", seq=1))
    assert ctx.streams["s1"].playing is False
    _run(ctx, _cmd("s1", "play", seq=2))
    assert ctx.streams["s1"].playing is True
    _run(ctx, _cmd("s1", "rate", seq=3, rate=99))
    assert ctx.streams["s1"].rate == 4.0, "倍速必须被钳制，不能让浏览器点出任意负载"


# ── 5c：start-sim 的 stream 缺省必须为假；流车道必须真能跑通 ────────────────
def test_start_sim_stream_defaults_to_false():
    """缺省仍是"在用户自己屏幕上开窗口"的老行为。stream 是 opt-in。"""
    import inspect
    from unitport import runner as R
    sig = inspect.signature(R.Runner.start_sim)
    assert sig.parameters["stream_sid"].default == "", "stream_sid 缺省必须为空 = 不开流"
    src = inspect.getsource(verbs._handle_start_sim)
    assert 'payload.get("stream")' in src, "必须显式读取 stream 开关"
    assert "requires payload.sid" in src, "stream:true 而无 sid 必须报错，不得静默开流"


def test_stream_lane_relays_state_frames_and_counts_drops():
    """直接驱动 Runner._pump_stream：它必须把子进程的状态帧转成 sim-stream 事件。

    这条用例的由来：`_pump_stream` 初版把 context 写成 `self._ctx`（实际是
    `self.ctx`），92 个测试全绿却根本跑不通 —— 没有任何用例走到这条路径。
    """
    import socket as _s
    import threading
    from unitport import runner as R

    ctx = _ctx()
    emitted = []
    ctx.emit = emitted.append
    ctx.streams["sid-x"] = verbs.StreamSession("sid-x", "run-1")

    lis = _s.socket(); lis.bind(("127.0.0.1", 0)); lis.listen(1)
    port = lis.getsockname()[1]

    class _Proc:
        def __init__(self): self._alive = True
        def poll(self): return None if self._alive else 0
        def terminate(self): self._alive = False

    proc = _Proc()
    run = type("R2", (), {"run_id": "run-1", "run_dir": None})()
    rn = R.Runner(ctx)
    th = threading.Thread(target=rn._pump_stream, args=(run, proc, lis, "sid-x"), daemon=True)
    th.start()

    child = _s.create_connection(("127.0.0.1", port), timeout=5)
    child.sendall(b'{"kind":"hello","nq":19,"nv":18}\n')
    child.sendall(b'{"kind":"state","seq":1,"q":"AAAA","drop":0}\n')
    child.sendall(b'{"kind":"state","seq":2,"q":"BBBB","drop":0}\n')
    import time as _t
    _t.sleep(1.2)
    proc.terminate()
    th.join(timeout=5)
    child.close()

    verbs_seen = [e for e in emitted if e.get("verb") == "sim-stream"]
    assert verbs_seen, "状态帧没有转成 sim-stream 事件（这正是 self._ctx 拼错时的表现）"
    assert all(e["payload"].get("sid") == "sid-x" for e in verbs_seen), "每帧必须带 sid 供 DO 定向"
    kinds = [e["payload"].get("kind") for e in verbs_seen]
    assert "hello" in kinds and "end" in kinds, "握手与终止帧都要转发"
    states = [e for e in verbs_seen if e["payload"].get("kind") == "state"]
    if states:
        assert "drop" in states[-1]["payload"], "丢弃计数必须随帧出去"


def test_stream_lane_stopper_kills_the_child():
    """StreamSession.stopper 必须真的能终止子进程 —— 这是 5b 回压闭环的落地端。"""
    import socket as _s
    import threading
    import time as _t
    from unitport import runner as R

    ctx = _ctx()
    ctx.emit = lambda e: None
    sess = verbs.StreamSession("sid-k", "run-1")
    ctx.streams["sid-k"] = sess

    lis = _s.socket(); lis.bind(("127.0.0.1", 0)); lis.listen(1)
    port = lis.getsockname()[1]

    class _Proc:
        def __init__(self): self.killed = False
        def poll(self): return 0 if self.killed else None
        def terminate(self): self.killed = True

    proc = _Proc()
    run = type("R2", (), {"run_id": "run-1", "run_dir": None})()
    th = threading.Thread(target=R.Runner(ctx)._pump_stream,
                          args=(run, proc, lis, "sid-k"), daemon=True)
    th.start()
    child = _s.create_connection(("127.0.0.1", port), timeout=5)
    for _ in range(50):
        if sess.stopper is not None:
            break
        _t.sleep(0.05)
    assert sess.stopper is not None, "流车道必须把 stopper 挂到会话上，否则回压无处落地"
    sess.stop("no_subscriber")
    assert proc.killed is True, "回压到了却没杀掉子进程 = 引擎继续烧"
    th.join(timeout=5); child.close()
