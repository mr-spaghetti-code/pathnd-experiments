"""App-level tests: options, event mapping, session worker, web server. No real API calls."""
import asyncio, base64, io, json, queue, socket, sys, threading, time, urllib.request
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent import core  # noqa: E402
from agent import copilot  # noqa: E402
from agent import server  # noqa: E402
from claude_agent_sdk import (  # noqa: E402
    AssistantMessage, ResultMessage, StreamEvent, TextBlock, ToolResultBlock, ToolUseBlock, UserMessage, tool,
)


def _img_block():
    return core.image(Image.new("RGB", (32, 24), (200, 120, 90)))


@tool("fake_view", "test tool", {"type": "object", "properties": {}})
async def fake_view(args):
    return core.ok(core.text("ok"), _img_block())


# ---------- options / tools ----------
def test_make_options(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-dummy")      # never read the real key file in tests
    o = copilot.make_options(max_budget_usd=1.5)
    assert o.tools == [] and o.setting_sources == [] and o.strict_mcp_config
    assert set(o.mcp_servers) == {"pathnd"}
    assert o.allowed_tools and all(n.startswith("mcp__pathnd__") for n in o.allowed_tools)
    assert len(set(o.allowed_tools)) == len(o.allowed_tools)
    assert o.permission_mode == "dontAsk" and o.include_partial_messages
    assert o.max_budget_usd == 1.5 and o.max_turns == 30 and o.model == "claude-opus-5-5"
    assert o.env["ANTHROPIC_API_KEY"] == "sk-test-dummy"
    assert o.cwd and not str(o.cwd).startswith(str(core.ROOT))
    assert "unvalidated" in o.system_prompt and "view_slide" in o.system_prompt


def test_tools_loaded_and_unique():
    names = [t.name for t in copilot.load_tools()]
    assert names and len(names) == len(set(names))


def test_wrapped_handler_captures_images():
    got = []
    t = copilot._wrap(fake_view, lambda n, imgs: got.append((n, imgs)))
    res = asyncio.run(t.handler({}))
    assert res["content"][0]["text"] == "ok"
    assert got and got[0][0] == "fake_view" and got[0][1][0]["mimeType"] == "image/jpeg"
    assert fake_view.handler is not t.handler       # original tool untouched


# ---------- event mapping ----------
def _script():
    P = copilot.PREFIX
    return [
        StreamEvent(uuid="1", session_id="s", event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Looking "}}),
        StreamEvent(uuid="2", session_id="s", event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": "at H20.33.037"}}),
        AssistantMessage(content=[TextBlock("Looking at it"), ToolUseBlock("tu1", P + "fake_view", {"bid": "S001348", "donor": "x"})], model="m"),
        UserMessage(content=[ToolResultBlock("tu1", content=[{"type": "text", "text": "ok"}], is_error=False)]),
        AssistantMessage(content=[TextBlock("Done.")], model="m"),       # not streamed -> emitted from the block
        ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False, num_turns=2, session_id="s", total_cost_usd=0.01),
    ]


def test_event_mapper():
    m = copilot.EventMapper()
    t = copilot._wrap(fake_view, m.capture)          # real capture path: wrapped handler -> mapper
    asyncio.run(t.handler({}))
    ev = [e for msg in _script() for e in m(msg)]
    types = [e["type"] for e in ev]
    assert types == ["text_delta", "text_delta", "tool_use", "tool_result", "image", "text_delta", "done"]
    assert "H20" not in ev[1]["text"]
    assert ev[2] == {"type": "tool_use", "name": "fake_view", "input": {"bid": "S001348"}}
    assert ev[3]["n_images"] == 1 and ev[4]["data"] == _img_block()["data"] and ev[4]["name"] == "fake_view"
    assert not any(m.captured.values())             # consumed
    assert ev[5]["text"] == "Done."
    assert ev[6]["cost_usd"] == 0.01 and ev[6]["turns"] == 2 and ev[6]["subtype"] == "success"


def test_event_mapper_api_shape_fallback():
    m = copilot.EventMapper()
    m(AssistantMessage(content=[ToolUseBlock("t", "mcp__pathnd__x", {})], model="m"))
    ev = m(UserMessage(content=[ToolResultBlock("t", content=[{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QQ=="}}])]))
    assert [e["type"] for e in ev] == ["tool_result", "image"] and ev[1]["mimeType"] == "image/png"


# ---------- session worker with a fake SDK client ----------
class FakeClient:
    def __init__(self):
        self.queries, self.connected, self.disconnected = [], False, False

    async def connect(self):
        self.connected = True

    async def query(self, text):
        self.queries.append(text)

    async def receive_response(self):
        for msg in _script():
            await asyncio.sleep(0)
            yield msg

    async def interrupt(self):
        pass

    async def disconnect(self):
        self.disconnected = True


class FakeClientSession(copilot.CopilotSession):
    def __init__(self, client_cls=FakeClient):
        super().__init__(options=object())
        self.client_cls = client_cls; self.clients = []

    @property
    def client(self):
        return self.clients[-1]

    def _client(self):
        self.clients.append(self.client_cls())
        return self.clients[-1]


class FailingClient(FakeClient):
    async def connect(self):
        raise RuntimeError("no CLI")


class SlowClient(FakeClient):
    def __init__(self):
        super().__init__(); self.interrupted = 0

    async def receive_response(self):
        for msg in _script():
            await asyncio.sleep(0.01)
            yield msg

    async def interrupt(self):
        self.interrupted += 1


def test_session_connect_failure_terminates():
    async def go():
        s = FakeClientSession(FailingClient)
        a = await asyncio.wait_for(_collect(s.ask("x")), 5)
        b = await asyncio.wait_for(_collect(s.ask("y")), 5)     # a fresh worker retries, and also ends
        await s.close()
        return s, a, b

    s, a, b = asyncio.run(go())
    assert [e["type"] for e in a] == ["error"] and "no CLI" in a[0]["message"]
    assert [e["type"] for e in b] == ["error"] and len(s.clients) == 2


async def _collect(agen):
    return [e async for e in agen]


def test_session_abandoned_stream_interrupts_and_recovers():
    async def go():
        s = FakeClientSession(SlowClient)
        g = s.ask("first")
        first = await g.__anext__()
        await g.aclose()                             # browser went away mid-answer
        b = await asyncio.wait_for(_collect(s.ask("second")), 5)
        await s.close()
        return s, first, b

    s, first, b = asyncio.run(go())
    assert first["type"] == "text_delta"
    assert s.client.interrupted == 1 and len(s.clients) == 1
    assert [e["type"] for e in b] == ["text_delta", "text_delta", "tool_use", "tool_result", "text_delta", "done"]


def test_session_multi_turn():
    async def go():
        s = FakeClientSession()
        a = [e async for e in s.ask("first", viewing="S001348")]
        b = [e async for e in s.ask("second")]
        await s.close()
        return s, a, b

    s, a, b = asyncio.run(go())
    assert a[-1]["type"] == "done" and b[-1]["type"] == "done"
    assert s.client.queries[0].startswith("[The viewer currently shows slide S001348.]") and s.client.queries[1] == "second"
    assert s.client.connected and s.client.disconnected


# ---------- web server ----------
class FakeSession:
    instances = []

    def __init__(self):
        self.closed = False; self.asked = []; FakeSession.instances.append(self)

    async def ask(self, text, viewing=None):
        self.asked.append((text, viewing))
        yield {"type": "text_delta", "text": "Hello "}
        core.viewer("S001348", (0.1, 0.2, 0.3, 0.4), "m1", note=f"fake:{text}")
        yield {"type": "tool_use", "name": "view_slide", "input": {"bid": "S001348"}}
        yield {"type": "tool_result", "name": "view_slide", "is_error": False, "n_images": 0}
        yield {"type": "done", "cost_usd": 0.0, "turns": 1}

    async def close(self):
        self.closed = True


@pytest.fixture(scope="module")
def base_url():
    import uvicorn
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(server.create_app(FakeSession), host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True); th.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    assert srv.started
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True; th.join(5)


def _post(url, body, ctype="application/json"):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": ctype}, method="POST")
    return urllib.request.urlopen(req, timeout=10)


def _sse_events(resp):
    out, data = [], []
    for raw in resp:
        line = raw.decode().rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line and data:
            out.append(json.loads("\n".join(data))); data = []
    return out


def test_index(base_url):
    r = urllib.request.urlopen(base_url + "/", timeout=5)
    assert r.status == 200 and b"Path-ND Copilot" in r.read()
    assert urllib.request.urlopen(base_url + "/static/app.js", timeout=5).status == 200


def test_ask_streams_events(base_url):
    r = _post(base_url + "/api/ask", {"session_id": "test-sess-1", "text": "hi", "viewing": "S016b8b"})
    assert r.headers["content-type"].startswith("text/event-stream")
    ev = _sse_events(r)
    assert [e["type"] for e in ev] == ["text_delta", "tool_use", "tool_result", "done"]
    sess = [s for s in FakeSession.instances if s.asked and s.asked[0][0] == "hi"][0]
    assert sess.asked[0] == ("hi", "S016b8b")
    # same session id -> same session object
    _sse_events(_post(base_url + "/api/ask", {"session_id": "test-sess-1", "text": "again", "viewing": "../etc"}))
    assert sess.asked[1] == ("again", None)                        # invalid viewing id dropped
    assert json.load(_post(base_url + "/api/reset", {"session_id": "test-sess-1"}))["ok"] and sess.closed


def test_ask_rejects_bad_requests(base_url):
    for body, ctype, code in [({"session_id": "test-sess-2", "text": "x"}, "text/plain", 415),
                              ({"session_id": "a b", "text": "x"}, "application/json", 400),
                              ({"session_id": "test-sess-2", "text": "  "}, "application/json", 400)]:
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(base_url + "/api/ask", body, ctype)
        assert e.value.code == code


def test_viewer_events_sse(base_url):
    got: queue.Queue = queue.Queue()

    def reader():
        resp = urllib.request.urlopen(base_url + "/api/viewer-events", timeout=10)
        data = []
        for raw in resp:
            line = raw.decode().rstrip("\r\n")
            if line.startswith("data:"):
                data.append(line[5:].lstrip())
            elif not line and data:
                got.put(json.loads("\n".join(data))); data = []

    threading.Thread(target=reader, daemon=True).start()
    time.sleep(0.5)
    _sse_events(_post(base_url + "/api/ask", {"session_id": "test-sess-3", "text": "show"}))   # fake ask calls core.viewer()
    deadline = time.time() + 8
    while time.time() < deadline:
        ev = got.get(timeout=deadline - time.time())
        if ev.get("note") == "fake:show":
            assert ev["type"] == "view" and ev["bid"] == "S001348" and ev["overlay"] == "m1"
            assert ev["box"] == [0.1, 0.2, 0.3, 0.4]
            break
    else:
        pytest.fail("viewer event not delivered")
    # a newly opened stream replays the last viewer state
    resp = urllib.request.urlopen(base_url + "/api/viewer-events", timeout=10)
    data = []
    for raw in resp:
        line = raw.decode().rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line and data:
            assert json.loads("\n".join(data))["note"] == "fake:show"
            break
    resp.close()
