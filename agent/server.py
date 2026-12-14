"""Path-ND Copilot web server: chat (left: Explorer slide viewer iframe, right: chat) on 127.0.0.1:8791.

    bench/.venv/bin/python agent/server.py [--port 8791] [--model claude-opus-5-5] [--budget 2.0]

Routes
  GET  /                   agent/static/index.html
  GET  /static/...         static assets
  POST /api/ask            {session_id, text, viewing?} -> SSE stream of CopilotSession events
  GET  /api/viewer-events  SSE stream of core.BUS viewer commands (open slide / zoom / overlay)
  POST /api/reset          {session_id} -> closes that conversation
"""
from __future__ import annotations

import argparse, asyncio, contextlib, json, logging, re, sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import core  # noqa: E402
sys.modules.setdefault("core", core)

from sse_starlette.sse import EventSourceResponse  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import FileResponse, JSONResponse  # noqa: E402
from starlette.routing import Mount, Route  # noqa: E402
from starlette.middleware import Middleware  # noqa: E402
from starlette.middleware.trustedhost import TrustedHostMiddleware  # noqa: E402
from starlette.staticfiles import StaticFiles  # noqa: E402

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
SID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
BID_RE = re.compile(r"^S[0-9a-f]{6}$")
LOOPBACK_ORIGIN = re.compile(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$")
ALLOWED_HOSTS = ["127.0.0.1", "localhost", "[::1]"]      # Host header check against DNS rebinding
log = logging.getLogger("pathnd.server")


def safe_error(e: BaseException) -> str:
    from agent.copilot import safe_error as f
    return f(e)


def default_factory(model: str = "claude-opus-5-5", budget: float = 2.0) -> Callable:
    def make():
        from agent.copilot import CopilotSession
        return CopilotSession(model=model, max_budget_usd=budget)
    return make


def create_app(session_factory: Callable | None = None) -> Starlette:
    factory = session_factory or default_factory()
    sessions: dict[str, object] = {}
    locks: dict[str, asyncio.Lock] = {}

    async def index(request: Request):
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    async def _body(request: Request):
        # Exact media type, not a substring: "text/plain; x=application/json" is a CORS-simple request that any
        # web page could send cross-origin to spend API budget. Same reason for the Origin check.
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return None, JSONResponse({"error": "send application/json"}, status_code=415)
        origin = request.headers.get("origin")
        if origin and not LOOPBACK_ORIGIN.match(origin):
            return None, JSONResponse({"error": "cross-origin request refused"}, status_code=403)
        try:
            b = await request.json()
        except Exception:
            return None, JSONResponse({"error": "invalid JSON"}, status_code=400)
        sid = str(b.get("session_id", ""))
        if not SID_RE.match(sid):
            return None, JSONResponse({"error": "bad session_id"}, status_code=400)
        return b, None

    async def ask(request: Request):
        b, bad = await _body(request)
        if bad:
            return bad
        sid, text = b["session_id"], str(b.get("text", "")).strip()
        if not text:
            return JSONResponse({"error": "empty question"}, status_code=400)
        viewing = b.get("viewing")
        viewing = viewing if isinstance(viewing, str) and BID_RE.match(viewing) else None
        if sid not in sessions:
            try:
                sessions[sid] = factory()
            except Exception as e:
                log.exception("session start failed")
                return JSONResponse({"error": f"could not start the agent: {safe_error(e)}"}, status_code=500)
        sess, lock = sessions[sid], locks.setdefault(sid, asyncio.Lock())

        async def stream():
            if lock.locked():
                yield {"event": "message", "data": json.dumps({"type": "error", "message": "still answering the previous question"})}
                return
            async with lock:
                try:
                    async with contextlib.aclosing(sess.ask(text, viewing=viewing)) as events:
                        async for ev in events:      # closing on disconnect makes the session interrupt the turn
                            yield {"event": "message", "data": json.dumps(ev)}
                except Exception as e:
                    log.exception("ask failed")
                    yield {"event": "message", "data": json.dumps({"type": "error", "message": safe_error(e)})}

        return EventSourceResponse(stream(), ping=15)

    async def reset(request: Request):
        b, bad = await _body(request)
        if bad:
            return bad
        sess = sessions.pop(b["session_id"], None)
        locks.pop(b["session_id"], None)
        if sess is not None and hasattr(sess, "close"):
            await sess.close()
        return JSONResponse({"ok": True})

    async def viewer_events(request: Request):
        q = core.BUS.subscribe()

        async def stream():
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:   # timeout so events put from other threads are still picked up
                        ev = await asyncio.wait_for(q.get(), 1.0)
                    except asyncio.TimeoutError:
                        continue
                    yield {"event": "view", "data": json.dumps(core.scrub(ev))}
            finally:
                core.BUS.unsubscribe(q)

        return EventSourceResponse(stream(), ping=15)

    async def shutdown():
        for s in list(sessions.values()):
            if hasattr(s, "close"):
                try:
                    await s.close()
                except Exception:
                    pass
        sessions.clear()

    routes = [Route("/", index), Route("/api/ask", ask, methods=["POST"]), Route("/api/reset", reset, methods=["POST"]),
              Route("/api/viewer-events", viewer_events)]
    if STATIC.exists():
        routes.append(Mount("/static", StaticFiles(directory=STATIC), name="static"))
    @contextlib.asynccontextmanager
    async def lifespan(app):
        yield
        await shutdown()

    app = Starlette(routes=routes, lifespan=lifespan,
                    middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)])
    app.state.sessions = sessions
    return app


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--budget", type=float, default=2.0, help="max USD per conversation")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(create_app(default_factory(a.model, a.budget)), host="127.0.0.1", port=a.port, log_level="info")


if __name__ == "__main__":
    main()
