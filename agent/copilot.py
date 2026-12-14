"""Path-ND Copilot: a Claude Agent SDK agent whose only tools are in-process MCP tools over the
local neuropathology pipeline (cohort QC, marker burden, slide views, similarity search, grey matter).

    python agent/copilot.py "Which DLPFC slides have the highest AT8 burden?"

No built-in Claude Code tools (no Bash/Read/Write/web) are enabled, project settings and CLAUDE.md
are not loaded, and the CLI runs in a neutral temp directory.
"""
from __future__ import annotations

import asyncio, dataclasses, logging, os, re, sys, tempfile
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, AsyncIterator, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import core  # noqa: E402
sys.modules.setdefault("core", core)        # tool modules that fall back to `import core` share the same BUS

from claude_agent_sdk import (  # noqa: E402
    AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient, ResultMessage, StreamEvent, SystemMessage,
    TextBlock, ToolResultBlock, ToolUseBlock, UserMessage, create_sdk_mcp_server,
)

log = logging.getLogger("pathnd.copilot")
SERVER_NAME = "pathnd"
PREFIX = f"mcp__{SERVER_NAME}__"
DEFAULT_MODEL = "claude-opus-5-5"
MAX_BUFFER = 32 * 1024 * 1024                 # bytes per JSON line from the CLI
IMAGE_MIME = {"image/jpeg", "image/png", "image/webp", "image/gif"}

SYSTEM = """You are the Path-ND Copilot, a neuropathology assistant for the Path-ND / 10,000 Brains team. \
You work over 672 digitised SEA-AD immunohistochemistry slides through a set of tools, and the user sees a \
slide viewer next to this chat that your tools can drive.

The data
- Slides are named only by blind ids such as S001348. There is no other way to refer to them.
- Regions: DLPFC (dorsolateral prefrontal cortex), MTG (middle temporal gyrus), HIP-MEC (hippocampus and \
medial entorhinal cortex), V1-V2 (primary and secondary visual cortex).
- Stains: AT is a double stain for AT8 (phospho-tau, marker 1, m1) and pTDP-43 (marker 2, m2). I6 is a double \
stain for 6E10 (amyloid-beta, marker 1, m1) and Iba1 (microglia, marker 2, m2).
- Marker burden (m1, m2) is the fraction of tissue area in that chromogen's colour family. It is a pixel-colour \
measure, not a count of plaques, tangles or cells.
- Validation against the lab's HALO analysis (within-region Spearman correlation): AT8 0.90 and 6E10 0.70 are \
validated. pTDP-43 (0.31) and Iba1 (0.42) are unvalidated: whenever you report them, say they are unvalidated \
and treat them as rough.
- QC measures: tissue area (mm2), focus (Laplacian variance, higher is sharper), fold and tear fractions, pen \
ink area, plus proposed (not yet calibrated) thresholds and flags.
- Grey-matter segmentation and similarity search come from models trained or indexed on this cohort; treat \
their outputs as model estimates.

How to work
- Use the tools to get numbers; do not guess them. Cite numbers with units (%, mm2, um) and say which slide \
they come from.
- Look before you describe. Before making any visual claim about tissue (what a region looks like, where a \
stain sits, whether something is an artefact), call view_slide or zoom and examine the image. Say plainly if \
the image is too coarse to tell.
- Drive the viewer so the user sees what you are discussing: when you talk about a slide or a region of it, \
open it there with the right overlay and box.
- Say when something is uncertain, unvalidated, or a model estimate, and suggest how to check it.
- You have no clinical, diagnostic or donor information (no diagnosis, staging, age, sex, genotype or \
cognition) and must not try to infer or guess donor identity or diagnosis from the slides. If asked, explain \
that this data is not available to you. Different slides may come from the same donor; similarity search \
can exclude same-donor tiles without revealing who the donor is.
- If a tool returns an error, read it and try a corrected call (for example, list_slides to find a valid id).
- Keep answers short and plain, for a team that includes non-specialists. Use a small table when comparing \
several slides. Prefer one clear finding over many hedged ones."""


_PATH_RE = re.compile(r"(?:s3|gs)://\S+|(?:/home|/mnt|/media|/data|/tmp)/\S+|\S+\.svs\b")


def safe_error(e: BaseException) -> str:
    """Exception text for the browser / transcripts: type + message with paths, bucket URIs, case names and the
    API key removed, capped at 300 chars. Full detail stays in the server log."""
    msg = f"{type(e).__name__}: {e}"
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key and len(key) > 8:
        msg = msg.replace(key, "[redacted]")
    msg = re.sub(r"sk-ant-[A-Za-z0-9_-]+", "[redacted]", msg)
    msg = core.CASE_RE.sub("[redacted]", _PATH_RE.sub("[path]", msg))
    return msg[:300]


# ---------- tools / server ----------
def load_tools() -> list:
    """All tools from the registry (agent/tools/__init__.py: ALL_TOOLS, unique names)."""
    from agent.tools import ALL_TOOLS
    return list(ALL_TOOLS)


def _wrap(t, sink: Callable[[str, list[dict]], None]):
    """Return a copy of tool t whose handler also reports the image blocks it returns to `sink`."""
    orig = t.handler

    async def handler(args):
        res = await orig(args)
        try:
            imgs = [b for b in (res or {}).get("content", []) if isinstance(b, dict) and b.get("type") == "image"]
            sink(t.name, imgs)
        except Exception:                            # never let UI bookkeeping break a tool call
            log.exception("image capture failed for %s", t.name)
        return res

    return dataclasses.replace(t, handler=handler)


def make_server(image_sink: Callable[[str, list[dict]], None] | None = None, tools: list | None = None):
    tools = load_tools() if tools is None else tools
    if image_sink:
        tools = [_wrap(t, image_sink) for t in tools]
    return create_sdk_mcp_server(name=SERVER_NAME, version="0.1.0", tools=tools), [t.name for t in tools]


def make_options(model: str = DEFAULT_MODEL, max_budget_usd: float = 2.0, max_turns: int = 30,
                 effort: str | None = None, image_sink=None, tools: list | None = None) -> ClaudeAgentOptions:
    server, names = make_server(image_sink, tools)
    core.load_api_key()                              # no-op if ANTHROPIC_API_KEY is already set
    workdir = Path(tempfile.gettempdir()) / "pathnd-copilot"
    workdir.mkdir(exist_ok=True)
    kw: dict[str, Any] = {}
    if effort:
        kw["effort"] = effort
    return ClaudeAgentOptions(
        mcp_servers={SERVER_NAME: server},
        strict_mcp_config=True,                      # ignore the user's other MCP servers/plugins
        tools=[],                                    # no built-in tools at all
        allowed_tools=[PREFIX + n for n in names],
        permission_mode="dontAsk",                   # pre-approved tools run; anything else is denied
        system_prompt=SYSTEM,
        model=model,
        max_turns=max_turns,
        max_budget_usd=max_budget_usd,
        setting_sources=[],                          # no CLAUDE.md, no user/project settings
        plugins=[],
        include_partial_messages=True,
        # A 1024 px zoom JPEG is ~600 kB of base64 and the CLI echoes tool results (image included) on
        # stdout; the SDK's default 1 MB line buffer then aborts the turn (seen in the first E2E run).
        max_buffer_size=MAX_BUFFER,
        cwd=str(workdir),
        env={"ANTHROPIC_API_KEY": os.environ["ANTHROPIC_API_KEY"]},
        **kw,
    )


# ---------- message -> UI events ----------
def _short(name: str) -> str:
    return name[len(PREFIX):] if name.startswith(PREFIX) else name


def _block_images(content: Any) -> list[dict]:
    """Images inside an echoed tool result, in either MCP or Anthropic API shape."""
    out = []
    for b in content if isinstance(content, list) else []:
        if not isinstance(b, dict) or b.get("type") != "image":
            continue
        if "data" in b:
            out.append({"data": b["data"], "mimeType": b.get("mimeType", "image/jpeg")})
        elif isinstance(b.get("source"), dict) and b["source"].get("data"):
            out.append({"data": b["source"]["data"], "mimeType": b["source"].get("media_type", "image/jpeg")})
    return out


class EventMapper:
    """Turns SDK messages into the UI event dicts. Separate from the client so it is unit-testable."""

    def __init__(self):
        self.names: dict[str, str] = {}              # tool_use_id -> tool name
        self.captured: dict[str, deque] = defaultdict(deque)   # tool name -> FIFO of image lists
        self.streamed = 0                            # chars of text streamed since the last AssistantMessage

    def capture(self, name: str, imgs: list[dict]) -> None:
        q = self.captured[_short(name)]
        q.append(imgs)
        while len(q) > 20:                           # results whose tool_result never arrived
            q.popleft()

    def __call__(self, msg) -> list[dict]:
        ev: list[dict] = []
        if isinstance(msg, StreamEvent):
            e = msg.event or {}
            if msg.parent_tool_use_id is None and e.get("type") == "content_block_delta":
                d = e.get("delta") or {}
                if d.get("type") == "text_delta" and d.get("text"):
                    self.streamed += len(d["text"]); ev.append({"type": "text_delta", "text": core.CASE_RE.sub("[redacted]", d["text"])})
        elif isinstance(msg, AssistantMessage):
            for b in msg.content:
                if isinstance(b, TextBlock) and not self.streamed and b.text:
                    ev.append({"type": "text_delta", "text": core.CASE_RE.sub("[redacted]", b.text)})
                elif isinstance(b, ToolUseBlock):
                    self.names[b.id] = b.name
                    ev.append({"type": "tool_use", "name": _short(b.name), "input": core.scrub(b.input)})
            self.streamed = 0
        elif isinstance(msg, UserMessage) and isinstance(msg.content, list):
            for b in msg.content:
                if not isinstance(b, ToolResultBlock):
                    continue
                name = self.names.pop(b.tool_use_id, "?")
                q = self.captured.get(_short(name))
                imgs = list(q.popleft()) if q else []
                if not imgs:
                    imgs = _block_images(b.content)
                imgs = [i for i in imgs if i.get("mimeType") in IMAGE_MIME]
                ev.append({"type": "tool_result", "name": _short(name), "is_error": bool(b.is_error), "n_images": len(imgs)})
                ev.extend({"type": "image", "name": _short(name), "data": i["data"], "mimeType": i["mimeType"]} for i in imgs)
        elif isinstance(msg, ResultMessage):
            ev.append({"type": "done", "cost_usd": msg.total_cost_usd, "turns": msg.num_turns, "subtype": msg.subtype,
                       "is_error": bool(msg.is_error), "permission_denials": len(msg.permission_denials or [])})
        return ev


# ---------- multi-turn session ----------
class CopilotSession:
    """One conversation. A single worker task owns the ClaudeSDKClient (connect, every turn, disconnect),
    because the client must not be used across asyncio tasks; ask() talks to it through queues."""

    def __init__(self, model: str = DEFAULT_MODEL, max_budget_usd: float = 2.0, max_turns: int = 30,
                 effort: str | None = None, options: ClaudeAgentOptions | None = None):
        self.mapper = EventMapper()
        self.options = options or make_options(model, max_budget_usd, max_turns, effort, image_sink=self.mapper.capture)
        self._inbox: asyncio.Queue = asyncio.Queue()
        self._task: asyncio.Task | None = None

    def _client(self) -> ClaudeSDKClient:          # overridable in tests
        return ClaudeSDKClient(self.options)

    async def _worker(self):
        client = self._client()
        try:
            await client.connect()
        except Exception as e:
            log.exception("agent connect failed")
            msg = f"could not start the agent: {safe_error(e)}"
            while not self._inbox.empty():           # fail the pending asks; the next ask starts a fresh worker
                item = self._inbox.get_nowait()
                if item is not None:
                    item[1].put_nowait({"type": "error", "message": msg}); item[1].put_nowait({"type": "_end"})
            return
        try:
            while True:
                item = await self._inbox.get()
                if item is None:
                    break
                text, out, cancel = item
                interrupted = False
                try:
                    await client.query(text)
                    async for msg in client.receive_response():
                        if cancel.is_set() and not interrupted:
                            interrupted = True
                            try:
                                await client.interrupt()
                            except Exception:
                                pass
                        for ev in self.mapper(msg):
                            out.put_nowait(ev)
                except Exception as e:
                    log.exception("turn failed")
                    out.put_nowait({"type": "error", "message": safe_error(e)})
                out.put_nowait({"type": "_end"})
        finally:
            try:
                await client.disconnect()
            except Exception:
                pass

    async def ask(self, text: str, viewing: str | None = None) -> AsyncIterator[dict]:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._worker())
        if viewing:
            text = f"[The viewer currently shows slide {viewing}.]\n{text}"
        out: asyncio.Queue = asyncio.Queue(); cancel = asyncio.Event()
        await self._inbox.put((text, out, cancel))
        finished = False
        try:
            while True:
                ev = await out.get()
                if ev["type"] == "_end":
                    finished = True
                    return
                yield ev
        finally:
            if not finished:
                cancel.set()                         # reader went away: the worker interrupts and drains the turn

    async def close(self):
        if self._task and not self._task.done():
            await self._inbox.put(None)
            try:
                await asyncio.wait_for(self._task, 15)
            except (asyncio.TimeoutError, Exception):
                self._task.cancel()


# ---------- CLI ----------
async def _main(question: str):
    s = CopilotSession()
    try:
        async for ev in s.ask(question):
            t = ev["type"]
            if t == "text_delta":
                print(ev["text"], end="", flush=True)
            elif t == "tool_use":
                print(f"\n  > {ev['name']}({ev['input']})", flush=True)
            elif t == "tool_result":
                print(f"  < {ev['name']}: {'ERROR' if ev['is_error'] else 'ok'}, {ev['n_images']} image(s)", flush=True)
            elif t == "done":
                c = ev.get("cost_usd")
                print(f"\n\n[{ev['subtype']} · {ev['turns']} turns · ${c or 0:.3f} · denials {ev['permission_denials']}]")
            elif t == "error":
                print(f"\n[error] {ev['message']}")
    finally:
        await s.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    if len(sys.argv) < 2:
        sys.exit('usage: python agent/copilot.py "question"')
    asyncio.run(_main(" ".join(sys.argv[1:])))
