"""Run one question through the Copilot and save a markdown transcript.

    CUDA_VISIBLE_DEVICES= bench/.venv/bin/python agent/demo/run_demo.py 1 "question" [--budget 2.0]

Writes agent/demo/<n>.md: question, streamed answer, every tool call (args), a short excerpt of each
tool result's text, image counts, and the final cost/turns line. Makes real API calls.
"""
from __future__ import annotations

import argparse, asyncio, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent import copilot, core  # noqa: E402
from claude_agent_sdk import ToolResultBlock, UserMessage  # noqa: E402


def _clean(t: str) -> str:
    """Drop local paths / bucket URIs (the CLI adds '[Image: source: /home/...]' lines to echoed tool results)."""
    return copilot._PATH_RE.sub("[path]", t)


class RecordingMapper(copilot.EventMapper):
    """Adds a scrubbed text excerpt of every tool result to the tool_result event."""

    def __call__(self, msg):
        excerpts = {}
        if isinstance(msg, UserMessage) and isinstance(msg.content, list):
            for b in msg.content:
                if isinstance(b, ToolResultBlock):
                    c = b.content
                    if isinstance(c, list):
                        t = "\n".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text")
                    else:
                        t = str(c or "")
                    excerpts[b.tool_use_id] = _clean(core.scrub(t))
        evs = super().__call__(msg)
        ex = iter(excerpts.values())
        for e in evs:
            if e["type"] == "tool_result":
                e["text"] = next(ex, "")
        return evs


async def run(n: int, q: str, budget: float, max_turns: int) -> None:
    s = copilot.CopilotSession.__new__(copilot.CopilotSession)
    s.mapper = RecordingMapper()
    s.options = copilot.make_options(max_budget_usd=budget, max_turns=max_turns, image_sink=s.mapper.capture)
    s._inbox = asyncio.Queue(); s._task = None
    lines = [f"# Demo {n}", "", f"**Question:** {q}", "", "## Transcript", ""]
    buf: list[str] = []
    t0 = time.time()

    def flush():
        if buf:
            lines.append("".join(buf).strip()); lines.append(""); buf.clear()

    try:
        async for ev in s.ask(q):
            t = ev["type"]
            if t == "text_delta":
                buf.append(_clean(ev["text"])); print(ev["text"], end="", flush=True)
            elif t == "tool_use":
                flush()
                a = json.dumps(ev["input"], ensure_ascii=False)
                lines.append(f"**> tool `{ev['name']}`** `{a}`"); lines.append("")
                print(f"\n  > {ev['name']}({a})", flush=True)
            elif t == "tool_result":
                txt = ev.get("text", "")
                ex = txt if len(txt) <= 700 else txt[:700] + f" ... [{len(txt)} chars]"
                lines.append(f"<details><summary>&lt; {ev['name']}: {'ERROR' if ev['is_error'] else 'ok'}, "
                             f"{ev['n_images']} image(s)</summary>\n\n```\n{ex}\n```\n</details>")
                lines.append("")
                print(f"  < {ev['name']}: {'ERROR' if ev['is_error'] else 'ok'}, {ev['n_images']} img", flush=True)
            elif t == "done":
                flush()
                c = ev.get("cost_usd") or 0
                line = (f"**Result:** {ev['subtype']} · {ev['turns']} turns · ${c:.3f} · "
                        f"denials {ev['permission_denials']} · {time.time() - t0:.0f}s wall")
                lines += ["---", "", line, ""]
                print("\n\n" + line)
            elif t == "error":
                flush(); lines.append(f"**[error]** {ev['message']}"); lines.append("")
                print(f"\n[error] {ev['message']}")
    finally:
        flush()
        await s.close()
        out = Path(__file__).with_name(f"{n}.md")
        out.write_text("\n".join(lines))
        print(f"\nsaved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int); p.add_argument("question")
    p.add_argument("--budget", type=float, default=2.0); p.add_argument("--max-turns", type=int, default=30)
    a = p.parse_args()
    asyncio.run(run(a.n, a.question, a.budget, a.max_turns))
