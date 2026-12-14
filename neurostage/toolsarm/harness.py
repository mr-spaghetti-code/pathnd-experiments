"""NeuroStage tools-arm harness: Fable 5.2 via the Claude Agent SDK, with or without dedicated neuropath tools.

Two arms, same harness, same prompt (navigator protocol v1.1 with only the viewer section swapped):
  plain : info / overview / view  -- the exact renderer the v1 navigators used (neurostage/viewer/server.py)
  tools : plain + slide_summary, hotspots, zoom, view_slide (QC + marker overlays), artifact_check,
          grey_matter, burden_by_compartment, cohort_stats  (from agent/tools; restricted to the 4 assigned slides)

Every image-returning call counts as a view (30 per slide, 120 total, as in v1). The agent ends by calling
submit_staging, which validates the v1 JSON shape and writes runs/<arm>/<tag>.json. A run that never
submits is scored as a failure. No built-in tools, no settings, no advisor.

  python harness.py --arm tools --tag mAT_02f62e [--budget 10] [--max-turns 160]
"""
from __future__ import annotations
import argparse, asyncio, json, os, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent            # neurostage/toolsarm
NS = ROOT.parent                                   # neurostage
PATHND = NS.parent
sys.path.insert(0, str(PATHND)); sys.path.insert(0, str(NS / "viewer"))

import numpy as np, pandas as pd
from claude_agent_sdk import (ClaudeAgentOptions, ClaudeSDKClient, create_sdk_mcp_server, tool,
                              AssistantMessage, ResultMessage, UserMessage, TextBlock, ToolUseBlock)
from agent import core
import server as viewer                            # neurostage/viewer/server.py (render only; not launched)

MODEL = "claude-fable-5-2"
ORDER = ["HIP-MEC", "MTG", "DLPFC", "V1-V2"]
PER_SLIDE, TOTAL = 30, 120
PREFIX = "mcp__ns__"
DROP_SUMMARY = re.compile(r"^- (scan_date|version|file_gb|vendor|levels|width|height):.*$\n?", re.M)


def assignment(tag: str) -> dict:
    r = pd.read_csv(NS / "sealed/run_plan.csv").set_index("tag").loc[tag]
    return {"tag": tag, "stain": r.stain, "ids": {x: r[f"id_{x}"] for x in ORDER}}


def proposal_text(tag: str, stain: str) -> str:
    """Calibrated LOO stage distribution(s) for this run's donor (priors.json from prior_select.py)."""
    donor = pd.read_csv(NS / "sealed/run_plan.csv").set_index("tag").loc[tag, "donor"]
    P = json.load(open(ROOT / "priors.json"))
    tasks = {"AT": [("Braak", "Braak neurofibrillary stage")], "I6": [("CERAD", "CERAD neuritic plaque score"), ("Thal-lite", "Thal-lite")]}[stain]
    out = "Calibrated proposal (model trained on other donors; see 'A calibrated proposal to check'):\n"
    for k, label in tasks:
        p = P[k]["probs"][donor]
        out += f"  - {label}: " + ", ".join(f"{i}: {v:.2f}" for i, v in enumerate(p)) + f"  (most likely {int(np.argmax(p))})\n"
    return out


def protocol(arm: str) -> str:
    txt = (NS / "protocol/navigator_v1.md").read_text()
    head, rest = txt.split("## Rules", 1)
    _, rest = rest.split("## Stains", 1)
    body, _ = rest.split("## Output", 1)
    tools_txt = (ROOT / f"viewer_{arm}.md").read_text()
    out = (ROOT / "output.md").read_text()
    return head + tools_txt + "\n## Stains" + body + out


# ---------------- tools ----------------
class Run:
    def __init__(self, a: dict, arm: str):
        self.a, self.arm = a, arm
        self.allowed = set(a["ids"].values())
        self.views = {b: 0 for b in self.allowed}
        self.total = 0
        self.submitted = None
        self.log: list[dict] = []

    def bid(self, args) -> str:
        b = str(args.get("bid") or args.get("slide_id") or "").strip()
        if b not in self.allowed:
            raise ValueError(f"slide {b!r} is not one of your four assigned slides: {sorted(self.allowed)}")
        return b

    def spend(self, b: str | None):
        if self.total >= TOTAL:
            raise ValueError(f"total view budget ({TOTAL}) used up; submit your staging now")
        if b is not None:
            if self.views[b] >= PER_SLIDE:
                raise ValueError(f"view budget for {b} ({PER_SLIDE}) used up")
            self.views[b] += 1
        self.total += 1

    def budget_line(self, b: str | None) -> str:
        s = f"views used: {self.views[b]}/{PER_SLIDE} on {b}, " if b else ""
        return s + f"{self.total}/{TOTAL} total"


def _img(im) -> dict:
    return core.image(im)


def make_tools(run: Run) -> list:
    ids_desc = "one of your four assigned slide IDs"
    T = []

    def guard(fn):
        async def h(args):
            try:
                return await fn(args)
            except Exception as e:  # noqa: BLE001
                return {"content": [{"type": "text", "text": f"error: {e}"}], "is_error": True}
        return h

    @tool("info", "Region, stain and size in µm of one assigned slide. Free (no view budget).",
          {"type": "object", "properties": {"bid": {"type": "string", "description": ids_desc}}, "required": ["bid"]})
    async def info(args):
        b = run.bid(args); s = viewer.handle(b); W, H = s.dimensions
        sl = viewer.SLIDES[b]
        return core.ok(core.text(json.dumps({"id": b, "region": sl["region"], "stain": sl["stain"],
                                     "width_um": round(W * viewer.MIN_MPP), "height_um": round(H * viewer.MIN_MPP)})))

    @tool("overview", "Whole slide in colour with a blue 0-1 fractional coordinate grid (x across, y down, origin "
          "top-left) and a scale bar. Costs one view.",
          {"type": "object", "properties": {"bid": {"type": "string", "description": ids_desc}}, "required": ["bid"]})
    async def overview(args):
        b = run.bid(args); run.spend(b)
        img, meta = viewer.render(b, 0, 0, 1, 1, grid=True, enhance=False)
        return {"content": [core.text(f"{b} overview {json.dumps(meta)} | {run.budget_line(b)}"), _img(img)]}

    @tool("view", "Zoom into a box of the slide given as fractions 0-1 of slide width/height (x0, y0 top-left; "
          "x1, y1 bottom-right). Native resolution is 0.50 µm/px; images are at most 1024 px with a scale bar and "
          "edge ticks. enhance=1 applies the fixed per-stain contrast boost (same mapping for all slides of a stain). "
          "Costs one view.",
          {"type": "object", "properties": {"bid": {"type": "string", "description": ids_desc},
                                            "x0": {"type": "number"}, "y0": {"type": "number"},
                                            "x1": {"type": "number"}, "y1": {"type": "number"},
                                            "enhance": {"type": "integer", "enum": [0, 1], "default": 1}},
           "required": ["bid", "x0", "y0", "x1", "y1"]})
    async def view(args):
        b = run.bid(args); run.spend(b)
        img, meta = viewer.render(b, float(args["x0"]), float(args["y0"]), float(args["x1"]), float(args["y1"]),
                                  grid=False, enhance=int(args.get("enhance", 1)) == 1)
        return {"content": [core.text(f"{b} view {json.dumps(meta)} | {run.budget_line(b)}"), _img(img)]}

    T += [info, overview, view]

    if run.arm == "tools":
        from agent.tools import ALL_TOOLS
        A = {t.name: t for t in ALL_TOOLS}
        image_tools = {"zoom", "view_slide", "hotspots", "artifact_check", "grey_matter"}
        for name in ["slide_summary", "hotspots", "zoom", "view_slide", "artifact_check", "grey_matter",
                     "burden_by_compartment", "cohort_stats"]:
            src = A[name]

            def mk(src=src, name=name):
                async def h(args):
                    b = run.bid(args) if "bid" in src.input_schema.get("properties", {}) else None
                    if name in image_tools or name == "cohort_stats":
                        run.spend(b)
                    r = await src.handler(args)
                    content = []
                    for c in r.get("content", []):
                        if c.get("type") == "text":
                            t = DROP_SUMMARY.sub("", c["text"]) if name == "slide_summary" else c["text"]
                            content.append({"type": "text", "text": t})
                        else:
                            content.append(c)
                    if name in image_tools or name == "cohort_stats":
                        content.append({"type": "text", "text": run.budget_line(b)})
                    out = {"content": content}
                    if r.get("is_error"):
                        out["is_error"] = True
                    return out
                desc = src.description + (" Costs one view." if (name in image_tools or name == "cohort_stats") else
                                          " Free (no view budget).")
                return tool(name, desc, src.input_schema, annotations=getattr(src, "annotations", None))(h)
            T.append(mk())

    @tool("submit_staging", "Submit your final report (the JSON object described under Output). Call exactly once, "
          "at the end. Returns an error if the object is malformed; fix it and call again.",
          {"type": "object", "properties": {"report": {"type": "object"}}, "required": ["report"]})
    async def submit_staging(args):
        rep = args.get("report")
        if isinstance(rep, str):
            rep = json.loads(rep)
        err = validate(rep, run.a["stain"])
        if err:
            return {"content": [{"type": "text", "text": "invalid report: " + err}], "is_error": True}
        run.submitted = rep
        return core.ok(core.text("report accepted. You are done; reply with your 3-line summary."))

    T.append(submit_staging)
    return [_guarded(t, guard) for t in T]


def _guarded(t, guard):
    t.handler = guard(t.handler)
    return t


def _probs_ok(p, keys) -> str | None:
    if not isinstance(p, dict):
        return "probs must be an object"
    try:
        v = {str(int(k)): float(x) for k, x in p.items()}
    except Exception:  # noqa: BLE001
        return "probability keys must be integers as strings and values numbers"
    if set(v) - set(keys):
        return f"probability keys must be within {keys}"
    if abs(sum(v.values()) - 1) > 0.05:
        return f"probabilities sum to {sum(v.values()):.3f}, not 1"
    return None


def validate(rep, stain) -> str | None:
    if not isinstance(rep, dict):
        return "report must be an object"
    if rep.get("refused"):
        return None
    st = rep.get("stage")
    if not isinstance(st, dict):
        return "missing 'stage' object"
    if stain == "AT":
        e = _probs_ok(st.get("probs"), [str(i) for i in range(7)])
        if e: return e
        if not isinstance(st.get("best"), int) or not 0 <= st["best"] <= 6: return "stage.best must be an integer 0-6"
    else:
        e = _probs_ok(st.get("probs"), [str(i) for i in range(4)])
        if e: return e
        if not isinstance(st.get("best"), int) or not 0 <= st["best"] <= 3: return "stage.best (CERAD) must be an integer 0-3"
        e = _probs_ok(st.get("thal_lite_probs"), ["0", "1", "2"])
        if e: return "thal_lite_probs: " + e
        if st.get("thal_lite_best") not in (0, 1, 2): return "stage.thal_lite_best must be 0, 1 or 2"
    if not isinstance(rep.get("slides"), dict): return "missing 'slides' object"
    return None


# ---------------- run ----------------
def setup_viewer():
    sl = core.slides()
    for b, r in sl.iterrows():
        viewer.SLIDES[b] = {"path": Path(r["path"]), "region": r["region"], "stain": r["stain"]}
    for k, v in json.load(open(NS / "viewer/stain_stretch.json")).items():
        viewer.STAIN_STRETCH[k] = (np.array(v["lo"]), np.array(v["hi"]))


async def run_one(arm: str, tag: str, budget: float, max_turns: int) -> dict:
    setup_viewer()
    a = assignment(tag)
    run = Run(a, arm)
    tools = make_tools(run)
    srv = create_sdk_mcp_server("ns", "1.0", tools)
    core.load_api_key()
    work = Path("/tmp/claude-1000/s/060309678653/scratchpad/ns_tools_cwd"); work.mkdir(parents=True, exist_ok=True)
    opts = ClaudeAgentOptions(
        mcp_servers={"ns": srv}, strict_mcp_config=True, tools=[], allowed_tools=[PREFIX + t.name for t in tools],
        permission_mode="dontAsk", system_prompt=protocol(arm), model=MODEL, max_turns=max_turns,
        max_budget_usd=budget, setting_sources=[], plugins=[], max_buffer_size=64 * 1024 * 1024, cwd=str(work),
        env={"ANTHROPIC_API_KEY": os.environ["ANTHROPIC_API_KEY"], "CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1"})
    stain = {"AT": "AT (AT8 phospho-tau + pTDP-43 duplex IHC)", "I6": "I6 (Iba1 microglia + 6E10 amyloid-beta duplex IHC)"}[a["stain"]]
    lines = "\n".join(f"  - {a['ids'][x]} : {x}" for x in ORDER)
    prompt = f"Agent tag: {tag}\nStain: {stain}\nOne donor, four slides:\n{lines}\n"
    if arm == "hybrid":
        prompt += proposal_text(tag, a["stain"])
    prompt += "Submit your report with the submit_staging tool."
    outdir = ROOT / "runs" / arm; outdir.mkdir(parents=True, exist_ok=True)
    tlog = open(outdir / f"{tag}.transcript.jsonl", "w")
    meta = dict(tag=tag, arm=arm, stain=a["stain"], models=set(), tool_calls={}, advisor_calls=0, error=None)
    t0 = time.time()
    try:
        async with ClaudeSDKClient(options=opts) as c:
            await c.query(prompt)
            async for m in c.receive_response():
                if isinstance(m, AssistantMessage):
                    meta["models"].add(m.model)
                    for b in m.content:
                        if isinstance(b, TextBlock):
                            tlog.write(json.dumps({"t": "text", "text": b.text}) + "\n")
                        elif isinstance(b, ToolUseBlock):
                            n = b.name[len(PREFIX):] if b.name.startswith(PREFIX) else b.name
                            meta["tool_calls"][n] = meta["tool_calls"].get(n, 0) + 1
                            if "advisor" in n:
                                meta["advisor_calls"] += 1
                            tlog.write(json.dumps({"t": "tool", "name": n, "input": b.input}) + "\n")
                        elif type(b).__name__.lower().startswith("server"):
                            meta["advisor_calls"] += "advisor" in json.dumps(getattr(b, "__dict__", {}), default=str)
                            tlog.write(json.dumps({"t": "server_block", "type": type(b).__name__}) + "\n")
                elif isinstance(m, UserMessage) and isinstance(m.content, list):
                    for b in m.content:
                        c_ = getattr(b, "content", None)
                        if isinstance(c_, list):
                            txt = " ".join(x.get("text", "") for x in c_ if isinstance(x, dict) and x.get("type") == "text")
                            tlog.write(json.dumps({"t": "result", "text": txt[:3000], "error": bool(getattr(b, "is_error", False))}) + "\n")
                elif isinstance(m, ResultMessage):
                    meta.update(cost=m.total_cost_usd, turns=m.num_turns, subtype=m.subtype, is_error=m.is_error,
                                usage=m.usage)
    except Exception as e:  # noqa: BLE001
        meta["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    meta.update(duration_s=round(time.time() - t0), views=run.views, views_total=run.total,
                submitted=run.submitted is not None, models=sorted(meta["models"]))
    tlog.close()
    if run.submitted is not None:
        rep = dict(run.submitted); rep["agent_tag"] = tag; rep["stain"] = a["stain"]
        (outdir / f"{tag}.json").write_text(json.dumps(rep, indent=1))
    (outdir / f"{tag}.meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["plain", "tools", "hybrid"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--budget", type=float, default=10.0)
    ap.add_argument("--max-turns", type=int, default=160)
    a = ap.parse_args()
    m = asyncio.run(run_one(a.arm, a.tag, a.budget, a.max_turns))
    print(json.dumps({k: m.get(k) for k in ["tag", "arm", "submitted", "cost", "turns", "views_total", "duration_s",
                                            "models", "advisor_calls", "error", "subtype"]}, default=str))
