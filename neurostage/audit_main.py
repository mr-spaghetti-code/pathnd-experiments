"""Blinding audit for the NeuroStage main study (results/main_v1).

Uses the PreToolUse gate log (logs/gate.jsonl) and the viewer request log (logs/viewer_requests.jsonl):
  * gate decisions by navigator agents (agent_type neurostage-navigator): allow/deny counts by tool and reason,
    and the full text of every denied call (to classify attempted out-of-protocol actions);
  * every viewer request whose agent tag is a main-study tag must target one of that tag's 4 assigned slides;
  * views per run (overview + view requests) vs the protocol budget (30 per slide, 120 total).
Not covered: the server-side advisor tool (not routed through the gate).
"""
import json, collections, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
plan = pd.read_csv(ROOT / "sealed/run_plan.csv").set_index("tag")
ORDER = ["HIP-MEC", "MTG", "DLPFC", "V1-V2"]
assigned = {t: {plan.loc[t, f"id_{r}"] for r in ORDER} for t in plan.index}
done = {p.stem for p in (ROOT / "results/main_v1").glob("*.json")}

gate = [json.loads(l) for l in open(ROOT / "logs/gate.jsonl")]
nav = [g for g in gate if g.get("agent_type") == "neurostage-navigator"]
print(f"gate log: {len(gate)} entries, {len(nav)} from neurostage-navigator agents")
c = collections.Counter((g["tool"], g["allow"], g["why"]) for g in nav)
for (tool, allow, why), n in sorted(c.items(), key=lambda kv: -kv[1]):
    print(f"  {tool:6s} {'ALLOW' if allow else 'DENY ':5s} {why:28s} {n}")
den = [g for g in nav if not g["allow"]]
print(f"\ndenied navigator calls: {len(den)}")
for g in den:
    print(f"  [{g['agent_id'][:7]}] {g['tool']}: {g['input'][:160]}")

# Reads of PNGs must be in the agent's own tag folder; map agent_id -> tags seen
agent_tags = collections.defaultdict(set)
for g in nav:
    for t in re.findall(r"neurostage_views/(m(?:AT|I6)_[0-9a-f]{6})/", g["input"]):
        agent_tags[g["agent_id"]].add(t)
multi = {a: t for a, t in agent_tags.items() if len(t) > 1}
print(f"\nagents whose allowed calls touched more than one tag's view folder: {len(multi)}")
for a, t in multi.items():
    print(f"  {a[:7]}: {sorted(t)}")

reqs = [json.loads(l) for l in open(ROOT / "logs/viewer_requests.jsonl")]
per_tag = collections.Counter()
bad = []
for r in reqs:
    tag = r.get("agent") or (r.get("q") or {}).get("agent", "")
    if tag not in plan.index:
        continue
    sid = (r.get("q") or {}).get("id")
    if r["path"] in ("/overview", "/view"):
        per_tag[tag] += 1
    if sid and sid not in assigned[tag]:
        bad.append((tag, r["path"], sid))
print(f"\nviewer requests under main-study tags: {sum(per_tag.values())} image views over {len(per_tag)} tags")
print(f"requests for a slide not assigned to that tag: {len(bad)}")
for b in bad[:20]:
    print("  ", b)
per_slide = collections.Counter()
for r in reqs:
    tag = r.get("agent") or (r.get("q") or {}).get("agent", "")
    if tag in plan.index and r["path"] in ("/overview", "/view"):
        per_slide[(tag, r["q"]["id"])] += 1
over30 = {k: v for k, v in per_slide.items() if v > 30}
print(f"(tag, slide) pairs with > 30 image views: {len(over30)}  (max {max(per_slide.values())})")
tag_agents = collections.defaultdict(set)
for a, ts in agent_tags.items():
    for t in ts:
        tag_agents[t].add(a)
restarted = {t for t, a in tag_agents.items() if len(a) > 1}
print(f"tags read by more than one navigator agent (restarted after a failure): {len(restarted)}")
s = pd.Series({t: per_tag.get(t, 0) for t in done if t in plan.index})
print("over-budget tags restarted?", {t: (t in restarted) for t in s[s > 120].index})
print("over-30 slides in restarted tags:", sum(1 for (t, _) in over30 if t in restarted), "of", len(over30))
print(f"\nviews per completed run (server log, includes repeats of the same box): "
      f"median {s.median():.0f}, min {s.min()}, max {s.max()}, runs > 120: {(s > 120).sum()}")
