"""Whitelist audit of navigator transcripts + viewer log.

For each scored run: list tool names; assert every Read is the protocol or a PNG of one of the run's
own slide IDs; every Bash command is view.sh / own-output handling; and every viewer request under the
run's tag targets only its assigned IDs. Also records the model IDs seen in each transcript.
Usage: python audit_blinding.py <transcript_dir>   (run list below maps tag -> transcript id)
"""
import json, re, sys, collections
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
TDIR = Path(sys.argv[1])
RUNS = {"v1AT_d0": "a1f1b04f96f167037", "v1AT_d1": "acf9b9671b76679f1", "v1AT_d2": "a8ff2fe2a1f92c034",
        "v1AT_d3": "a86c2ea5c24d0ccda", "v1AT_d4": "a724bc7e7b8185327", "v1I6_d0": "adf1a887de1e8541b",
        "v1I6_d1": "af4991c1849ec063b", "v1I6_d2": "a51d7f6469b4cab3c", "v1I6_d3": "a3e716be75c512087",
        "v1I6_d4": "a054afe02a3cf81bd"}
man = pd.read_csv(ROOT / "sealed/pilot_manifest.csv")
ALL_IDS = set(man.blind_id)
logs = [json.loads(l) for l in open(ROOT / "logs/viewer_requests.jsonl")]

for tag, tid in RUNS.items():
    res = json.load(open(ROOT / f"results/pilot_v0/{tag}.json"))
    own = set(res["slides"])
    tools, models, flags = collections.Counter(), collections.Counter(), []
    for line in open(TDIR / f"{tid}.output"):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = e.get("message", {})
        if isinstance(msg, dict) and msg.get("model"):
            models[msg["model"]] += 1
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for c in content:
            if c.get("type") != "tool_use":
                continue
            name, inp = c["name"], c.get("input", {})
            tools[name] += 1
            if name == "Read":
                p = inp.get("file_path", "")
                ok = p.endswith("protocol/navigator_v0.md") or p.endswith("viewer/view.sh") or (
                    p.endswith(".png") and any(Path(p).name.startswith(i + "_") for i in own)) or p.endswith(f"{tag}.json")
                if not ok:
                    flags.append(f"Read {p}")
            elif name == "Bash":
                cmd = inp.get("command", "")
                ids_in_cmd = set(re.findall(r"S[0-9a-f]{6}", cmd)) & ALL_IDS
                if ids_in_cmd - own:
                    flags.append(f"Bash touches other IDs {ids_in_cmd - own}: {cmd[:120]}")
                if re.search(r"sealed|manifests|logs/|data/|features|halo|score_pilot|server\.py|donors|plumbing", cmd):
                    flags.append(f"Bash sensitive: {cmd[:160]}")
                if "view.sh" not in cmd and f"{tag}.json" not in cmd:
                    flags.append(f"Bash other: {cmd[:160]}")
            elif name in ("Write", "Edit"):
                if not inp.get("file_path", "").endswith(f"{tag}.json"):
                    flags.append(f"{name} {inp.get('file_path')}")
            else:
                flags.append(f"tool {name}: {json.dumps(inp)[:120]}")
    req_ids = {r["q"].get("id") for r in logs if r.get("agent") == tag}
    if req_ids - own:
        flags.append(f"viewer requests for non-assigned IDs: {req_ids - own}")
    refused = [res.get("refused")] + [s.get("refused") for s in res["slides"].values()]
    print(f"{tag}: tools={dict(tools)} models={dict(models)} viewer_ids_ok={req_ids <= own} "
          f"refused_any={any(bool(x) for x in refused)}")
    for f in flags:
        print("   FLAG", f)
