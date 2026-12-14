#!/usr/bin/env python3
"""PreToolUse gate for NeuroStage navigator subagents (structural blinding).

Allows only:
  - Bash: `viewer/view.sh info|overview|view <ID> [coords...] [TAG] [0|1]`, optionally prefixed by
    `cd <neurostage dir> && `, with no shell metacharacters.
  - Read: protocol/navigator_v1.md, or a PNG directly inside /tmp/neurostage_views/<TAG>/ named <ID>_...
  - Write: a .json file directly inside neurostage/results/main_v1/, results/control_v1/ or results/noadv_v1/.
Everything else (other tools, MCP tools, other paths, other commands) is denied with exit code 2.
Every decision is appended to logs/gate.jsonl.
"""
import json, os, re, sys, time

ROOT = "/path/to/pathnd/neurostage"
VIEWS = "/tmp/neurostage_views"
ID = r"S[0-9a-f]{6}"
TAG = r"[A-Za-z0-9_]{1,40}"
NUM = r"[0-9]*\.?[0-9]+"
BASH_OK = re.compile(
    rf"^(cd {re.escape(ROOT)} && )?(\./)?viewer/view\.sh "
    rf"(info {ID}|overview {ID} {TAG}|view {ID} {NUM} {NUM} {NUM} {NUM} {TAG}( [01])?)$")


def decide(ev):
    tool, inp = ev.get("tool_name", ""), ev.get("tool_input", {}) or {}
    if tool == "Bash":
        cmd = inp.get("command", "").strip()
        return bool(BASH_OK.match(cmd)), "bash whitelist"
    if tool == "Read":
        p = os.path.realpath(inp.get("file_path", ""))
        if p == os.path.join(ROOT, "protocol/navigator_v1.md"):
            return True, "protocol"
        d, f = os.path.split(p)
        ok = (os.path.dirname(d) == VIEWS and re.fullmatch(TAG, os.path.basename(d) or "")
              and re.fullmatch(rf"{ID}_[A-Za-z0-9_.]+\.png", f) is not None)
        return bool(ok), "read whitelist"
    if tool == "Write":
        p = os.path.realpath(inp.get("file_path", ""))
        d, f = os.path.split(p)
        ok = d in (os.path.join(ROOT, "results/main_v1"), os.path.join(ROOT, "results/control_v1"),
                 os.path.join(ROOT, "results/noadv_v1")) \
            and re.fullmatch(rf"{TAG}\.json", f) is not None
        return ok, "write whitelist"
    return False, f"tool {tool} not allowed"


GATED_TYPES = {"neurostage-navigator", "neurostage-navigator-noadv", "general-purpose"}


def main():
    ev = json.load(sys.stdin)
    # Scope: only subagents of the navigator type(s). The main session (no agent_id) and other agent
    # types are not gated. The gate is active only while logs/gate_active exists (the study window).
    if not ev.get("agent_id") or ev.get("agent_type") not in GATED_TYPES \
            or not os.path.exists(os.path.join(ROOT, "logs/gate_active")):
        sys.exit(0)
    ok, why = decide(ev)
    try:
        with open(os.path.join(ROOT, "logs/gate.jsonl"), "a") as fh:
            fh.write(json.dumps({"t": time.time(), "agent_id": ev.get("agent_id"), "agent_type": ev.get("agent_type"),
                                 "tool": ev.get("tool_name"), "input": str(ev.get("tool_input"))[:300],
                                 "allow": ok, "why": why}) + "\n")
    except OSError:
        pass
    if not ok:
        print(f"NeuroStage gate: denied ({why}). Only viewer/view.sh, reading your own view PNGs, "
              f"and writing your output JSON are permitted.", file=sys.stderr)
        sys.exit(2)
    sys.exit(0)


if __name__ == "__main__":
    main()
