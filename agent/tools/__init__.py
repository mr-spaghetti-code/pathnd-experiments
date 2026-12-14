"""Tool registry for Path-ND Copilot.

ALL_TOOLS is the combined TOOLS list of every tool module, in a stable order. A module that fails
to import is skipped with a warning (recorded in SKIPPED) so one broken module does not take the
agent down. Tool names must be unique across modules.
"""
from __future__ import annotations

import importlib
import logging

log = logging.getLogger("pathnd.tools")

MODULES = ["cohort", "vision", "search_tools", "segment_tools"]
SKIPPED: dict[str, str] = {}
BY_MODULE: dict[str, list] = {}


def _load() -> list:
    tools, seen = [], {}
    for mod in MODULES:
        try:
            m = importlib.import_module(f"{__name__}.{mod}")
        except Exception as e:  # missing or broken module: skip, but say why
            SKIPPED[mod] = f"{type(e).__name__}: {e}"
            log.warning("tool module %s.%s not loaded: %s", __name__, mod, SKIPPED[mod])
            continue
        BY_MODULE[mod] = list(getattr(m, "TOOLS", []))
        for t in BY_MODULE[mod]:
            if t.name in seen:
                raise ValueError(f"duplicate tool name {t.name!r} in {mod} (already in {seen[t.name]})")
            seen[t.name] = mod
            tools.append(t)
    return tools


ALL_TOOLS = _load()
assert len({t.name for t in ALL_TOOLS}) == len(ALL_TOOLS), "tool names must be unique"
