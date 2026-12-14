import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent import core  # noqa: E402
sys.modules.setdefault("core", core)
from agent.tools import ALL_TOOLS, SKIPPED, BY_MODULE  # noqa: E402
from agent import copilot  # noqa: E402


def test_registry_complete_and_unique():
    names = [t.name for t in ALL_TOOLS]
    assert not SKIPPED, SKIPPED
    assert len(names) == len(set(names)) == 13
    assert set(BY_MODULE) == {"cohort", "vision", "search_tools", "segment_tools"}
    assert [t.name for t in copilot.load_tools()] == names


def test_descriptions_consistent():
    for t in ALL_TOOLS:
        assert t.annotations is not None and t.annotations.read_only_hint, t.name
        props = t.input_schema["properties"]
        if {"cx", "fx", "box"} & set(props):
            assert "fraction" in t.description and "top-left" in t.description, t.name
        if t.name in ("list_slides", "slide_summary", "compare_slides", "hotspots", "burden_by_compartment"):
            assert "UNVALIDATED" in t.description, t.name
