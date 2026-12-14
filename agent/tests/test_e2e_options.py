"""Regression for the first real E2E run: a zoom image overflowed the SDK's default 1 MB stdout buffer."""
import asyncio, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent import copilot  # noqa: E402
from agent.tools import ALL_TOOLS  # noqa: E402


def test_buffer_fits_largest_image(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")      # make_options must not read api.key here
    opts = copilot.make_options()
    zoom = {t.name: t for t in ALL_TOOLS}["zoom"]
    r = asyncio.run(zoom.handler({"bid": "S001348", "cx": 0.5, "cy": 0.5, "fov_um": 500}))
    img = sum(len(b.get("data", "")) for b in r["content"] if b["type"] == "image")
    # the CLI may echo the image more than once per message; leave a wide margin
    assert opts.max_buffer_size and opts.max_buffer_size >= 8 * img
    assert opts.max_buffer_size >= 8 * 1024 * 1024
