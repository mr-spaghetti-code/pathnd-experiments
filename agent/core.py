"""Shared core for the Path-ND copilot tools. Every tool module imports from here.

Rules every tool follows (enforced by scrub() and tested in agent/tests):
  * Slides are referred to ONLY by blind id (e.g. "S001348"). Donor IDs, SEA-AD case names
    (H20.33.037 style), S3 URIs and any clinical/neuropathology diagnosis field never leave a tool.
  * Results are MCP tool results: {"content": [blocks...]} with text and image blocks.
    Use ok(), err(), text(), image().
  * Images sent to Claude are small (<= 1024 px longest side, JPEG q85) to keep requests light.
  * Tools are read-only over the pipeline outputs; nothing writes into foundation/out.
  * The web UI's viewer listens on BUS: a tool calls viewer(...) to make the UI open a slide,
    zoom to a box or switch an overlay.
"""
from __future__ import annotations

import asyncio, base64, io, json, re, threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np, pandas as pd, openslide
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]          # .../pathnd
F = ROOT / "foundation"
OUT = F / "out"
SEG = F / "segment"
MAX_PX = 1024

FORBIDDEN_KEYS = {"donor", "donor_hash", "public_s3_uri", "primary_id", "sex", "age_at_death", "apoe_status",
                  "cog_status", "nia_aa_adnc_score", "path_thal", "path_braak_neurofibrillary_tangle_stage",
                  "path_cerad", "adnc", "braak", "thal", "cerad", "group", "primary_dx", "svs"}
CASE_RE = re.compile(r"H\d{2}\.\d{2}\.\d{3}")       # SEA-AD case names, e.g. H20.33.037
URI_RE = re.compile(r"(?:s3|gs)://\S+|\S+\.svs\b")  # bucket URIs and slide file names/paths


def _red(s: str) -> str:
    return URI_RE.sub("[redacted]", CASE_RE.sub("[redacted]", s))


# ---------- slide table (no donor fields) ----------
@lru_cache(maxsize=1)
def slides() -> pd.DataFrame:
    """bid -> region, stain, path (local .svs). Donor/S3 columns are dropped here, once."""
    s = pd.read_csv(ROOT / "bench/slides.csv")
    return s[["blind_id", "region_short", "stain", "svs"]].rename(
        columns={"blind_id": "bid", "region_short": "region", "svs": "path"}).set_index("bid")


@lru_cache(maxsize=1)
def cohort() -> dict:
    """foundation/out/cohort.json: per-slide QC + marker burden (m1, m2) + flags + ROIs, marker names per stain."""
    return json.load(open(OUT / "cohort.json"))


def cohort_row(bid: str) -> dict:
    for r in cohort()["slides"]:
        if r["bid"] == bid:
            return r
    raise KeyError(f"unknown slide {bid}")


def qc(bid: str) -> dict:
    return json.load(open(OUT / "qc" / f"{bid}.json"))


def maps(bid: str) -> dict:
    """Masks at ~8 um/px (tissue, holes, fold, pen as bool arrays) and pos_frac (families, gh, gw) on a 64 um grid."""
    z = np.load(OUT / "maps" / f"{bid}.npz")
    shp = tuple(z["mask_shape"]); n = shp[0] * shp[1]
    d = {k: np.unpackbits(z[k])[:n].reshape(shp).astype(bool) for k in ["tissue", "holes", "fold", "pen"]}
    d.update(pos_frac=z["pos_frac"].astype(np.float32), tis_frac=z["tis_frac"].astype(np.float32),
             focus=z["focus"], families=[str(f) for f in z["families"]])
    return d


def marker_names(stain: str) -> list[str]:
    """Display names of marker 1 and 2 for a stain, e.g. AT -> ['AT8', 'pTDP-43']."""
    return cohort()["marker_names"][stain]


def check_bid(bid: str) -> str:
    bid = str(bid).strip()
    if bid not in slides().index:
        raise KeyError(f"unknown slide id {bid!r}; use list_slides to find valid ids")
    return bid


# ---------- slide pixels ----------
_handles: dict[str, openslide.OpenSlide] = {}
_hlock = threading.Lock()


def open_slide(bid: str) -> openslide.OpenSlide:
    with _hlock:
        if bid not in _handles:
            _handles[bid] = openslide.OpenSlide(slides().loc[bid, "path"])
        return _handles[bid]


def read_box(bid: str, box: tuple[float, float, float, float] | None = None, max_px: int = MAX_PX) -> tuple[Image.Image, float]:
    """Read a box (fractions x0, y0, x1, y1 of slide width/height; None = whole slide) at the coarsest
    pyramid level that still gives >= max_px on the long side, resized to <= max_px.
    Returns (RGB image, um_per_px of the returned image)."""
    s = open_slide(bid)
    W, H = s.dimensions
    x0, y0, x1, y1 = box or (0, 0, 1, 1)
    x0, x1 = sorted((max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))))
    y0, y1 = sorted((max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))))
    if x1 - x0 < 1e-4 or y1 - y0 < 1e-4:
        raise ValueError("box is empty")
    bw, bh = (x1 - x0) * W, (y1 - y0) * H
    need = max(bw, bh) / max_px                       # level-0 px per output px
    lvl = max([i for i, d in enumerate(s.level_downsamples) if d <= max(1.0, need)] or [0])
    d = s.level_downsamples[lvl]
    img = s.read_region((int(x0 * W), int(y0 * H)), lvl, (max(1, int(bw / d)), max(1, int(bh / d)))).convert("RGB")
    img.thumbnail((max_px, max_px), Image.LANCZOS)
    mpp = float(s.properties.get("openslide.mpp-x", 0.5016))
    return img, mpp * bw / img.width


# ---------- result helpers ----------
def scrub(obj: Any) -> Any:
    """Drop forbidden keys recursively and refuse any string that contains a SEA-AD case name."""
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items() if k not in FORBIDDEN_KEYS}
    if isinstance(obj, (list, tuple)):
        return [scrub(v) for v in obj]
    if isinstance(obj, str):
        return _red(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def text(obj: Any) -> dict:
    s = obj if isinstance(obj, str) else json.dumps(scrub(obj), indent=1, default=float)
    return {"type": "text", "text": _red(s)}


def image(img: Image.Image, quality: int = 85) -> dict:
    img = img.convert("RGB")
    if max(img.size) > MAX_PX:
        img = img.copy(); img.thumbnail((MAX_PX, MAX_PX), Image.LANCZOS)
    b = io.BytesIO(); img.save(b, "JPEG", quality=quality)
    return {"type": "image", "data": base64.b64encode(b.getvalue()).decode("ascii"), "mimeType": "image/jpeg"}


def ok(*blocks: dict) -> dict:
    return {"content": list(blocks)}


def err(msg: str) -> dict:
    return {"content": [{"type": "text", "text": _red(msg)}], "is_error": True}


# ---------- viewer event bus (agent -> web UI) ----------
class Bus:
    """Fan-out of viewer commands to every open browser tab (asyncio queues), plus the last state."""

    def __init__(self):
        self.subs: set[asyncio.Queue] = set()
        self.last: dict | None = None

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=100); self.subs.add(q)
        if self.last:
            q.put_nowait(self.last)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.subs.discard(q)

    def publish(self, ev: dict) -> None:
        ev = scrub(ev); self.last = ev
        for q in list(self.subs):
            try:
                q.put_nowait(ev)
            except asyncio.QueueFull:
                pass


BUS = Bus()


def viewer(bid: str, box: tuple[float, float, float, float] | None = None, overlay: str | None = None,
           note: str | None = None) -> dict:
    """Tell the web UI to open slide `bid`, zoom to `box` (fractions) and show `overlay`
    (one of: none, tissue, fold, holes, pen, focus, m1, m2, gm, rois). Returns the event sent."""
    ev = {"type": "view", "bid": bid, "box": list(box) if box else None, "overlay": overlay or "none", "note": note}
    BUS.publish(ev)
    return ev


def load_api_key() -> None:
    """Put the key from pathnd/api.key into ANTHROPIC_API_KEY for this process, unless already set.
    The key is never printed or logged."""
    import os
    if not os.environ.get("ANTHROPIC_API_KEY"):
        k = (ROOT / "api.key").read_text().strip()
        os.environ["ANTHROPIC_API_KEY"] = k
