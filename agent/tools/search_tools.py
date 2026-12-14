"""Tile retrieval tools: "show me tissue like this elsewhere in the cohort".

Wraps foundation/search/search.py (NeuroFM tile index, 672 slides x 256 sampled tiles, cosine search).
Hits always come from OTHER brains (same-brain tiles excluded); identity is never exposed.
"""
from __future__ import annotations

import asyncio
import io
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from claude_agent_sdk import ToolAnnotations, tool
from PIL import Image, ImageDraw, ImageFont

try:
    from agent import core
except ImportError:  # run with agent/ itself on sys.path
    import core

_SEARCH_DIR = str(core.F / "search")
if _SEARCH_DIR not in sys.path:
    sys.path.insert(0, _SEARCH_DIR)

ENCODER = "neurofm"
REGIONS = ["DLPFC", "MTG", "HIP-MEC", "V1-V2"]
SNAP_WARN_UM = 500.0
BENCHMARK = ("Retrieval benchmark (neurofm, query brain excluded, precision@10): region same-stain 0.551 vs "
             "random 0.253; cortical layer 0.493 vs random 0.278 (layer labels exist only for DLPFC/MTG tiles); "
             "stain 0.955. So roughly half of the neighbours share the query's region: treat region/layer votes "
             "as weak hints, not a classification.")
_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="tilejpeg")


def _search():
    import search  # noqa: lazy, pulls in torch on first use
    return search


def _validate(args: dict, k_default: int, k_max: int):
    try:
        bid = core.check_bid(args.get("bid", ""))
    except KeyError as e:
        raise ValueError(e.args[0]) from None
    try:
        fx, fy = float(args["fx"]), float(args["fy"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("fx and fy are required numbers (fractions 0..1 of slide width/height)")
    if not (0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0):
        raise ValueError(f"fx={fx}, fy={fy} must be fractions in [0, 1] of slide width/height")
    k = args.get("k", k_default)
    try:
        k = int(k)
    except (TypeError, ValueError):
        raise ValueError(f"k must be an integer 1..{k_max}")
    k = max(1, min(k_max, k))
    region = args.get("region") or None
    if region is not None and region not in REGIONS:
        raise ValueError(f"region must be one of {REGIONS}")
    same_stain = args.get("same_stain", True)
    same_stain = same_stain if isinstance(same_stain, bool) else str(same_stain).lower() != "false"
    return bid, fx, fy, k, region, same_stain


def _run_query(bid, fx, fy, k, region, same_stain):
    """Blocking: snap + query. Returns (query_info, hits) with no donor/row fields."""
    s = _search()
    ix = s.load(ENCODER)
    if bid not in ix.rows_of:
        raise ValueError(f"slide {bid} is not in the search index; pick another slide from list_slides")
    row, dist_um = s.nearest_tile(bid, fx, fy, ENCODER)
    q = dict(bid=bid, region=str(ix.region[row]), stain=str(ix.stain[row]),
             fx=round(float(ix.fx[row]), 4), fy=round(float(ix.fy[row]), 4),
             layer=str(ix.layer[row]) or None, x=int(ix.x[row]), y=int(ix.y[row]),
             snap_distance_um=round(dist_um, 1))
    raw = s.query(row, k=k, same_stain=same_stain, exclude_same_donor=True, region=region, encoder=ENCODER)
    hits = [dict(rank=i + 1, bid=h["bid"], region=h["region"], stain=h["stain"], fx=round(h["fx"], 4),
                 fy=round(h["fy"], 4), score=round(h["score"], 4), layer=h["layer"], x=h["x"], y=h["y"])
            for i, h in enumerate(raw)]
    return q, hits


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _contact_sheet(q: dict, hits: list[dict], px: int = 160) -> Image.Image:
    items = [q] + hits
    jpgs = list(_pool.map(lambda h: _search().tile_jpeg(h["bid"], h["x"], h["y"], px=px), items))
    cols = min(5, len(items))
    rows = (len(items) + cols - 1) // cols
    pad, cap = 4, 30
    cw, ch = px + 2 * pad, px + cap + 2 * pad
    sheet = Image.new("RGB", (cols * cw, rows * ch), "white")
    d = ImageDraw.Draw(sheet)
    f = _font(11)
    for i, (h, jb) in enumerate(zip(items, jpgs)):
        x0, y0 = (i % cols) * cw + pad, (i // cols) * ch + pad
        sheet.paste(Image.open(io.BytesIO(jb)).convert("RGB"), (x0, y0))
        if i == 0:
            d.rectangle([x0 - 3, y0 - 3, x0 + px + 2, y0 + px + 2], outline=(220, 30, 30), width=3)
            l1 = f"QUERY {h['bid']} {h['region']}"
            l2 = f"layer {h['layer']}" if h["layer"] else h["stain"]
        else:
            l1 = f"#{h['rank']} {h['bid']} {h['region']}"
            l2 = f"cos {h['score']:.3f}" + ("" if h["stain"] == q["stain"] else f" {h['stain']}") \
                + (f" {h['layer']}" if h["layer"] else "")
        d.text((x0, y0 + px + 2), l1, fill=(0, 0, 0), font=f)
        d.text((x0, y0 + px + 15), l2, fill=(70, 70, 70), font=f)
    return sheet


def _public(h: dict) -> dict:
    return {k: v for k, v in h.items() if k not in ("x", "y")}


def _snap_note(q: dict) -> str | None:
    if q["snap_distance_um"] > SNAP_WARN_UM:
        return (f"WARNING: only 256 tiles per slide are indexed; the nearest indexed tile is "
                f"{q['snap_distance_um']:.0f} um from the requested point, so the query tile may show different "
                f"tissue. Query used fx={q['fx']}, fy={q['fy']}.")
    return None


@tool(
    "find_similar",
    "Find tissue tiles in OTHER brains (same-brain tiles excluded) that look like a point on a slide (NeuroFM foundation-model "
    "embeddings, cosine similarity over 256 sampled ~112 um tiles per slide). The point (fx, fy = fractions "
    "0..1 of slide width/height, origin top-left) is snapped to the nearest indexed tile; snap distance is reported. Returns the "
    "ranked hits (bid, region, stain, fx, fy, cosine score, cortical layer label if annotated) plus ONE "
    "contact-sheet image: query tile first (red outline), then hits with captions. Use it to compare "
    "morphology across the cohort, e.g. 'is this tangle-rich pattern seen elsewhere?'. Region precision@10 "
    "is only 0.551 (random 0.253), so neighbours are similar-looking, not same-region. The first call "
    "loads the index and torch (~10-30 s); later calls take ~1-5 s.",
    {"type": "object",
     "properties": {
         "bid": {"type": "string", "description": "blind slide id, e.g. S001348"},
         "fx": {"type": "number", "minimum": 0, "maximum": 1, "description": "x as fraction of slide width"},
         "fy": {"type": "number", "minimum": 0, "maximum": 1, "description": "y as fraction of slide height"},
         "k": {"type": "integer", "minimum": 1, "maximum": 24, "description": "number of hits (default 8, max 24)"},
         "same_stain": {"type": "boolean", "description": "restrict to the query slide's stain (default true)"},
         "region": {"type": "string", "enum": REGIONS, "description": "optional: only hits from this region"}},
     "required": ["bid", "fx", "fy"]},
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def find_similar(args: dict) -> dict:
    try:
        bid, fx, fy, k, region, same_stain = _validate(args, 8, 24)
        q, hits = await asyncio.to_thread(_run_query, bid, fx, fy, k, region, same_stain)
        if not hits:
            return core.err("no hits matched the filters (try same_stain=false or drop region)")
        sheet = await asyncio.to_thread(_contact_sheet, q, hits)
        out = {"query_tile": _public(q), "filters": {"same_stain": same_stain, "region": region,
               "other_brains_only": True, "encoder": ENCODER},
               "hits": [_public(h) for h in hits], "benchmark": BENCHMARK}
        note = _snap_note(q)
        if note:
            out["warning"] = note
        return core.ok(core.text(out), core.image(sheet))
    except ValueError as e:
        return core.err(str(e))
    except Exception as e:  # noqa: BLE001  (message not echoed: it may contain file paths)
        return core.err(f"find_similar failed internally ({type(e).__name__}); retry once, or try another point or slide")


@tool(
    "similar_tissue_summary",
    "Aggregate view of what tissue like a given point (fx, fy = fractions 0..1 of slide width/height, origin top-left) looks like elsewhere: runs the same NeuroFM "
    "similarity query as find_similar (other brains only, same stain) and returns the region distribution, "
    "cortical-layer distribution (only among neighbours that carry a layer annotation; labels exist only for "
    "DLPFC/MTG tiles), stain distribution and mean/min/max cosine score. Useful for 'which region / which "
    "cortical layer does this look like?'. These votes are weak evidence: region precision@10 = 0.551 vs "
    "random 0.253, layer precision@10 = 0.493 vs random 0.278. No image. First call ~10-30 s (index load).",
    {"type": "object",
     "properties": {
         "bid": {"type": "string", "description": "blind slide id, e.g. S001348"},
         "fx": {"type": "number", "minimum": 0, "maximum": 1, "description": "x as fraction of slide width"},
         "fy": {"type": "number", "minimum": 0, "maximum": 1, "description": "y as fraction of slide height"},
         "k": {"type": "integer", "minimum": 1, "maximum": 100, "description": "number of neighbours (default 24)"}},
     "required": ["bid", "fx", "fy"]},
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def similar_tissue_summary(args: dict) -> dict:
    try:
        bid, fx, fy, k, _, _ = _validate({**args, "region": None, "same_stain": True}, 24, 100)
        q, hits = await asyncio.to_thread(_run_query, bid, fx, fy, k, None, True)
        if not hits:
            return core.err("no neighbours found")
        n = len(hits)
        reg = Counter(h["region"] for h in hits)
        lay = Counter(h["layer"] for h in hits if h["layer"])
        n_lab = sum(lay.values())
        scores = [h["score"] for h in hits]
        out = {
            "query_tile": {kk: v for kk, v in _public(q).items()},
            "n_neighbours": n,
            "other_brains_only": True,
            "region_distribution": {r: {"n": c, "frac": round(c / n, 3)} for r, c in reg.most_common()},
            "query_region_share": round(reg.get(q["region"], 0) / n, 3),
            "layer_distribution": ({l: {"n": c, "frac_of_labelled": round(c / n_lab, 3)} for l, c in lay.most_common()}
                                   if n_lab else {}),
            "n_layer_labelled": n_lab,
            "stain_distribution": dict(Counter(h["stain"] for h in hits)),
            "score": {"mean": round(sum(scores) / n, 4), "min": round(min(scores), 4), "max": round(max(scores), 4)},
            "benchmark": BENCHMARK,
        }
        if n_lab < 3:
            out["layer_note"] = (f"only {n_lab} of {n} neighbours have a layer label; no layer inference possible")
        note = _snap_note(q)
        if note:
            out["warning"] = note
        return core.ok(core.text(out))
    except ValueError as e:
        return core.err(str(e))
    except Exception as e:  # noqa: BLE001  (message not echoed: it may contain file paths)
        return core.err(f"similar_tissue_summary failed internally ({type(e).__name__}); retry once, or try another point or slide")


TOOLS = [find_similar, similar_tissue_summary]
