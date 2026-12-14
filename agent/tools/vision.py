"""Vision tools: let Claude LOOK at tissue.

view_slide      whole slide or a box, optionally with a QC / marker / ROI overlay
zoom            high-magnification crop centred on a point, field of view in um
hotspots        densest marker neighbourhoods (0.5 mm window) + numbered overview
artifact_check  largest fold / pen / hole components as boxes + outlined overview

Coordinates everywhere are fractions of slide width / height (0..1), origin top-left.
Every tool also calls core.viewer(...) so the web UI follows along.
Heavy pixel / mask work runs in a worker thread; the viewer event is published from the coroutine.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
from functools import lru_cache

import numpy as np
from claude_agent_sdk import ToolAnnotations, tool
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

try:
    from agent import core
except ImportError:  # run with agent/ itself on sys.path
    import core

OVERLAYS = ["none", "tissue", "fold", "holes", "pen", "focus", "m1", "m2", "rois"]
COORDS = "Coordinates are fractions of slide width/height (0..1), origin top-left."
GRID_UM = 64.0
FOV_MIN, FOV_MAX = 100.0, 20000.0

# validation vs lab HALO, within-region Spearman
VALIDATION = {("AT", "m1"): (True, 0.90), ("AT", "m2"): (False, 0.31),
              ("I6", "m1"): (True, 0.70), ("I6", "m2"): (False, 0.42)}

MASK_COL = {"tissue": (0, 200, 0), "fold": (255, 0, 255), "holes": (0, 200, 255), "pen": (255, 140, 0)}
MASK_DESC = {"tissue": "tissue detected by the QC scan",
             "fold": "tissue folds (darker-than-tissue overlap)",
             "holes": "holes / tears inside the tissue outline",
             "pen": "pen ink or black marks"}


class UserError(ValueError):
    """Messages safe to show Claude verbatim."""


# ---------- small helpers ----------
def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except Exception:  # very old Pillow
        return ImageFont.load_default()


def _pct(x) -> str:
    """Stored fraction -> percent text (cohort.json keeps fold/hole as fractions of tissue)."""
    return "n/a" if x is None else f"{100 * float(x):.2f}%"


def _mpp(bid: str) -> float:
    return float(core.open_slide(bid).properties.get("openslide.mpp-x", 0.5016))


def _bid(args: dict) -> str:
    try:
        return core.check_bid(args.get("bid", ""))
    except KeyError:
        raise UserError(f"unknown slide id {str(args.get('bid'))!r}; call list_slides to find valid ids (like S001348)")


def _info(bid: str) -> tuple[str, str]:
    row = core.slides().loc[bid]
    return str(row["region"]), str(row["stain"])


def _norm_box(box) -> tuple[float, float, float, float] | None:
    """Accept None, a list of 4 numbers or a JSON string of one; clamp + sort like core.read_box."""
    if box is None or box == "" or box == []:
        return None
    if isinstance(box, str):
        try:
            box = json.loads(box)
        except Exception:
            raise UserError("box must be [x0, y0, x1, y1] fractions of slide width/height, e.g. [0.2, 0.3, 0.5, 0.6]")
    try:
        v = [float(t) for t in box]
    except Exception:
        raise UserError("box must be 4 numbers [x0, y0, x1, y1] (fractions 0..1)")
    if len(v) != 4 or not all(math.isfinite(t) for t in v):
        raise UserError("box must be 4 finite numbers [x0, y0, x1, y1] (fractions 0..1)")
    c = lambda t: max(0.0, min(1.0, t))
    x0, x1 = sorted((c(v[0]), c(v[2])))
    y0, y1 = sorted((c(v[1]), c(v[3])))
    if x1 - x0 < 1e-4 or y1 - y0 < 1e-4:
        raise UserError("box is empty after clamping to 0..1; give x0<x1 and y0<y1 as fractions of the slide")
    return (x0, y0, x1, y1)


@lru_cache(maxsize=6)
def _maps(bid: str) -> dict:
    return core.maps(bid)


@lru_cache(maxsize=64)
def _cells_by_frac(bid: str) -> tuple[float, float]:
    """64 um grid cells per unit fraction of slide width / height. Recovers the scanner's integer cell size
    from the grid shape (scan.py floors: gw = level_w // g, cell index = level_px // g); falls back to mpp."""
    s = core.open_slide(bid); W, H = s.dimensions
    _, gh, gw = _maps(bid)["pos_frac"].shape
    mpp = _mpp(bid)
    for lvl, d in enumerate(s.level_downsamples):
        lw, lh = s.level_dimensions[lvl]
        for g in {int(GRID_UM / (mpp * d)), int(round(GRID_UM / (mpp * d))), int(math.ceil(GRID_UM / (mpp * d)))}:
            if g >= 1 and lw // g == gw and lh // g == gh:
                return lw / g, lh / g
    return W * mpp / GRID_UM, H * mpp / GRID_UM


def _sample(arr: np.ndarray, box, w: int, h: int, per_x: float, per_y: float) -> np.ndarray:
    """Nearest-sample a 2-D array onto a w x h image of `box`. per_x/per_y = array cells per unit fraction."""
    x0, y0, x1, y1 = box
    fx = x0 + (np.arange(w) + 0.5) / w * (x1 - x0)
    fy = y0 + (np.arange(h) + 0.5) / h * (y1 - y0)
    cx = np.clip((fx * per_x).astype(int), 0, arr.shape[1] - 1)
    cy = np.clip((fy * per_y).astype(int), 0, arr.shape[0] - 1)
    out = arr[np.ix_(cy, cx)]
    # cells beyond the floor-truncated grid are outside the array: blank them
    out = np.where((fy * per_y < arr.shape[0])[:, None] & (fx * per_x < arr.shape[1])[None, :], out, 0)
    return out


def _mask_on(bid: str, name: str, box, w: int, h: int) -> np.ndarray:
    m = _maps(bid)[name]
    return _sample(m, box, w, h, m.shape[1], m.shape[0]).astype(bool)


def _tint(img: Image.Image, mask: np.ndarray, col, alpha=0.4, edge=True) -> Image.Image:
    a = np.asarray(img).astype(np.float32)
    c = np.array(col, np.float32)
    a[mask] = (1 - alpha) * a[mask] + alpha * c
    if edge and mask.any():
        e = mask & ~ndi.binary_erosion(mask, iterations=max(1, min(a.shape[:2]) // 400))
        a[e] = c
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def _fam_index(bid: str, stain: str, marker: str) -> int:
    fam = core.cohort()["marker_family"][stain][0 if marker == "m1" else 1]
    return _maps(bid)["families"].index(fam)


def _marker_label(stain: str, marker: str) -> str:
    name = core.marker_names(stain)[0 if marker == "m1" else 1]
    valid, rho = VALIDATION.get((stain, marker), (False, float("nan")))
    tag = (f"validated vs lab HALO, within-region Spearman {rho:.2f}" if valid
           else f"UNVALIDATED (within-region Spearman vs lab HALO only {rho:.2f}; treat as exploratory)")
    return f"{name} [{tag}]"


def _cmap(t: np.ndarray) -> np.ndarray:
    """0..1 -> yellow..red RGB."""
    return np.stack([np.full_like(t, 255.0), 255.0 * (1 - t), np.zeros_like(t)], -1)


def _marker_overlay(img, bid, stain, marker, box):
    m = _maps(bid)
    fi = _fam_index(bid, stain, marker)
    pf, tf = m["pos_frac"][fi], m["tis_frac"]
    vals = pf[tf > 0.25]
    vmax = float(np.percentile(vals, 99)) if vals.size else 0.0
    vmax = max(vmax, 0.005)
    px, py = _cells_by_frac(bid)
    w, h = img.size
    v = _sample(pf, box, w, h, px, py)
    t = _sample(tf, box, w, h, px, py)
    tn = np.clip(v / vmax, 0, 1)
    alpha = np.where((t > 0.1) & (tn > 0.05), 0.08 + 0.37 * tn, 0.0)[..., None]
    a = np.asarray(img).astype(np.float32)
    a = (1 - alpha) * a + alpha * _cmap(tn)
    legend = (f"heat = {_marker_label(stain, marker)} positive fraction of tissue per 64 um cell; "
              f"yellow (low) -> red (>= {100 * vmax:.2f}%, this slide's 99th percentile, a RELATIVE scale); "
              f"clear = ~0 or no tissue. Slide-wide {marker} = {100 * float(core.cohort_row(bid).get(marker) or 0):.3f}% "
              f"of tissue (use this, not the colour, to judge burden)")
    return Image.fromarray(a.clip(0, 255).astype(np.uint8)), legend


def _to_px(box, w, h, fx, fy):
    x0, y0, x1, y1 = box
    return (fx - x0) / (x1 - x0) * w, (fy - y0) / (y1 - y0) * h


def _focus_overlay(img, bid, box):
    f = np.asarray(_maps(bid)["focus"])
    w, h = img.size
    if f.size == 0 or len(f) == 0:
        return img, "focus: no focus measurements exist for this slide"
    lv = f[:, 2]
    p10 = float(np.percentile(lv, 10))
    lo, hi = float(np.percentile(lv, 10)), float(np.percentile(lv, 90))
    d = ImageDraw.Draw(img)
    r = max(4, min(w, h) // 70)
    n_in = 0
    for fx, fy, v in f:
        x, y = _to_px(box, w, h, fx, fy)
        if not (0 <= x < w and 0 <= y < h):
            continue
        n_in += 1
        if v <= p10:
            col = (255, 0, 0)
        else:
            t = float(np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1))
            col = (int(255 * (1 - t)), int(160 + 60 * t), 0)    # orange -> green
        d.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(0, 0, 0), width=2)
    legend = (f"focus: dots = sampled 512 px full-resolution patches, coloured by Laplacian variance (sharpness); "
              f"RED = slide's blurriest 10% (<= {p10:.0f}), orange -> green = sharper (slide median "
              f"{float(np.median(lv)):.0f}); {n_in} of {len(f)} points fall in this view")
    return img, legend


def _rois_overlay(img, bid, box):
    rois = core.cohort_row(bid).get("rois") or []
    w, h = img.size
    d = ImageDraw.Draw(img)
    fnt = _font(max(14, min(w, h) // 25))
    lines = []
    for i, r in enumerate(rois, 1):
        bx = r["box"]
        a = _to_px(box, w, h, bx[0], bx[1]); b = _to_px(box, w, h, bx[2], bx[3])
        d.rectangle([a[0], a[1], b[0], b[1]], outline=(0, 230, 255), width=max(2, min(w, h) // 250))
        d.text((a[0] + 4, a[1] + 2), str(i), fill=(0, 230, 255), font=fnt, stroke_width=2, stroke_fill=(0, 0, 0))
        lines.append(f"  ROI {i}: box {[round(t, 4) for t in bx]}, ~{r.get('size_mm', '?')} mm, {r.get('why', '')}")
    legend = "rois: cyan rectangles = pipeline-suggested regions of interest, numbered by rank (1 = best)"
    if lines:
        legend += "\n" + "\n".join(lines)
    else:
        legend += " (none for this slide)"
    return img, legend


def _render(bid: str, box, max_px: int, overlay: str):
    """Blocking: read pixels + draw overlay. Returns (image, um_per_px, legend, box_used)."""
    region, stain = _info(bid)
    try:
        img, umpp = core.read_box(bid, box, max_px=max_px)
    except ValueError as e:
        raise UserError(str(e))
    except Exception:
        raise UserError("could not read slide pixels for this slide/box; try a different box")
    b = box or (0.0, 0.0, 1.0, 1.0)
    w, h = img.size
    legend = "no overlay"
    if overlay in MASK_COL:
        m = _mask_on(bid, overlay, b, w, h)
        img = _tint(img, m, MASK_COL[overlay])
        legend = f"{overlay}: {MASK_DESC[overlay]}, tinted and outlined in RGB{MASK_COL[overlay]}"
        if not m.any():
            legend += " (none in this view)"
    elif overlay in ("m1", "m2"):
        img, legend = _marker_overlay(img, bid, stain, overlay, b)
    elif overlay == "focus":
        img, legend = _focus_overlay(img, bid, b)
    elif overlay == "rois":
        img, legend = _rois_overlay(img, bid, b)
    return img, umpp, legend, b


def _header(bid, box, img, umpp, legend, extra=""):
    region, stain = _info(bid)
    w, h = img.size
    mk = core.marker_names(stain)
    lines = [f"slide {bid} | region {region} | stain {stain} (m1 = {mk[0]} [validated], m2 = {mk[1]} [UNVALIDATED])",
             f"box [x0, y0, x1, y1] = {[round(t, 4) for t in box]}  ({COORDS})",
             f"image {w} x {h} px at {umpp:.2f} um/px -> field of view {w * umpp / 1000:.3f} x {h * umpp / 1000:.3f} mm",
             f"overlay legend: {legend}"]
    if extra:
        lines.append(extra)
    return "\n".join(lines)


async def _run(fn, *a):
    return await asyncio.to_thread(fn, *a)


def _fail(e: Exception) -> dict:
    if isinstance(e, UserError):
        return core.err(str(e))
    logging.getLogger("pathnd.vision").exception("vision tool failed")
    return core.err(f"internal error in vision tool ({type(e).__name__}); try again with different arguments")


# ---------- tools ----------
@tool("view_slide",
      "Look at a slide (or part of it) as an image, optionally with an overlay. " + COORDS +
      " box = [x0, y0, x1, y1] fractions (omit for the whole slide). max_px = longest side of the returned image "
      "(256..1024, default 1024). overlay: none | tissue | fold | holes | pen (QC masks, tinted) | focus (sharpness "
      "dots, red = blurriest 10%) | m1 | m2 (marker heat: AT stain m1 = AT8 tau, m2 = pTDP-43; I6 stain m1 = 6E10 "
      "amyloid, m2 = Iba1 microglia; m2 markers are UNVALIDATED) | rois (numbered suggested ROIs). Returns the image "
      "plus slide id, region, stain, um/px, field of view in mm and a legend. Also moves the user's viewer there.",
      {"type": "object",
       "properties": {
           "bid": {"type": "string", "description": "blind slide id, e.g. S001348"},
           "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                   "description": "[x0, y0, x1, y1] as fractions 0..1 of slide width/height, top-left origin"},
           "max_px": {"type": "integer", "minimum": 256, "maximum": 1024, "default": 1024},
           "overlay": {"type": "string", "enum": OVERLAYS, "default": "none"}},
       "required": ["bid"]},
      annotations=ToolAnnotations(readOnlyHint=True))
async def view_slide(args: dict) -> dict:
    try:
        bid = _bid(args)
        box = _norm_box(args.get("box"))
        overlay = str(args.get("overlay") or "none")
        if overlay not in OVERLAYS:
            raise UserError(f"overlay must be one of {OVERLAYS}")
        try:
            max_px = int(args.get("max_px") or 1024)
        except Exception:
            raise UserError("max_px must be an integer 256..1024")
        max_px = max(256, min(core.MAX_PX, max_px))
        img, umpp, legend, b = await _run(_render, bid, box, max_px, overlay)
        core.viewer(bid, box, overlay)
        return core.ok(core.text(_header(bid, b, img, umpp, legend)), core.image(img))
    except Exception as e:
        return _fail(e)


def _zoom_box(bid: str, cx: float, cy: float, fov_um: float):
    s = core.open_slide(bid); W, H = s.dimensions
    mpp = _mpp(bid)
    hw = min(0.5, fov_um / (mpp * W) / 2); hh = min(0.5, fov_um / (mpp * H) / 2)
    cx = min(max(cx, hw), 1 - hw); cy = min(max(cy, hh), 1 - hh)   # shift at edges, keep the size
    native = int(math.ceil(max(2 * hw * W, 2 * hh * H)))
    return (cx - hw, cy - hh, cx + hw, cy + hh), min(core.MAX_PX, max(64, native))


@tool("zoom",
      "High-magnification look centred on a point. " + COORDS +
      " cx, cy = centre as fractions; fov_um = width (and height) of the field of view in micrometres "
      "(100..20000, default 500; ~500 um shows individual tangles/plaques/cells, 2000 um shows cortical layers). "
      "Uses native scan resolution (~0.5 um/px) when the field fits in 1024 px. Optional overlay as in view_slide. "
      "Returns the image with um/px and field of view. Also moves the user's viewer there.",
      {"type": "object",
       "properties": {
           "bid": {"type": "string", "description": "blind slide id, e.g. S001348"},
           "cx": {"type": "number", "minimum": 0, "maximum": 1, "description": "centre x, fraction of slide width"},
           "cy": {"type": "number", "minimum": 0, "maximum": 1, "description": "centre y, fraction of slide height"},
           "fov_um": {"type": "number", "minimum": FOV_MIN, "maximum": FOV_MAX, "default": 500},
           "overlay": {"type": "string", "enum": OVERLAYS, "default": "none"}},
       "required": ["bid", "cx", "cy"]},
      annotations=ToolAnnotations(readOnlyHint=True))
async def zoom(args: dict) -> dict:
    try:
        bid = _bid(args)
        try:
            cx, cy = float(args["cx"]), float(args["cy"])
            fov = float(args.get("fov_um") or 500)
        except Exception:
            raise UserError("cx, cy must be numbers (fractions 0..1 of slide width/height); fov_um a number in um")
        if not all(math.isfinite(t) for t in (cx, cy, fov)):
            raise UserError("cx, cy, fov_um must be finite numbers")
        if not (0 <= cx <= 1 and 0 <= cy <= 1):
            raise UserError("cx and cy must be fractions between 0 and 1 (top-left origin)")
        overlay = str(args.get("overlay") or "none")
        if overlay not in OVERLAYS:
            raise UserError(f"overlay must be one of {OVERLAYS}")
        note = ""
        if fov < FOV_MIN or fov > FOV_MAX:
            note = f"note: fov_um {fov:g} was clamped to {FOV_MIN:g}..{FOV_MAX:g} um"
            fov = max(FOV_MIN, min(FOV_MAX, fov))
        box, px = await _run(_zoom_box, bid, cx, cy, fov)
        img, umpp, legend, b = await _run(_render, bid, box, px, overlay)
        core.viewer(bid, tuple(round(t, 5) for t in b), overlay)
        return core.ok(core.text(_header(bid, b, img, umpp, legend, note)), core.image(img))
    except Exception as e:
        return _fail(e)


def _artifact_frac_grid(bid: str, gh: int, gw: int) -> np.ndarray:
    """Fraction of each 64 um grid cell covered by pen or fold (box-averaged mask)."""
    m = _maps(bid)
    art = (m["pen"] | m["fold"]).astype(np.float32)
    px, py = _cells_by_frac(bid)                 # cells per unit fraction
    # mask px per cell
    sx, sy = art.shape[1] / px, art.shape[0] / py
    full_w, full_h = max(1, int(round(art.shape[1] / sx))), max(1, int(round(art.shape[0] / sy)))
    small = np.asarray(Image.fromarray(art).resize((full_w, full_h), Image.BOX))
    out = np.zeros((gh, gw), np.float32)
    hh, ww = min(gh, small.shape[0]), min(gw, small.shape[1])
    out[:hh, :ww] = small[:hh, :ww]
    return out


def _hotspots(bid: str, marker: str, n: int):
    region, stain = _info(bid)
    m = _maps(bid)
    fi = _fam_index(bid, stain, marker)
    pf, tf = m["pos_frac"][fi].astype(np.float64), m["tis_frac"].astype(np.float64)
    gh, gw = tf.shape
    art = _artifact_frac_grid(bid, gh, gw)
    tf_clean = np.where(art > 0.05, 0.0, tf)
    win = max(3, int(round(500.0 / GRID_UM)))            # ~0.5 mm
    num = ndi.uniform_filter(pf * tf_clean, win, mode="constant")
    den = ndi.uniform_filter(tf_clean, win, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        local = np.where(den > 0.3, num / np.maximum(den, 1e-9), 0.0)
    local[tf_clean < 0.5] = 0.0
    px, py = _cells_by_frac(bid)
    peaks = []
    work = local.copy()
    for _ in range(n):
        i = int(np.argmax(work)); y, x = divmod(i, gw)
        v = float(work[y, x])
        if v <= 0:
            break
        peaks.append(((x + 0.5) / px, (y + 0.5) / py, 100 * v))
        work[max(0, y - win):y + win + 1, max(0, x - win):x + win + 1] = 0     # non-overlapping windows
    img, umpp = core.read_box(bid, None, max_px=core.MAX_PX)
    w, h = img.size
    d = ImageDraw.Draw(img)
    fnt = _font(max(16, min(w, h) // 30))
    r = max(10, int(round(500.0 / umpp / 2)))           # circle ~ the 0.5 mm window
    for k, (fx, fy, v) in enumerate(peaks, 1):
        x, y = fx * w, fy * h
        d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 0, 0), width=3)
        d.text((x + r + 2, y - r), str(k), fill=(255, 255, 0), font=fnt, stroke_width=3, stroke_fill=(0, 0, 0))
    row = core.cohort_row(bid)
    slide_pct = 100 * float(row.get(marker) or 0.0)
    return peaks, img, umpp, slide_pct, win


@tool("hotspots",
      "Find the densest neighbourhoods of a marker on a slide. " + COORDS +
      " marker m1 | m2 (AT stain: m1 = AT8 tau [validated], m2 = pTDP-43 [UNVALIDATED]; I6 stain: m1 = 6E10 amyloid "
      "[validated], m2 = Iba1 microglia [UNVALIDATED]). Smooths the 64 um positive-fraction grid with a ~0.5 mm "
      "window, ignores pen/fold areas and glass, and returns up to n (default 5, max 20) non-overlapping peaks as "
      "(cx, cy, local % of tissue positive) plus one overview image with numbered red circles. "
      "Follow up with zoom(bid, cx, cy, fov_um=500) to inspect each one.",
      {"type": "object",
       "properties": {
           "bid": {"type": "string", "description": "blind slide id, e.g. S001348"},
           "marker": {"type": "string", "enum": ["m1", "m2"]},
           "n": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5}},
       "required": ["bid", "marker"]},
      annotations=ToolAnnotations(readOnlyHint=True))
async def hotspots(args: dict) -> dict:
    try:
        bid = _bid(args)
        marker = str(args.get("marker") or "")
        if marker not in ("m1", "m2"):
            raise UserError("marker must be 'm1' or 'm2' (see the tool description for what each means per stain)")
        try:
            n = int(args.get("n") or 5)
        except Exception:
            raise UserError("n must be an integer 1..20")
        n = max(1, min(20, n))
        region, stain = _info(bid)
        peaks, img, umpp, slide_pct, win = await _run(_hotspots, bid, marker, n)
        core.viewer(bid, None, marker)
        lab = _marker_label(stain, marker)
        lines = [f"slide {bid} | region {region} | stain {stain} | marker {marker} = {lab}",
                 f"{COORDS} Overview image {img.width} x {img.height} px at {umpp:.1f} um/px; "
                 f"red circles ~0.5 mm wide, numbered by rank.",
                 f"slide-wide {marker} positive fraction of tissue: {slide_pct:.3f}%",
                 f"window: {win} x {win} cells of 64 um (~{win * GRID_UM / 1000:.2f} mm); pen/fold cells excluded"]
        if not peaks:
            lines.append("no positive neighbourhoods found (marker essentially absent on clean tissue)")
        else:
            if len(peaks) < n:
                lines.append(f"only {len(peaks)} non-overlapping positive peaks found (asked for {n})")
            lines.append("rank: cx, cy -> local % of tissue positive (0.5 mm neighbourhood), fold over slide average")
            for k, (fx, fy, v) in enumerate(peaks, 1):
                ratio = f"{v / slide_pct:.1f}x" if slide_pct > 0 else "n/a"
                lines.append(f"  {k}: cx={fx:.4f}, cy={fy:.4f} -> {v:.2f}% ({ratio})")
            fx, fy, _ = peaks[0]
            lines.append(f"next: zoom(bid='{bid}', cx={fx:.4f}, cy={fy:.4f}, fov_um=500) to see hotspot 1 at "
                         f"cellular resolution, or view_slide with overlay='{marker}' for the heat map.")
        return core.ok(core.text("\n".join(lines)), core.image(img))
    except Exception as e:
        return _fail(e)


def _artifacts(bid: str, per_type: int = 5, min_mm2: float = 0.01):
    s = core.open_slide(bid); W, H = s.dimensions
    mpp = _mpp(bid)
    m = _maps(bid)
    mh, mw = m["tissue"].shape
    px_mm2 = (W * mpp / mw / 1000) * (H * mpp / mh / 1000)
    found = {}
    for kind in ("fold", "pen", "holes"):
        mask = m[kind]
        comps = []
        total = float(mask.sum()) * px_mm2
        if mask.any():
            lab, k = ndi.label(mask)
            sizes = np.bincount(lab.ravel(), minlength=k + 1)[1:]
            objs = ndi.find_objects(lab)
            order = np.argsort(-sizes)
            for j in order[:per_type]:
                a = float(sizes[j]) * px_mm2
                if a < min_mm2:
                    break
                sl = objs[j]
                comps.append({"box": [round(sl[1].start / mw, 4), round(sl[0].start / mh, 4),
                                      round(sl[1].stop / mw, 4), round(sl[0].stop / mh, 4)],
                              "mm2": round(a, 3),
                              "edge": bool(sl[0].start == 0 or sl[1].start == 0 or sl[0].stop >= mh or sl[1].stop >= mw)})
            n_all = int(k)
        else:
            n_all = 0
        found[kind] = {"total_mm2": round(total, 3), "n_components": n_all, "largest": comps}
    img, umpp = core.read_box(bid, None, max_px=core.MAX_PX)
    w, h = img.size
    for kind in ("fold", "pen", "holes"):
        img = _tint(img, _mask_on(bid, kind, (0, 0, 1, 1), w, h), MASK_COL[kind], alpha=0.45, edge=False)
    d = ImageDraw.Draw(img)
    fnt = _font(max(14, min(w, h) // 35))
    tag = {"fold": "F", "pen": "P", "holes": "H"}
    for kind, info in found.items():
        for i, c in enumerate(info["largest"], 1):
            b = c["box"]; pad = 4
            d.rectangle([b[0] * w - pad, b[1] * h - pad, b[2] * w + pad, b[3] * h + pad],
                        outline=MASK_COL[kind], width=3)
            d.text((b[0] * w, max(0, b[1] * h - pad - getattr(fnt, "size", 14) - 2)),
                   f"{tag[kind]}{i}", fill=MASK_COL[kind], font=fnt, stroke_width=2, stroke_fill=(0, 0, 0))
    focus = np.asarray(m["focus"])
    blur = []
    if focus.size and len(focus):
        p10 = float(np.percentile(focus[:, 2], 10))
        blur = [(round(float(a), 4), round(float(b), 4), round(float(v), 1)) for a, b, v in focus if v <= p10]
    return found, img, umpp, blur


@tool("artifact_check",
      "List a slide's QC artifacts with locations: the largest tissue folds, pen-ink marks and holes/tears as "
      "boxes [x0, y0, x1, y1] with area in mm^2, the slide's QC flags vs cohort thresholds, and the blurriest "
      "focus samples. " + COORDS + " Returns an overview image with folds (magenta, F1..), pen (orange, P1..) and "
      "holes (cyan, H1..) tinted and outlined. Use zoom or view_slide(box=...) to inspect any of them.",
      {"type": "object",
       "properties": {"bid": {"type": "string", "description": "blind slide id, e.g. S001348"}},
       "required": ["bid"]},
      annotations=ToolAnnotations(readOnlyHint=True))
async def artifact_check(args: dict) -> dict:
    try:
        bid = _bid(args)
        region, stain = _info(bid)
        found, img, umpp, blur = await _run(_artifacts, bid)
        row = core.cohort_row(bid)
        th = core.cohort()["thresholds"]
        lines = [f"slide {bid} | region {region} | stain {stain}",
                 f"{COORDS} Overview image {img.width} x {img.height} px at {umpp:.1f} um/px.",
                 f"tissue {row.get('tissue_mm2')} mm^2 (min {th.get('tissue_mm2_min')}); "
                 f"folds {_pct(row.get('fold_frac'))} of tissue (max {_pct(th.get('fold_frac_max'))}); "
                 f"holes/tears {_pct(row.get('hole_frac'))} of tissue (max {_pct(th.get('hole_frac_max'))}); "
                 f"pen {row.get('pen_mm2')} mm^2 (max {th.get('pen_mm2_max')}); focus median {row.get('focus_median')}"]
        flags = row.get("flags") or []
        if flags:
            lines.append("QC flags: " + "; ".join(f"{f.get('name')} ({f.get('level')}: {f.get('why')})"
                                                  if isinstance(f, dict) else str(f) for f in flags))
        else:
            lines.append("QC flags: none")
        tag = {"fold": "F", "pen": "P", "holes": "H"}
        for kind, info in found.items():
            lines.append(f"{kind}: {info['total_mm2']} mm^2 total in {info['n_components']} component(s)"
                         + ("" if info["largest"] else " (none >= 0.01 mm^2)"))
            for i, c in enumerate(info["largest"], 1):
                lines.append(f"  {tag[kind]}{i}: box {c['box']}, {c['mm2']} mm^2"
                             + (" (touches the slide edge: may be a scanner border band, not tissue)" if c["edge"] else ""))
        if blur:
            lines.append("blurriest 10% of focus samples (cx, cy, Laplacian variance; low = blurry): "
                         + ", ".join(f"({a}, {b}, {v})" for a, b, v in blur[:8]))
        totals = {k: v["total_mm2"] for k, v in found.items()}
        top = max(totals, key=totals.get)
        ov = top if totals[top] > 0 else "none"
        core.viewer(bid, None, ov)
        return core.ok(core.text("\n".join(lines)), core.image(img))
    except Exception as e:
        return _fail(e)


TOOLS = [view_slide, zoom, hotspots, artifact_check]
