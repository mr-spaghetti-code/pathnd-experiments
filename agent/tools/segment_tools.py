"""Grey-matter (cortex) vs white-matter segmentation tools.

Wraps foundation/segment (train_gm.py U-Net with a ResNet-50 encoder, trained on SEA-AD HALO analysis
polygons at 16 um/px). Prefers the honest out-of-fold prediction (segment/pred/<bid>.npy); falls back to
the final model (segment/gm_unet.pt) run on the slide; otherwise reports that the model is still training.

Label caveat: HALO polygons cover only the cortex SEA-AD analysed, so the model was supervised/scored only
inside the convex hull of the annotation + 0.5 mm. "White matter" below means non-grey tissue; it is less
reliable far from the annotated cortex.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
from claude_agent_sdk import ToolAnnotations, tool
from PIL import Image

try:
    from agent import core
except ImportError:  # run with agent/ itself on sys.path
    import core

# Module-level so tests can point them at a tmp dir.
PRED_DIR: Path = core.SEG / "pred"
MODEL_PATH: Path = core.SEG / "gm_unet.pt"
RESULTS_DIR: Path = core.SEG / "results"
DATA_DIR: Path = core.SEG / "data"

THRESH = 128  # uint8 prob >= 0.5, same as train_gm.evaluate
VALIDATION = {"AT8": ("validated", 0.90), "6E10 (amyloid)": ("validated", 0.70),
              "pTDP-43": ("UNVALIDATED", 0.31), "Iba1 (microglia)": ("UNVALIDATED", 0.42)}
CAVEAT = ("Label caveat: the model learned from HALO analysis polygons, which cover only the cortex SEA-AD "
          "analysed; it was trained and scored only inside the convex hull of those polygons + 0.5 mm. "
          "'White matter' here means non-grey tissue and is less reliable far from the annotated cortex.")

_model = None
_model_dev = None
_model_lock = threading.Lock()
_cache: dict[str, tuple[np.ndarray, str]] = {}
_cache_lock = threading.Lock()


class NotReady(Exception):
    pass


# ---------- grids ----------
def _down2(a: np.ndarray) -> np.ndarray:
    """8 -> 16 um/px exactly like build_gm.py: crop to even size, 2x2 mean."""
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2, *a.shape[2:]).mean((1, 3))


def _mpp16(bid: str) -> float:
    s = core.open_slide(bid)
    mpp = float(s.properties.get("openslide.mpp-x", 0.5016))
    return mpp * float(s.level_downsamples[2]) * 2


def _tissue16(bid: str) -> np.ndarray:
    return _down2(core.maps(bid)["tissue"].astype(np.float32)) >= 0.5


def _rgb16(bid: str, shape: tuple[int, int]) -> np.ndarray:
    p = DATA_DIR / f"{bid}.npz"
    if p.exists():
        try:
            rgb = np.load(p)["rgb"]
            if rgb.shape[:2] == shape:
                return rgb
        except Exception:
            pass
    s = core.open_slide(bid)
    if s.level_count < 3:
        raise NotReady(f"slide {bid} has no level-2 pyramid layer; the segmentation grid cannot be built")
    rgb = np.asarray(s.read_region((0, 0), 2, s.level_dimensions[2]).convert("RGB"))
    rgb16 = _down2(rgb).astype(np.uint8)
    if rgb16.shape[:2] != shape:
        raise NotReady(f"slide {bid}: level-2 image does not match the tissue mask grid")
    return rgb16


# ---------- grey-matter probability ----------
def _load_model():
    global _model, _model_dev
    with _model_lock:
        if _model is not None:
            return _model, _model_dev
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # encoder weights are cached locally
        import torch
        if str(core.SEG) not in sys.path:
            sys.path.insert(0, str(core.SEG))
        import train_gm
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            m = train_gm.UNet()
            m.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
        except Exception as e:  # file being written, or incompatible
            raise NotReady(f"the saved grey-matter model could not be loaded yet ({type(e).__name__})")
        m.to(dev).eval()
        _model, _model_dev = m, dev
        return _model, _model_dev


TILE, OVERLAP = 768, 96  # tiled inference keeps CPU memory bounded (whole-slide CPU forward needs > 3 GB)


def predict_tiled(m, rgb: np.ndarray, dev: str) -> np.ndarray:
    """Same as train_gm.predict (sigmoid, horizontal-flip TTA, pad 240) but in overlapping tiles."""
    import torch
    H, W = rgb.shape[:2]
    out = np.zeros((H, W), np.float32)
    step = TILE - 2 * OVERLAP
    ac = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)
    with torch.no_grad(), ac:
        for y in range(0, H, step):
            for x in range(0, W, step):
                y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP)
                y1, x1 = min(H, y + step + OVERLAP), min(W, x + step + OVERLAP)
                a = rgb[y0:y1, x0:x1]
                h, w = a.shape[:2]
                hp, wp = (h + 31) // 32 * 32, (w + 31) // 32 * 32
                a = np.pad(a, [(0, hp - h), (0, wp - w), (0, 0)], constant_values=240)
                t = torch.from_numpy(a).to(dev).permute(2, 0, 1)[None].float() / 255
                p = (torch.sigmoid(m(t).float()) + torch.sigmoid(m(t.flip(-1)).float()).flip(-1))[0, 0, :h, :w] / 2
                p = p.cpu().numpy()
                cy0, cx0 = y - y0, x - x0                      # keep only the tile centre
                cy1, cx1 = min(h, cy0 + step), min(w, cx0 + step)
                out[y:y + cy1 - cy0, x:x + cx1 - cx0] = p[cy0:cy1, cx0:cx1]
    return out


def _run_model(bid: str, shape: tuple[int, int]) -> np.ndarray:
    import torch
    m, dev = _load_model()
    rgb = _rgb16(bid, shape)
    with _model_lock:
        if dev == "cpu":
            torch.set_num_threads(max(1, min(8, (os.cpu_count() or 2) // 2)))
        p = predict_tiled(m, rgb, dev)
    return (np.clip(p, 0, 1) * 255).astype(np.uint8)


def gm_prob(bid: str) -> tuple[np.ndarray, str]:
    """(uint8 grey-matter probability at 16 um/px, source). source in {'oof', 'final'}. Raises NotReady."""
    with _cache_lock:
        if bid in _cache:
            return _cache[bid]
    shape = _tissue16(bid).shape
    res = None
    p = PRED_DIR / f"{bid}.npy"
    if p.exists():
        try:
            a = np.load(p)
            if a.shape == shape:
                res = (a.astype(np.uint8), "oof")
        except Exception:
            res = None  # being written; try the model
    if res is None and MODEL_PATH.exists():
        res = (_run_model(bid, shape), "final")
    if res is None:
        raise NotReady(f"no grey-matter map for {bid} yet: the segmentation model is still training on the GPU "
                       "(no out-of-fold prediction for this slide and no final model saved). Try again later.")
    with _cache_lock:
        while len(_cache) >= 16:                      # small LRU-ish bound (~2 MB per slide)
            _cache.pop(next(iter(_cache)))
        _cache[bid] = res
    return res


# ---------- accuracy notes ----------
def _read_jsonl(path: Path) -> list[dict]:
    rows = {}
    if not path.exists():
        return []
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
            rows[(r["bid"], r.get("tag"))] = r
        except Exception:
            continue  # partial trailing line while training writes
    return list(rows.values())


def accuracy_note(bid: str, region: str) -> dict:
    rows = [r for r in _read_jsonl(RESULTS_DIR / "cv.jsonl") if r.get("tag") == "all"]
    if not rows:
        return {"note": "no cross-validation results yet (training in progress)"}
    d = np.array([r["dice"] for r in rows], float)
    rd = np.array([r["dice"] for r in rows if r.get("region") == region], float)
    out = {"cv_median_dice_all": round(float(np.median(d)), 3), "cv_n_slides": len(d),
           "scored_inside": "convex hull of HALO cortex annotation + 0.5 mm"}
    if rd.size:
        out[f"cv_median_dice_{region}"] = round(float(np.median(rd)), 3)
        out[f"cv_n_{region}"] = int(rd.size)
    mine = [r for r in rows if r["bid"] == bid]
    if mine:
        out["this_slide_dice_oof"] = mine[0]["dice"]
    return out


# ---------- core computations ----------
def _gm_summary(bid: str) -> dict:
    prob, src = gm_prob(bid)
    t = _tissue16(bid)
    gm = (prob >= THRESH) & t
    px_mm2 = (_mpp16(bid) / 1000) ** 2
    return dict(prob=prob, src=src, tissue=t, gm=gm, gm_mm2=float(gm.sum() * px_mm2),
                wm_mm2=float((t & ~gm).sum() * px_mm2), tissue_mm2=float(t.sum() * px_mm2))


def _overview(bid: str, gm: np.ndarray, t: np.ndarray) -> Image.Image:
    rgb = _rgb16(bid, t.shape).astype(np.float32)
    w = t & ~gm
    rgb[gm] = rgb[gm] * .55 + np.array([0, 170, 0]) * .45
    rgb[w] = rgb[w] * .6 + np.array([40, 60, 220]) * .4
    im = Image.fromarray(rgb.astype(np.uint8))
    im.thumbnail((core.MAX_PX, core.MAX_PX), Image.LANCZOS)
    return im


def compartment_burden(bid: str, gm: np.ndarray, t16: np.ndarray) -> dict:
    """Split m1/m2 into grey vs white matter on the 64 um pos_frac grid. Returns dict per marker."""
    m = core.maps(bid)
    pos, tis = m["pos_frac"], m["tis_frac"]
    gh, gw = tis.shape
    k = int(round(t16.shape[0] / gh))
    if k < 1 or gh * k > t16.shape[0] or gw * k > t16.shape[1]:
        raise ValueError("grey-matter map and marker grid do not line up")
    blk = lambda a: a[:gh * k, :gw * k].reshape(gh, k, gw, k).astype(np.float32).sum((1, 3))
    tc, gc = blk(t16), blk(gm & t16)
    f = np.where(tc > 0, gc / np.maximum(tc, 1), 0.0)  # grey-matter fraction of tissue per cell
    wg, ww = tis * f, tis * (1 - f)
    row = core.cohort_row(bid)
    stain = row["stain"]
    out = {}
    for j, (fam, name) in enumerate(zip(core.cohort()["marker_family"][stain], core.marker_names(stain))):
        p = pos[m["families"].index(fam)]
        g = float((p * wg).sum() / max(wg.sum(), 1e-9))
        w = float((p * ww).sum() / max(ww.sum(), 1e-9))
        status, rho = VALIDATION.get(name, ("UNVALIDATED", None))
        out[f"m{j + 1}"] = {
            "marker": name, "validation": f"{status} (within-region Spearman vs lab HALO {rho})",
            "pct_grey_matter_tissue_positive": round(100 * g, 4),
            "pct_white_matter_tissue_positive": round(100 * w, 4),
            "grey_to_white_ratio": round(g / w, 2) if w > 0 else None,
            "pct_whole_tissue_positive": round(100 * float(row[f"m{j + 1}"]), 4),
        }
    out["_gm_share_of_grid_tissue"] = float(wg.sum() / max(tis.sum(), 1e-9))
    return out


def _safe(bid_raw) -> str:
    return core.check_bid(bid_raw)


# ---------- tools ----------
BID_SCHEMA = {"type": "object", "properties": {"bid": {"type": "string", "description": "blind slide id, e.g. S001348"}},
              "required": ["bid"]}


@tool("grey_matter",
      "Grey-matter (cortex) vs white-matter segmentation of one slide at 16 um/px from a U-Net trained on SEA-AD HALO "
      "cortex annotations. Returns grey-matter fraction of tissue, grey and white areas in mm^2, an overview image "
      "(grey matter green, white matter blue), whether the map is an honest out-of-fold prediction or from the final "
      "model, and the model's cross-validated Dice. Also opens the slide in the user's viewer (the viewer may not draw a grey-matter overlay; the returned image shows it).",
      BID_SCHEMA, annotations=ToolAnnotations(readOnlyHint=True))
async def grey_matter(args: dict) -> dict:
    try:
        bid = _safe(args.get("bid", ""))
    except KeyError as e:
        return core.err(str(e.args[0]))
    try:
        s = await asyncio.to_thread(_gm_summary, bid)
        img = await asyncio.to_thread(_overview, bid, s["gm"], s["tissue"])
    except NotReady as e:
        return core.err(str(e))
    except Exception as e:
        return core.err(f"grey-matter segmentation failed for {bid} ({type(e).__name__}); try another slide")
    region = core.slides().loc[bid, "region"]
    src = s["src"]
    in_train = (DATA_DIR / f"{bid}.npz").exists()
    if src == "oof":
        src_txt = "out-of-fold prediction (model was trained without this slide or any slide from the same case: honest)"
    elif in_train:
        src_txt = "final model, which was trained on this slide (optimistic; not an independent test)"
    else:
        src_txt = "final model on a slide it was not trained on (no annotation here to score it)"
    res = {
        "bid": bid, "region": region,
        "grey_matter_fraction_of_tissue": round(s["gm_mm2"] / max(s["tissue_mm2"], 1e-9), 3),
        "grey_matter_mm2": round(s["gm_mm2"], 1), "white_matter_mm2": round(s["wm_mm2"], 1),
        "tissue_mm2": round(s["tissue_mm2"], 1), "resolution_um_per_px": round(_mpp16(bid), 2),
        "source": src_txt, "accuracy": accuracy_note(bid, region), "caveat": CAVEAT,
        "image": "overview: grey matter green, white/non-grey tissue blue",
    }
    core.viewer(bid, None, "gm", note="grey matter (green) vs white matter")
    return core.ok(core.text(res), core.image(img))


@tool("burden_by_compartment",
      "Split a slide's marker burden (marker 1 and 2 of its stain: AT -> AT8 tau, pTDP-43; I6 -> 6E10 amyloid, Iba1) "
      "into grey vs white matter using the grey-matter segmentation. Reports % of grey-matter tissue and % of "
      "white-matter tissue that is marker-positive, with validation status. Grey-matter burden is the number "
      "comparable to the lab's HALO measurements (which are grey-matter only). Validation vs lab HALO: AT8 (rho 0.90) and 6E10 (0.70) validated; pTDP-43 (0.31) and Iba1 (0.42) UNVALIDATED.",
      BID_SCHEMA, annotations=ToolAnnotations(readOnlyHint=True))
async def burden_by_compartment(args: dict) -> dict:
    try:
        bid = _safe(args.get("bid", ""))
    except KeyError as e:
        return core.err(str(e.args[0]))
    try:
        s = await asyncio.to_thread(_gm_summary, bid)
        b = await asyncio.to_thread(compartment_burden, bid, s["gm"], s["tissue"])
    except NotReady as e:
        return core.err(str(e))
    except Exception as e:
        return core.err(f"compartment burden failed for {bid} ({type(e).__name__}); try grey_matter first or another slide")
    b.pop("_gm_share_of_grid_tissue", None)
    res = {
        "bid": bid, "region": core.slides().loc[bid, "region"], "stain": core.slides().loc[bid, "stain"],
        "grey_matter_fraction_of_tissue": round(s["gm_mm2"] / max(s["tissue_mm2"], 1e-9), 3),
        "segmentation_source": "out-of-fold prediction" if s["src"] == "oof" else "final model",
        "markers": b,
        "method": ("positive fraction = chromogen colour-family pixels / tissue pixels on a 64 um grid; each cell split "
                   "by its grey-matter share of tissue (16 um segmentation, threshold 0.5)."),
        "note": ("Neuropathologists read tau/amyloid in grey matter (cortex); lab HALO numbers are grey-matter only. "
                 "pTDP-43 and Iba1 measures are UNVALIDATED. " + CAVEAT),
    }
    core.viewer(bid, None, "gm", note="grey vs white matter burden")
    return core.ok(core.text(res))


TOOLS = [grey_matter, burden_by_compartment]
