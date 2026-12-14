"""Sample tissue tile coordinates for each slide in slides.csv -> tiles/<blind_id>.npz.

Resumable (skips existing outputs), atomic writes, 8 worker processes.
npz keys: coords (N,2) int64 level-0 top-left x,y; n_tissue (int); mask_level; mask_downsample.
"""
import hashlib, json, os, sys, time, traceback
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, openslide
from PIL import ImageFilter

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())
OUT = ROOT / "tiles"


def tissue_mask(slide):
    """Identical rule to neurostage/embed_slides.py: glass-relative gray threshold on lowest level."""
    lvl = slide.level_count - 1
    rgb = slide.read_region((0, 0), lvl, slide.level_dimensions[lvl]).convert("RGB")
    g = np.asarray(rgb.convert("L").filter(ImageFilter.GaussianBlur(4))).astype(float)
    bg = np.percentile(g, 99)
    return (g < bg - 8) & (g > 60), lvl, slide.level_downsamples[lvl]


def candidates(slide, mask, ds, tile):
    W, H = slide.dimensions
    xs, ys = np.arange(0, W - tile, tile), np.arange(0, H - tile, tile)
    return [(x, y) for y in ys for x in xs
            if mask[int((y + tile / 2) / ds) % mask.shape[0], int((x + tile / 2) / ds) % mask.shape[1]]]


def slide_seed(bid):
    return CFG["seed"] + int(hashlib.md5(bid.encode()).hexdigest()[:8], 16)


def work(args):
    bid, svs = args
    out = OUT / f"{bid}.npz"
    if out.exists():
        return bid, "skip", 0
    t0 = time.time()
    try:
        s = openslide.OpenSlide(svs)
        mask, lvl, ds = tissue_mask(s)
        cand = candidates(s, mask, ds, CFG["tile_px"])
        rng = np.random.default_rng(slide_seed(bid))
        idx = rng.choice(len(cand), size=min(CFG["tiles_per_slide"], len(cand)), replace=False)
        coords = np.array([cand[i] for i in idx], dtype=np.int64).reshape(-1, 2)
        tmp = OUT / f".{bid}.tmp.npz"
        np.savez(tmp, coords=coords, n_tissue=len(cand), mask_level=lvl, mask_downsample=ds)
        os.replace(tmp, out)
        return bid, f"ok {len(coords)}/{len(cand)}", time.time() - t0
    except Exception:
        return bid, "FAIL " + traceback.format_exc().splitlines()[-1], time.time() - t0


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "slides.csv")
    todo = [(b, p) for b, p in zip(df.blind_id, df.svs) if not (OUT / f"{b}.npz").exists()]
    print(f"{len(todo)} slides to tile ({len(df) - len(todo)} done)", flush=True)
    fails = 0
    with Pool(8) as pool:
        for bid, msg, dt in pool.imap_unordered(work, todo):
            fails += msg.startswith("FAIL")
            print(f"{bid}: {msg} {dt:.1f}s", flush=True)
    print(f"done, {fails} failures")


if __name__ == "__main__":
    sys.exit(main())
