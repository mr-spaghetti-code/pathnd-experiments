"""Pixel baselines on the SAME 256 tiles per slide as the encoders (tiles/<id>.npz coords).

colorhist: per-tile RGB histogram, 16 bins/channel over [0,256), each channel normalised to sum 1 -> 48-d
randproj : per-tile 224x224 RGB -> 16x16 (PIL box downsample) -> /255 -> flatten 768 ->
           fixed Gaussian projection W (768 x 512, N(0, 1/768), numpy default_rng(0)) -> 512-d (linear, no nonlinearity)
Output: emb/<name>/<blind_id>.npz with feats float32 (N,D), coords int64 (N,2) -- same format as embed.py.
CPU only; no GPU lock needed.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import openslide
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
TILE = 224
BINS = 16
DS = 16
RP_DIM = 512
W = np.random.default_rng(0).normal(0, 1 / np.sqrt(DS * DS * 3), size=(DS * DS * 3, RP_DIM)).astype(np.float32)


def work(args):
    bid, svs = args
    out_h = os.path.join(ROOT, "emb", "colorhist", f"{bid}.npz")
    out_r = os.path.join(ROOT, "emb", "randproj", f"{bid}.npz")
    if os.path.exists(out_h) and os.path.exists(out_r):
        return bid, "skip"
    coords = np.load(os.path.join(ROOT, "tiles", f"{bid}.npz"))["coords"]
    sl = openslide.OpenSlide(svs)
    H = np.zeros((len(coords), 3 * BINS), np.float32)
    R = np.zeros((len(coords), DS * DS * 3), np.float32)
    for i, (x, y) in enumerate(coords):
        im = sl.read_region((int(x), int(y)), 0, (TILE, TILE)).convert("RGB")
        a = np.asarray(im)
        for c in range(3):
            h = np.bincount(a[..., c].ravel() // (256 // BINS), minlength=BINS).astype(np.float32)
            H[i, c * BINS:(c + 1) * BINS] = h / h.sum()
        R[i] = np.asarray(im.resize((DS, DS), Image.BOX), np.float32).ravel() / 255.0
    sl.close()
    np.savez(out_h, feats=H, coords=coords, encoder="colorhist", hf_id="none")
    np.savez(out_r, feats=(R @ W).astype(np.float32), coords=coords, encoder="randproj", hf_id="none")
    return bid, "ok"


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "emb", "colorhist"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "emb", "randproj"), exist_ok=True)
    s = pd.read_csv(os.path.join(ROOT, "slides.csv"))
    jobs = list(zip(s.blind_id, s.svs))
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    with Pool(n) as p:
        for k, (bid, st) in enumerate(p.imap_unordered(work, jobs)):
            if k % 20 == 0:
                print(k, bid, st, flush=True)
    print("done", len(jobs), flush=True)
