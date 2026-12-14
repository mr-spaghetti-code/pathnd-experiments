"""Build a flat tile-embedding index for one encoder -> foundation/search/index_<encoder>.npz

Usage (CPU only; memory cap is mandatory on this machine; midnight peaks at ~1.2 GiB):
    CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=300M \
        nice -n 19 ../../bench/.venv/bin/python index.py midnight dinov2_s

Inputs (read-only, from bench/):
    slides.csv                    blind_id, donor, region_short, stain, svs
    tiles/<bid>.npz               coords (256,2) int64 level-0 TOP-LEFT x,y of 224x224 tiles
    tiles/<bid>_layers.npz        layer_names (5,), layer_label (256,) int8, -1 = unlabelled
    emb/<encoder>/<bid>.npz       feats (256,D), coords (same order as tiles)

Tile geometry (verified by recomputing bench colorhist from read_region): a tile is the
224x224 level-0 box with top-left (x, y); its centre is (x+112, y+112); ~112 um wide.

Output arrays (row r = slide_idx*256 + tile; slide_idx follows slides.csv order):
    feats      (N,D) float16, L2-normalised (normalised in float32, then cast)
    bid        (N,) str       blind slide id
    tile       (N,) int16     tile index within the slide's tiles npz
    x, y       (N,) int32     level-0 top-left of the tile
    region     (N,) str       DLPFC / MTG / HIP-MEC / V1-V2
    stain      (N,) str       AT / I6
    donor_hash (N,) str       sha1(donor)[:10] -- never the raw donor id
    layer      (N,) str       Layer1..Layer5-6, or "" when unlabelled
    slide_bid, slide_w, slide_h, slide_mpp, slide_svs   per-slide tables (672,)
    tile_px    scalar         224
    encoder    scalar str
The npz is written UNCOMPRESSED so search.py can memory-map `feats` straight out of the zip.
"""
import hashlib
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import openslide
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent.parent / "bench"
TILE_PX = 224  # bench/config.json tile_px, level 0 (tile_level)


def donor_hash(donor: str) -> str:
    """Short stable pseudonym for a donor (raw ids never leave bench/slides.csv)."""
    return hashlib.sha1(str(donor).encode()).hexdigest()[:10]


def build(encoder: str) -> Path:
    t0 = time.time()
    df = pd.read_csv(BENCH / "slides.csv")
    emb_dir = BENCH / "emb" / encoder
    missing = [b for b in df.blind_id if not (emb_dir / f"{b}.npz").exists()]
    if missing:
        raise SystemExit(f"{encoder}: {len(missing)}/{len(df)} slides missing embeddings, refusing to build")

    # Per-slide tables: slide size and mpp (needed for click snapping / um distances without opening SVS).
    sw, sh, smpp = [], [], []
    for svs in df.svs:
        s = openslide.OpenSlide(svs)
        sw.append(s.dimensions[0]); sh.append(s.dimensions[1])
        smpp.append(float(s.properties.get("openslide.mpp-x", 0.5016)))
        s.close()

    # First pass over one slide to learn D, then preallocate the (N,D) float16 matrix.
    D = np.load(emb_dir / f"{df.blind_id[0]}.npz")["feats"].shape[1]
    n_per = [len(np.load(BENCH / "tiles" / f"{b}.npz")["coords"]) for b in df.blind_id]
    N = int(sum(n_per))
    feats = np.empty((N, D), np.float16)
    meta = {k: [] for k in ("bid", "tile", "x", "y", "region", "stain", "donor_hash", "layer")}
    bad_nonfinite = bad_zero = 0

    r = 0
    for i, row in enumerate(df.itertuples()):
        z = np.load(emb_dir / f"{row.blind_id}.npz")
        tc = np.load(BENCH / "tiles" / f"{row.blind_id}.npz")["coords"]
        assert (z["coords"] == tc).all(), f"{row.blind_id}: embedding coords differ from tiles"
        f = z["feats"].astype(np.float32)
        fin = np.isfinite(f).all(1)
        bad_nonfinite += int((~fin).sum())
        f[~fin] = 0
        nrm = np.linalg.norm(f, axis=1, keepdims=True)
        bad_zero += int((nrm[:, 0] == 0).sum())
        f /= np.maximum(nrm, 1e-12)
        n = len(f)
        feats[r:r + n] = f.astype(np.float16)

        L = np.load(BENCH / "tiles" / f"{row.blind_id}_layers.npz")
        names, lab = L["layer_names"].astype(str), L["layer_label"]
        meta["layer"] += [names[k] if k >= 0 else "" for k in lab]
        meta["bid"] += [row.blind_id] * n
        meta["tile"] += list(range(n))
        meta["x"] += tc[:, 0].tolist(); meta["y"] += tc[:, 1].tolist()
        meta["region"] += [row.region_short] * n
        meta["stain"] += [row.stain] * n
        meta["donor_hash"] += [donor_hash(row.donor)] * n
        r += n
    assert r == N

    out = {k: np.asarray(v) for k, v in meta.items()}
    out["tile"] = out["tile"].astype(np.int16)
    out["x"] = out["x"].astype(np.int32); out["y"] = out["y"].astype(np.int32)
    for k in ("bid", "region", "stain", "donor_hash", "layer"):
        out[k] = out[k].astype(str)  # fixed-width unicode, no object arrays (loadable without pickle)
    assert len(set(out["donor_hash"])) == df.donor.nunique(), "donor hash collision"

    path = HERE / f"index_{encoder}.npz"
    tmp = HERE / f".index_{encoder}.tmp.npz"
    # feats first: search.py memory-maps it by locating the stored zip member.
    np.savez(tmp, feats=feats, **out,
             slide_bid=np.array(df.blind_id.tolist(), dtype=str), slide_w=np.array(sw, np.int64),
             slide_h=np.array(sh, np.int64), slide_mpp=np.array(smpp, np.float64),
             slide_svs=np.array(df.svs.tolist(), dtype=str), tile_px=np.int64(TILE_PX), encoder=np.str_(encoder))
    os.replace(tmp, path)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"{encoder}: N={N} D={D} labelled={int((out['layer'] != '').sum())} "
          f"nonfinite={bad_nonfinite} zero_norm={bad_zero} -> {path.name} "
          f"({path.stat().st_size / 2**20:.0f} MiB) in {time.time() - t0:.0f}s, peak RSS {peak:.0f} MiB")
    return path


if __name__ == "__main__":
    for enc in sys.argv[1:] or ["midnight", "dinov2_s"]:
        build(enc)
