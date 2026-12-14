"""Unlabelled tile pool for self-supervised continued pretraining (job 1).

For every slide in slides.csv, take the same tissue mask as tiles.py and draw up to 1500 random
256x256 level-0 regions (0.50 um/px) on tissue. Label-free: no donor or pathology field is read.
Output: upgrade/ssl/pool.npz with svs paths, slide index and level-0 top-left coords.
Transductive caveat: these are the same 672 slides the benchmark evaluates on (no labels used).
"""
import sys, numpy as np, pandas as pd, openslide
from multiprocessing import Pool
from pathlib import Path
B = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(B))
from tiles import tissue_mask, candidates, slide_seed  # noqa

PER, REG = 1500, 256


def work(a):
    i, bid, svs = a
    s = openslide.OpenSlide(svs)
    m, lvl, ds = tissue_mask(s)
    c = candidates(s, m, ds, REG)
    rng = np.random.default_rng(slide_seed(bid) + 7)
    idx = rng.choice(len(c), size=min(PER, len(c)), replace=False)
    return i, np.array([c[j] for j in idx], np.int64).reshape(-1, 2)


if __name__ == "__main__":
    df = pd.read_csv(B / "slides.csv").sort_values("blind_id").reset_index(drop=True)
    with Pool(12) as p:
        res = sorted(p.map(work, [(i, b, s) for i, (b, s) in enumerate(zip(df.blind_id, df.svs))]))
    coords = np.concatenate([c for _, c in res]); sl = np.concatenate([np.full(len(c), i) for i, c in res])
    np.savez(Path(__file__).parent / "pool.npz", svs=np.array(list(df.svs), dtype="U200"), slide=sl, coords=coords)
    print("pool", len(coords), "tiles from", len(df), "slides; min/median per slide",
          min(len(c) for _, c in res), int(np.median([len(c) for _, c in res])))
