"""Shared helpers for the bench upgrade (v3). Never touches probe.py's protocol or cache.

All 84 donors were already used in v1/v2 and in the NeuroStage comparison, so everything here is
development-stage analysis on a fixed 5-fold donor split (slides.csv cv_fold).
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

BENCH = Path(__file__).resolve().parent.parent
NS = BENCH.parent / "neurostage"
# BENCH_TAG: write to results/upgrade/<tag>/ ; BENCH_EXTRA: comma list of extra encoders (emb/<name>/)
OUT = BENCH / "results" / "upgrade" / os.environ.get("BENCH_TAG", "")
OUT.mkdir(parents=True, exist_ok=True)
REGIONS = ["HIP-MEC", "MTG", "DLPFC", "V1-V2"]
ENCODERS = ["neurofm", "phikon_v2", "midnight", "dinov2_l", "dinov2_s"] + \
    [e for e in os.environ.get("BENCH_EXTRA", "").split(",") if e]
BASELINES = ["colorhist", "randproj"]
N_BOOT, SEED = 2000, 0

slides = pd.read_csv(BENCH / "slides.csv")
donors = pd.read_csv(NS / "sealed/donors.csv").set_index("donor")
split = json.load(open(NS / "sealed/split_v0.json"))
SEALED = set(split["sealed"])
FOLD = slides.groupby("donor").cv_fold.first()


def thal_lite(t):
    return 0 if t == 0 else (1 if t == 1 else 2)


TARGETS = {  # name: (stain, label series over donors, max value)
    "braak": ("AT", donors.path_braak_neurofibrillary_tangle_stage.astype(int), 6),
    "cerad": ("I6", donors.path_cerad.astype(int), 3),
    "thal": ("I6", donors.path_thal.astype(int), 5),
    "thal_lite": ("I6", donors.path_thal.astype(int).map(thal_lite), 2),
}


def donor_table(stain):
    """donor -> {region: blind_id} for donors with all 4 regions of this stain."""
    s = slides[slides.stain == stain]
    t = s.pivot_table(index="donor", columns="region_short", values="blind_id", aggfunc="first")
    return t[REGIONS].dropna()


_cache = {}


def tiles(enc, bid):
    k = (enc, bid)
    if k not in _cache:
        _cache[k] = np.load(BENCH / "emb" / enc / f"{bid}.npz")["feats"].astype(np.float32)
    return _cache[k]


def clear_cache():
    _cache.clear()


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    sp = spearmanr(y, p).statistic if (np.ptp(p) > 0 and np.ptp(y) > 0) else np.nan
    return dict(exact=float(np.mean(p == y)), within1=float(np.mean(np.abs(p - y) <= 1)),
                mae=float(np.mean(np.abs(p - y))), spearman=float(sp))


def boot_idx(n, seed=SEED):
    return np.random.default_rng(seed).integers(0, n, size=(N_BOOT, n))


def ci(vals):
    v = np.asarray(vals)[np.isfinite(vals)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def summarise(y, p, B):
    m = metrics(y, p)
    for k in ["mae", "exact", "spearman"]:
        m[k + "_ci"] = ci([metrics(y[i], p[i])[k] for i in B])
    return m


def paired_mae(y, pa, pb, B):
    d = np.abs(pa - y) - np.abs(pb - y)
    return float(d.mean()), ci([d[i].mean() for i in B])
