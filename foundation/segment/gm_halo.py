"""Does restricting marker burden to (predicted) grey matter improve agreement with HALO?

HALO's numbers are grey-matter only; foundation/scan.py measures all tissue. For every slide with an
out-of-fold grey-matter prediction (segment/pred/<bid>.npy, made by a model that never saw the slide's
donor), recompute the marker burden inside predicted grey matter and compare both versions with HALO
(within-region Spearman, same method as cohort.py, donor bootstrap CI). Same slides for both versions.
Writes segment/gm_halo.md.
"""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
F = ROOT.parent; P = F.parent
slides = pd.read_csv(P / "bench/slides.csv").set_index("blind_id")
C = json.load(open(F / "out/cohort.json"))
FAMS = ["dark_blue", "light_blue", "neutral", "brown"]
MARK = {"AT": ("AT8", "percent AT8 positive area"), "I6": ("6E10", "percent 6e10 positive area")}
RMAP = {"DLPFC": ["DFC"], "MTG": ["MTG"], "HIP-MEC": ["HIP", "MEC"], "V1-V2": ["V1C", "ESOC"]}
REG = list(RMAP)

H = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(str(P / "neurostage/sealed/halo/*_all-values_*.csv"))))
H = H[H["analysis region"] == "Grey matter"]


def burden(bid, stain):
    z = np.load(F / "out/maps" / f"{bid}.npz")
    j = FAMS.index(C["marker_family"][stain][0])
    pf, tf = z["pos_frac"][j].astype(np.float32), z["tis_frac"].astype(np.float32)
    gh, gw = pf.shape
    p = np.load(ROOT / "pred" / f"{bid}.npy").astype(np.float32) / 255
    k = 4                                                      # 64 um cell = 4 px at 16 um/px
    h, w = min(gh, p.shape[0] // k), min(gw, p.shape[1] // k)
    gm = p[:h * k, :w * k].reshape(h, k, w, k).mean((1, 3)) > 0.5
    pf, tf = pf[:h, :w], tf[:h, :w]
    allt = (pf * tf).sum() / max(tf.sum(), 1e-6)
    g = (pf * tf * gm).sum() / max((tf * gm).sum(), 1e-6)
    wm = (pf * tf * ~gm).sum() / max((tf * ~gm).sum(), 1e-6)
    return allt, g, wm, float((tf * gm).sum() / max(tf.sum(), 1e-6))


def wr_spearman(y, x, reg):
    v = [spearmanr(y[reg == R], x[reg == R]).statistic for R in REG if (reg == R).sum() > 5]
    return float(np.mean(v))


def boot(y, x, reg, don, B=500, seed=0):
    rng = np.random.default_rng(seed); ud = np.unique(don); idx = {d: np.nonzero(don == d)[0] for d in ud}; out = []
    for _ in range(B):
        ii = np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])
        out.append(wr_spearman(y[ii], x[ii], reg[ii]))
    return np.percentile(out, [2.5, 97.5])


md = ["# Marker burden inside predicted grey matter vs HALO", "",
      "Grey matter predicted by the U-Net out-of-fold (the model never saw the slide's donor). Scores: within-region Spearman "
      "with HALO grey-matter % positive area, 95% CI by donor bootstrap; same slides in both columns.", "",
      "| marker | slides | all tissue (current) | grey matter only | difference [95% CI] | median burden GM / WM |", "|---|---|---|---|---|---|"]
for st, (name, col) in MARK.items():
    rows = []
    for p in sorted((ROOT / "pred").glob("*.npy")):
        b = p.stem
        if b not in slides.index or slides.loc[b, "stain"] != st:
            continue
        d, R = slides.loc[b, "donor"], slides.loc[b, "region_short"]
        h = H[(H["Donor ID"] == d) & (H["brain region"].isin(RMAP[R]))][col]
        if h.empty or h.isna().all():
            continue
        a, g, w, gfrac = burden(b, st)
        rows.append(dict(bid=b, donor=d, region=R, halo=float(h.mean()), all=a, gm=g, wm=w))
    T = pd.DataFrame(rows)
    y, reg, don = T.halo.values, T.region.values, T.donor.values
    ra, rg = wr_spearman(y, T["all"].values, reg), wr_spearman(y, T.gm.values, reg)
    rng = np.random.default_rng(1); ud = np.unique(don); idx = {d: np.nonzero(don == d)[0] for d in ud}; diffs = []
    for _ in range(500):
        ii = np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])
        diffs.append(wr_spearman(y[ii], T.gm.values[ii], reg[ii]) - wr_spearman(y[ii], T["all"].values[ii], reg[ii]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    ratio = (T.gm / T.wm.clip(lower=1e-6)).median()
    md.append(f"| {name} | {len(T)} | {ra:.3f} | {rg:.3f} | {rg - ra:+.3f} [{lo:+.3f}, {hi:+.3f}] | {ratio:.1f}x |")
(ROOT / "gm_halo.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
