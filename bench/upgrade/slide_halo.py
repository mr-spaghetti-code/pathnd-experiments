"""Step 2: slide-level HALO regression (higher-n task: 336 slides per stain, 84 donors).

Target per slide: the public HALO grey-matter quantification of that slide's region and stain
(log1p). Region map: DLPFC->DFC, MTG->MTG, HIP-MEC->mean(HIP, MEC), V1-V2->mean(V1C, ESOC).
  AT : %AT8 area, AT8+ cells per area
  I6 : %6E10 area, 6E10+ objects per area, %6E10 dense-core plaque area
Features: mean of 256 tile embeddings + region one-hot. Multi-output Ridge, StandardScaler,
alpha by inner GroupKFold(3) by donor; outer folds = cv_fold.
Score: Spearman between prediction and truth WITHIN each region (so scan-batch differences between
regions cannot drive it), averaged over the 4 regions; donor-bootstrap CI; paired vs randproj.
"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *  # noqa

COLS = {"AT": ["percent AT8 positive area", "number of AT8 positive cells per area"],
        "I6": ["percent 6e10 positive area", "number of 6e10 positive objects per area",
               "percent 6e10 dense core plaque area"]}
RMAP = {"DLPFC": ["DFC"], "MTG": ["MTG"], "HIP-MEC": ["HIP", "MEC"], "V1-V2": ["V1C", "ESOC"]}
ALPHAS = [10.0 ** a for a in range(-1, 8)]


def halo_long():
    import glob
    out = []
    for f in sorted(glob.glob(str(NS / "sealed/halo/*_all-values_*.csv"))):
        d = pd.read_csv(f); out.append(d[d["analysis region"] == "Grey matter"])
    return pd.concat(out)


def targets(stain, H):
    s = slides[slides.stain == stain].copy()
    rows = []
    for _, r in s.iterrows():
        h = H[(H["Donor ID"] == r.donor) & (H["brain region"].isin(RMAP[r.region_short]))]
        rows.append(np.log1p(h[COLS[stain]].clip(lower=0)).mean().values if len(h) else [np.nan] * len(COLS[stain]))
    Y = np.array(rows, float)
    ok = np.isfinite(Y).all(1)
    return s[ok].reset_index(drop=True), Y[ok]


def within_region_spearman(y, p, reg, idx=None):
    if idx is None:
        idx = np.arange(len(y))
    vals = []
    for R in REGIONS:
        i = idx[reg[idx] == R]
        if len(np.unique(i)) > 3:
            vals.append(spearmanr(y[i], p[i]).statistic)
    return float(np.nanmean(vals))


def main():
    H = halo_long(); res = {}
    for stain in ["AT", "I6"]:
        S, Y = targets(stain, H)
        reg = S.region_short.values; dn = S.donor.values; folds = S.cv_fold.values
        oh = pd.get_dummies(S.region_short)[REGIONS].values.astype(float)
        ud = np.unique(dn); pos = {d: np.where(dn == d)[0] for d in ud}
        B = [np.concatenate([pos[ud[j]] for j in row]) for row in boot_idx(len(ud))]
        preds = {}
        for enc in ENCODERS + BASELINES:
            X = np.hstack([np.stack([tiles(enc, b).mean(0) for b in S.blind_id]), oh])
            P = np.zeros_like(Y)
            for f in np.unique(folds):
                tr, te = folds != f, folds == f
                g = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": ALPHAS},
                                 cv=GroupKFold(3), scoring="r2", n_jobs=8)
                g.fit(X[tr], Y[tr], groups=dn[tr]); P[te] = g.predict(X[te])
            preds[enc] = P; clear_cache(); print(stain, enc, flush=True)
        np.savez(OUT / f"slide_halo_preds_{stain}.npz", Y=Y, blind_id=np.array(list(S.blind_id), dtype="U32"), region=np.array(list(reg), dtype="U32"),
                 donor=np.array(list(dn), dtype="U32"), **{f"P_{e}": P for e, P in preds.items()})
        out = {}
        for c, col in enumerate(COLS[stain]):
            out[col] = {}
            for enc, P in preds.items():
                y, p = Y[:, c], P[:, c]
                pt = within_region_spearman(y, p, reg)
                bs = [within_region_spearman(y, p, reg, i) for i in B]
                e = dict(rho=pt, ci=ci(bs), per_region={R: float(spearmanr(y[reg == R], p[reg == R]).statistic) for R in REGIONS})
                if enc != "randproj":
                    yr = preds["randproj"][:, c]
                    dd = [within_region_spearman(y, p, reg, i) - within_region_spearman(y, yr, reg, i) for i in B]
                    e["vs_randproj"] = [pt - within_region_spearman(y, yr, reg), ci(dd)]
                out[col][enc] = e
        res[stain] = dict(n_slides=len(S), n_donors=len(ud), targets=out)
    json.dump(res, open(OUT / "slide_halo.json", "w"), indent=1)
    L = ["# Bench upgrade, step 2: slide-level HALO regression\n",
         "Within-region Spearman (mean over 4 regions) between predicted and HALO-measured quantity; "
         "95% donor-bootstrap CI; paired difference vs randproj.\n"]
    for stain, r in res.items():
        L.append(f"\n## {stain} ({r['n_slides']} slides, {r['n_donors']} donors)\n")
        cols = list(r["targets"])
        L.append("| encoder | " + " | ".join(cols) + " |"); L.append("|---" * (len(cols) + 1) + "|")
        for enc in ENCODERS + BASELINES:
            cells = []
            for col in cols:
                e = r["targets"][col][enc]
                s = f"{e['rho']:.3f} [{e['ci'][0]:.2f}, {e['ci'][1]:.2f}]"
                if "vs_randproj" in e:
                    v = e["vs_randproj"]; s += f"; Δrp {v[0]:+.3f} [{v[1][0]:+.2f}, {v[1][1]:+.2f}]"
                cells.append(s)
            L.append(f"| {enc} | " + " | ".join(cells) + " |")
    open(OUT / "slide_halo.md", "w").write("\n".join(L))


if __name__ == "__main__":
    main()
