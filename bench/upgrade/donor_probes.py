"""Step 1 of the bench upgrade: donor-level ridge probes for Braak (AT), CERAD, Thal, Thal-lite (I6).

Features (one row per donor, stain-specific, 4 regions concatenated):
  encoder / baseline : mean of the first k of 256 stored tile embeddings per slide (k in 32,64,128,256;
                       tiles are stored in random sample order, so the first k is a random subset)
  scan_date          : Aperio scan date (days) of the 4 slides  -> batch-confound control
  halo_true          : public HALO quantifications of the same stain (log1p), 4 regions (+EC/TEC)
                       -> "expert lab measurement" reference, under the same folds
  majority           : training-fold mode
Model: StandardScaler + Ridge, alpha by inner KFold(3) over donors (neg MAE of rounded/clipped
prediction), outer folds = slides.csv cv_fold. Output: results/upgrade/donor_probes.{json,md} + OOF.
"""
import glob, json, sys
from datetime import datetime
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *  # noqa

ALPHAS = [10.0 ** a for a in range(-1, 8)]
KS = [32, 64, 128, 256]


def ridge_oof(X, y, folds, ymax):
    rnd = lambda p: np.clip(np.rint(p), 0, ymax)
    scorer = make_scorer(lambda yt, yp: -np.mean(np.abs(rnd(yp) - yt)))
    oof = np.zeros(len(y)); alphas = []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        pipe = make_pipeline(SimpleImputer(), StandardScaler(), Ridge())
        g = GridSearchCV(pipe, {"ridge__alpha": ALPHAS}, scoring=scorer,
                         cv=KFold(3, shuffle=True, random_state=SEED), n_jobs=8)
        g.fit(X[tr], y[tr]); oof[te] = g.predict(X[te]); alphas.append(g.best_params_["ridge__alpha"])
    return rnd(oof), oof, alphas


def majority_oof(y, folds):
    oof = np.zeros(len(y))
    for f in np.unique(folds):
        v, c = np.unique(y[folds != f], return_counts=True); oof[folds == f] = v[np.argmax(c)]
    return oof


def scan_dates():
    import openslide
    p = BENCH / "results/upgrade/scan_dates.csv"
    if p.exists():
        return pd.read_csv(p).set_index("blind_id").days
    rows = []
    for _, r in slides.iterrows():
        d = openslide.OpenSlide(r.svs).properties.get("aperio.Date", "")
        rows.append((r.blind_id, (datetime.strptime(d, "%m/%d/%y") - datetime(2020, 1, 1)).days if d else np.nan))
    s = pd.DataFrame(rows, columns=["blind_id", "days"]); s.to_csv(p, index=False)
    return s.set_index("blind_id").days


def halo_features(stain):
    cols = (["percent AT8 positive area", "number of AT8 positive cells per area"] if stain == "AT" else
            ["percent 6e10 positive area", "percent 6e10 dense core plaque area",
             "number of 6e10 positive objects per area"])
    feats = []
    for f in sorted(glob.glob(str(NS / "sealed/halo/*_all-values_*.csv"))):
        d = pd.read_csv(f)
        gm = d[d["analysis region"] == "Grey matter"]
        x = gm.groupby(["Donor ID", "brain region"])[cols].mean().unstack("brain region")
        x.columns = [f"{r}:{c}" for c, r in x.columns]; feats.append(x)
        ec = d[d["analysis region"].isin(["EC-R", "EC-L", "TEC-R", "TEC-L"])]
        if not ec.empty:
            e = ec.groupby("Donor ID")[cols].mean(); e.columns = [f"EC:{c}" for c in e.columns]; feats.append(e)
    return np.log1p(pd.concat(feats, axis=1).clip(lower=0))


def main():
    sd = scan_dates()
    res, oofs = {}, {}
    for tname, (stain, lab, ymax) in TARGETS.items():
        T = donor_table(stain)
        dn = T.index.values; y = lab.loc[dn].values.astype(float); folds = FOLD.loc[dn].values
        B_all = boot_idx(len(dn)); seal = np.array([d in SEALED for d in dn])
        B_seal = boot_idx(seal.sum())
        preds = {"majority": majority_oof(y, folds)}
        info = {}
        X = np.stack([[sd.loc[T.loc[d, r]] for r in REGIONS] for d in dn]).astype(float)
        preds["scan_date"], _, info["scan_date"] = ridge_oof(X, y, folds, ymax)
        H = halo_features(stain).reindex(dn).values
        preds["halo_true"], _, info["halo_true"] = ridge_oof(H, y, folds, ymax)
        for enc in ENCODERS + BASELINES:
            for k in KS:
                X = np.stack([np.concatenate([tiles(enc, T.loc[d, r])[:k].mean(0) for r in REGIONS]) for d in dn])
                name = f"{enc}@{k}"
                preds[name], _, info[name] = ridge_oof(X, y, folds, ymax)
            clear_cache()
            print(tname, enc, "done", flush=True)
        out = {}
        for m, p in preds.items():
            out[m] = dict(all=summarise(y, p, B_all), sealed=summarise(y[seal], p[seal], B_seal),
                          alphas=info.get(m))
            if m not in ("majority",):
                out[m]["vs_majority"] = paired_mae(y, p, preds["majority"], B_all)
            enc = m.split("@")[0]
            if "@" in m:
                k = m.split("@")[1]
                out[m]["vs_randproj"] = paired_mae(y, p, preds[f"randproj@{k}"], B_all)
                out[m]["vs_scan_date"] = paired_mae(y, p, preds["scan_date"], B_all)
                out[m]["vs_halo_true"] = paired_mae(y, p, preds["halo_true"], B_all)
        res[tname] = dict(n=len(dn), n_sealed=int(seal.sum()), methods=out)
        oofs[tname] = dict(donors=list(dn), y=y.tolist(), preds={m: p.tolist() for m, p in preds.items()})
    json.dump(res, open(OUT / "donor_probes.json", "w"), indent=1)
    json.dump(oofs, open(OUT / "donor_probes_oof.json", "w"))
    write_md(res)


def f(m, k):
    return f"{m[k]:.2f} [{m[k+'_ci'][0]:.2f}, {m[k+'_ci'][1]:.2f}]"


def d(t):
    return f"{t[0]:+.2f} [{t[1][0]:+.2f}, {t[1][1]:+.2f}]"


def write_md(res):
    L = ["# Bench upgrade, step 1: donor-level ridge probes (all 84 donors are development data)\n",
         "Pooled out-of-fold over the bench's 5 donor folds; 95% donor-bootstrap CIs (2000). "
         "Paired MAE differences: negative = row better. `@k` = mean of k random tiles per slide.\n"]
    for t, r in res.items():
        L.append(f"\n## {t}  (n = {r['n']} donors; sealed subset n = {r['n_sealed']})\n")
        L.append("| method | MAE | exact | Spearman | sealed MAE | vs majority | vs randproj | vs scan date | vs HALO-true |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for m, x in r["methods"].items():
            if "@" in m and not m.endswith("@256"):
                continue
            L.append(f"| {m} | {f(x['all'],'mae')} | {x['all']['exact']:.2f} | {x['all']['spearman']:.2f} | "
                     f"{x['sealed']['mae']:.2f} | {d(x['vs_majority']) if 'vs_majority' in x else ''} | "
                     f"{d(x['vs_randproj']) if 'vs_randproj' in x else ''} | {d(x['vs_scan_date']) if 'vs_scan_date' in x else ''} | "
                     f"{d(x['vs_halo_true']) if 'vs_halo_true' in x else ''} |")
        L.append("\nTile-count curve (MAE, all donors): " + "; ".join(
            enc + " " + "/".join(f"{r['methods'][f'{enc}@{k}']['all']['mae']:.2f}" for k in KS)
            for enc in ENCODERS + BASELINES) + "  (k = 32/64/128/256)\n")
    open(OUT / "donor_probes.md", "w").write("\n".join(L))


if __name__ == "__main__":
    main()
