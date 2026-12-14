"""Arm B feasibility check on the 40 pilot slides (5 donors): do frozen NeuroFM tile embeddings
carry the stain-burden signal that staging needs?

Target per slide: the HALO grey-matter measurement for that donor x region (AT slides: %AT8 area;
I6 slides: %6e10 area), log1p. Predictors, each evaluated leave-one-DONOR-out (5 folds):
  - NeuroFM: mean of tile embeddings (1024-d) -> ridge regression
  - NeuroFM top-k: mean of the 5% tiles farthest along the first PC (crude "hot-spot" pooling) -> ridge
  - Colour baseline: per-slide fraction of strongly stained pixels, from the same sampled tiles
Reports Spearman between held-out predictions and HALO. n=20 slides per stain: indicative only.
"""
from pathlib import Path
import numpy as np, pandas as pd, openslide
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parent
man = pd.read_csv(ROOT / "sealed/pilot_manifest.csv")
REG = {"DLPFC": ["DFC"], "HIP-MEC": ["HIP", "MEC"], "MTG": ["MTG"], "V1-V2": ["V1C"]}
TARGET = {"AT": "percent AT8 positive area", "I6": "percent 6e10 positive area"}

halo = []
for f in (ROOT / "sealed/halo").glob("*_all-values_*.csv"):
    d = pd.read_csv(f)
    halo.append(d[d["analysis region"] == "Grey matter"])
halo = pd.concat(halo)


def halo_value(donor, region, stain):
    h = halo[(halo["Donor ID"] == donor) & (halo["brain region"].isin(REG[region]))]
    return h[TARGET[stain]].mean()


def colour_burden(bid, coords, n=256):
    """Fraction of pixels much darker than the slide's tissue median, over n sampled tiles."""
    s = openslide.OpenSlide(str(ROOT / "data/slides" / f"{bid}.svs"))
    vals = []
    for c in coords[:n]:
        a = np.asarray(s.read_region(tuple(int(v) for v in c), 0, (224, 224)).convert("L"), dtype=float)
        vals.append(a)
    a = np.stack(vals)
    return float((a < np.median(a) - 60).mean())


rows = []
for r in man.itertuples():
    f = ROOT / "features/neurofm" / f"{r.blind_id}.npz"
    if not f.exists():
        continue
    z = np.load(f)
    F = z["feats"].astype(np.float32)
    rows.append(dict(bid=r.blind_id, donor=r.donor, region=r.region_short, stain=r.stain,
                     mean=F.mean(0), F=F, coords=z["coords"],
                     y=np.log1p(halo_value(r.donor, r.region_short, r.stain))))
df = pd.DataFrame(rows)
print(f"slides with features: {len(df)}")

for stain, g in df.groupby("stain"):
    g = g.reset_index(drop=True)
    y = g.y.values
    # hot-spot pooling: project tiles on the first PC of all this stain's tiles (unsupervised)
    allF = np.concatenate(g.F.values)
    mu = allF.mean(0)
    pc = np.linalg.svd(allF[::20] - mu, full_matrices=False)[2][0]
    top = np.stack([F[np.argsort((F - mu) @ pc)[-max(1, len(F) // 20):]].mean(0) for F in g.F])
    Xs = {"NeuroFM mean": np.stack(g["mean"].values), "NeuroFM top-5% PC1": top}
    out = {}
    for name, X in Xs.items():
        pred = np.zeros(len(g))
        for d in g.donor.unique():
            te = (g.donor == d).values
            m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(X[~te], y[~te])
            pred[te] = m.predict(X[te])
        out[name] = spearmanr(pred, y)[0]
    # confound control: region identity alone (training-donor mean of y per region)
    pred = np.zeros(len(g))
    for d in g.donor.unique():
        te = (g.donor == d).values
        means = g[~te].groupby("region").y.mean()
        pred[te] = g[te].region.map(means).values
    out["region-only baseline"] = spearmanr(pred, y)[0]
    # within-region: residualise y and predictions on region, then correlate (the part region can't explain)
    X = np.stack(g["mean"].values); predF = np.zeros(len(g))
    for d in g.donor.unique():
        te = (g.donor == d).values
        predF[te] = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(X[~te], y[~te]).predict(X[te])
    rm = lambda v: v - pd.Series(v).groupby(g.region.values).transform("mean").values
    out["NeuroFM mean, within-region"] = spearmanr(rm(predF), rm(y))[0]
    pc1 = np.array([((F - mu) @ pc).mean() for F in g.F])
    out["PC1 mean score (no training)"] = abs(spearmanr(pc1, y)[0])
    cb = np.array([colour_burden(b, c) for b, c in zip(g.bid, g.coords)])
    out["colour baseline (no training)"] = spearmanr(cb, y)[0]
    out["colour baseline, within-region"] = spearmanr(rm(cb), rm(y))[0]
    print(f"\n{stain} (n={len(g)} slides, 5 donors; target log1p HALO {TARGET[stain]}):")
    for k, v in out.items():
        print(f"  {k:32s} spearman = {v:+.2f}")
