"""Arm C baseline: predict donor Braak / CERAD / Thal-lite from public HALO quantifications.

One row per donor (84). Features: grey-matter %AT8 area, AT8+ cells/area, %6E10 area (and any 6E10
plaque-count columns) for each of the 4 sampled regions, log1p-transformed. Leave-one-donor-out CV
(the task is donor-level, so LOO is a donor split). Models: multinomial logistic regression on the
stage (probabilities, like the navigators) and a majority-class prior. Prints cohort metrics and the
held-out predictions for the 5 pilot donors, side by side with the navigators.
"""
import json, glob
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
don = pd.read_csv(ROOT / "sealed/donors.csv").set_index("donor")
split = json.load(open(ROOT / "sealed/split_v0.json"))
pilot = split["pilot_dev"]

COLS = ["percent AT8 positive area", "number of AT8 positive cells per area",
        "percent 6e10 positive area", "percent 6e10 dense core plaque area",
        "number of 6e10 positive objects per area"]
feats = []
for f in sorted(glob.glob(str(ROOT / "sealed/halo/*_all-values_*.csv"))):
    d = pd.read_csv(f)
    gm = d[d["analysis region"] == "Grey matter"]
    # some tables hold two brain regions (HIP+MEC, V1C+ESOC): one feature block per brain region
    x = gm.groupby(["Donor ID", "brain region"])[COLS].mean().unstack("brain region")
    x.columns = [f"{r}: {c}" for c, r in x.columns]
    feats.append(x)
    # entorhinal subfield (EC) explicitly, for the early Braak stages
    ec = d[d["analysis region"].isin(["EC-R", "EC-L", "TEC-R", "TEC-L"])]
    if not ec.empty:
        e = ec.groupby("Donor ID")[COLS].mean()
        e.columns = [f"EC/TEC: {c}" for c in e.columns]
        feats.append(e)
X = pd.concat(feats, axis=1)
X = X.loc[X.index.intersection(don.index)]
X = np.log1p(X.clip(lower=0))   # missing values imputed inside each CV fold
print('missing cells:', int(X.isna().sum().sum()))
print("donors", len(X), "features", X.shape[1])
print(" ", list(X.columns))


def thal_lite(t):
    return 0 if t == 0 else (1 if t == 1 else 2)


targets = {
    "Braak": don.loc[X.index, "path_braak_neurofibrillary_tangle_stage"].astype(int),
    "CERAD": don.loc[X.index, "path_cerad"].astype(int),
    "Thal-lite": don.loc[X.index, "path_thal"].astype(int).map(thal_lite),
}
rows = {}
for name, y in targets.items():
    classes = sorted(y.unique())
    preds, ptrue, exps = [], [], []
    for i, d in enumerate(X.index):
        tr = X.index != d
        m = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=0.5, max_iter=5000))
        m.fit(X[tr], y[tr])
        p = dict(zip(m.classes_, m.predict_proba(X.loc[[d]])[0]))
        preds.append(max(p, key=p.get)); ptrue.append(p.get(y[d], 0.0)); exps.append(sum(k * v for k, v in p.items()))
    preds = pd.Series(preds, index=X.index); err = (preds - y).abs()
    maj = y.value_counts().idxmax(); err0 = (maj - y).abs()
    print(f"\n{name} (LOO, n={len(y)}): exact={np.mean(err == 0):.2f} within1={np.mean(err <= 1):.2f} "
          f"mean|err|={err.mean():.2f} mean p(true)={np.mean(ptrue):.2f} spearman={spearmanr(preds, y)[0]:.2f}")
    print(f"  majority-class prior ({maj}): exact={np.mean(err0 == 0):.2f} mean|err|={err0.mean():.2f}")
    pe = err.loc[pilot]
    print(f"  on the 5 pilot donors: exact={int((pe == 0).sum())}/5 mean|err|={pe.mean():.2f}")
    rows[name] = pd.DataFrame({"true": y, "halo_pred": preds, "halo_p_true": ptrue}).loc[pilot]

pd.set_option("display.width", 200)
print("\nPilot donors (HALO LOO predictions):")
print(pd.concat(rows, axis=1).reset_index(drop=True).to_string())
