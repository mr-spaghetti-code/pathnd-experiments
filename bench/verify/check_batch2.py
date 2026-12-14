import json, sys, numpy as np, pandas as pd
sys.path.insert(0, "."); import probe
from sklearn.metrics import balanced_accuracy_score as bac, recall_score
TAG = "ca0064fa98"
def load(t, e): return json.load(open(f"results/cache/{t}__{e}__{TAG}.json"))["oof"]
m = pd.read_csv("verify/scan_meta.csv"); print("MPP:", m.mpp.value_counts().to_dict())
s = pd.read_csv("slides.csv").merge(m[["blind_id", "ym"]], on="blind_id").set_index("blind_id")
print("== 1. epoch-directed errors (region4_pooled OOF)")
for e in probe.ALL_ENC:
    o = pd.DataFrame(load("region4_pooled", e)).set_index("blind_id").join(s.ym)
    D = o[o.y == "DLPFC"]; late = D.ym >= "2023-01"
    M = o[o.y == "MTG"]; mlate = M.ym >= "2021-08"
    f = lambda d, c: f"rec {np.mean(d.pred == d.y):.2f} ->{c} {np.mean(d.pred == c):.2f} (n={len(d)})"
    print(f"{e:10s} DLPFC late[2023] {f(D[late],'V1-V2')} | early {f(D[~late],'V1-V2')} || MTG late[2021-08+] {f(M[mlate],'DLPFC')} | early {f(M[~mlate],'DLPFC')}")
print("== 2. batch decodability within DLPFC: early (<2023) vs late (2023) epoch, slide means, donor folds")
S, feats = probe.load_data(probe.ALL_ENC)
S = S.merge(m[["blind_id", "ym"]], on="blind_id"); D = S[S.region_short == "DLPFC"].reset_index(drop=True)
y = np.where(D.ym >= "2023-01", "late", "early"); print("counts", pd.Series(y).value_counts().to_dict(), "donors late", D[y == "late"].donor.nunique())
for e in probe.ALL_ENC:
    X = probe.slide_means(feats[e], D.blind_id)
    oof, *_ = probe.cv_classify(X, y, D.donor.to_numpy(), D.cv_fold.to_numpy())
    print(f"  {e:10s} epoch bacc {bac(y, oof):.3f}")
print("== 3. Braak paired: encoder MAE - training-fold-majority MAE")
T = probe.braak_table(S); yb = T.y.to_numpy(); f = T.cv_fold.to_numpy(); maj = np.zeros_like(yb)
for k in np.unique(f): maj[f == k] = np.bincount(yb[f != k]).argmax()
B = probe.boot_matrix("braak", len(T))
for kind in ("ridge", "logreg"):
    for e in probe.ENCODERS + ["randproj", "colorhist"]:
        o = load("braak", e); assert o["donor"] == list(T.donor)
        d = np.abs(np.array(o[kind]) - yb) - np.abs(maj - yb); bs = [d[r].mean() for r in B]
        print(f"  {kind:6s} {e:10s} {d.mean():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")
print("== 4. layer: per-class recall and paired diffs vs neurofm")
U = probe.layer_units(S); dn = U.donor.to_numpy(); ud = np.unique(dn); pos = {d: np.where(dn == d)[0] for d in ud}
B2 = probe.boot_matrix("layer", len(ud)); o0 = load("layer", "neurofm"); y0 = np.array(o0["y"]); p0 = np.array(o0["pred"])
for e in probe.ALL_ENC:
    o = load("layer", e); yy, pp = np.array(o["y"]), np.array(o["pred"]); assert (yy == y0).all()
    rec = recall_score(yy, pp, average=None)
    vals = [bac(y0[i], p0[i]) - bac(yy[i], pp[i]) for i in (np.concatenate([pos[ud[k]] for k in r]) for r in B2)] if e != "neurofm" else [0]
    print(f"  {e:10s} recall L1..L5-6 {np.round(rec,2)}  neurofm-minus {bac(y0,p0)-bac(yy,pp):+.3f} [{np.percentile(vals,2.5):+.3f}, {np.percentile(vals,97.5):+.3f}]")
