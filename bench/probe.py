"""Frozen-embedding probe benchmark with donor-held-out evaluation.

Usage:  .venv/bin/python probe.py [--tasks a,b,...] [--encoders e1,e2] [--time_one]
CPU only (no GPU lock needed). Per-(task, encoder) out-of-fold predictions are cached in
results/cache/ so a rerun resumes; delete the cache to recompute. All fixed choices are
written to config.json["probe"].

Protocol
* Outer split: slides.csv cv_fold (donor-consistent), identical for every encoder.
* Model: Pipeline(StandardScaler, LogisticRegression(max_iter=5000)) fitted on the training
  fold only; C chosen by GridSearchCV with an inner donor-grouped 3-fold CV.
* Metric: mean over outer folds AND pooled out-of-fold value; 95% CI from 1000 donor
  bootstrap resamples (donors drawn with replacement, all their units kept with multiplicity)
  on the pooled out-of-fold predictions. The resample index matrix is fixed per task and
  shared by all encoders.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import hashlib
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, make_scorer
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(RES, "cache")

ENCODERS = ["neurofm", "phikon_v2", "midnight", "dinov2_l", "dinov2_s"]
BASELINES = ["colorhist", "randproj"]
ALL_ENC = ENCODERS + BASELINES
REGIONS4 = ["HIP-MEC", "MTG", "DLPFC", "V1-V2"]
REGIONS3 = ["MTG", "DLPFC", "V1-V2"]

P = dict(
    seed=0,
    n_boot=1000,
    ci=[2.5, 97.5],
    inner_folds=3,
    inner_cv_classification="GroupKFold(3) grouped by donor on the training fold",
    inner_cv_braak="KFold(3, shuffle=True, random_state=seed) over donors (one row per donor)",
    logreg=dict(max_iter=5000, solver="lbfgs (multinomial)", penalty="l2"),
    C_grid=[float(c) for c in np.logspace(-5, 1, 7)],
    ridge_alpha_grid=[float(a) for a in np.logspace(-1, 6, 8)],
    class_weight_classification="balanced (region, stain, layer, tile-region; metric is balanced accuracy)",
    class_weight_braak="none",
    inner_scoring_classification="balanced_accuracy",
    inner_scoring_braak="neg MAE of rounded/clipped (ridge) or predicted class (logreg)",
    standardise="StandardScaler inside the Pipeline, fitted on the (inner) training split only",
    pooling="slide feature = mean of the 256 tile embeddings (float16 cast to float32 first)",
    layer=dict(slides="aligned DLPFC and MTG slides only (V1-V2 have no layer polygons; HIP-MEC has subfields)",
               tile_label="tiles/<id>_layers.npz layer_label >= 0", max_tiles_per_slide=48,
               subsample="rng=default_rng(seed + int(md5(blind_id)[:8],16)), without replacement, same tiles for all encoders"),
    tile_region=dict(train_tiles_per_slide=32, subsample="as layer, from the 256 slide tiles (training slides only used)",
                     test="all 256 tiles of each held-out slide; tile-level balanced accuracy over all test tiles",
                     slide_aggregation="mean of tile predict_proba over all 256 tiles -> argmax (same tiles as mean-pooling)",
                     control="slide-level probe on the mean of the same 32 subsampled tiles"),
    braak=dict(stain="AT", region_order=REGIONS4, feature="concat of the 4 region mean embeddings",
               missing_region="donor skipped", label="path_braak_neurofibrillary_tangle_stage (0..6)",
               ridge_post="round then clip to 0..6", majority="training-fold mode (ties -> lowest stage)",
               median="training-fold median rounded (extra baseline)",
               spearman_headline="pooled OOF; bootstrap uses nan-aware percentiles, valid resample count reported"),
    ranking=dict(primary_tasks=["region4_pooled", "layer", "braak (one entry; ridge-negMAE and logreg-negMAE variants both reported)"],
                 saturated_rule="stain added only if (max - min) over the 5 encoders >= 0.02",
                 tau="Kendall tau-b between per-task rankings over all tasks (region4, region3, layer, tile_region_tile, braak ridge, braak logreg), 5 encoders and 5 + 2 baselines",
                 method="average rank across primary tasks (1 = best)"),
    excluded_encoders="resnet50_imagenet (only 7 slides embedded)",
    n_jobs=8,
    blas_threads=2,
)
SEED = P["seed"]


def sub_rng(bid):
    return np.random.default_rng(SEED + int(hashlib.md5(bid.encode()).hexdigest()[:8], 16))


def task_seed(task):
    return SEED + int(hashlib.md5(task.encode()).hexdigest()[:8], 16)


# ------------------------------------------------------------------ data
def load_data(encoders):
    s = pd.read_csv(os.path.join(ROOT, "slides.csv"))
    keep = []
    for bid in s.blind_id:
        ok = os.path.exists(os.path.join(ROOT, "tiles", f"{bid}.npz"))
        ok &= all(os.path.exists(os.path.join(ROOT, "emb", e, f"{bid}.npz")) for e in ALL_ENC)
        keep.append(ok)
    s = s[np.array(keep)].sort_values("blind_id").reset_index(drop=True)
    # fold consistency per donor
    assert (s.groupby("donor").cv_fold.nunique() == 1).all(), "cv_fold not donor-consistent"
    coords = {b: np.load(os.path.join(ROOT, "tiles", f"{b}.npz"))["coords"] for b in s.blind_id}
    feats = {}
    for e in encoders:
        d = {}
        for b in s.blind_id:
            z = np.load(os.path.join(ROOT, "emb", e, f"{b}.npz"))
            assert np.array_equal(z["coords"], coords[b]), f"coords mismatch {e} {b}"
            d[b] = z["feats"]
        feats[e] = d
    return s, feats


def slide_means(feats_e, bids):
    return np.stack([feats_e[b].astype(np.float32).mean(0) for b in bids])


# ------------------------------------------------------------------ fitting
def logreg_pipe(cw):
    return Pipeline([("sc", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=P["logreg"]["max_iter"], class_weight=cw))])


def cv_classify(X, y, groups, folds, cw="balanced", proba=False):
    """Outer loop over cv_fold; returns OOF predictions (and probabilities), chosen C per fold."""
    classes = np.unique(y)
    oof = np.empty(len(y), dtype=y.dtype)
    pr = np.zeros((len(y), len(classes)), np.float32) if proba else None
    chosen, nonconv = [], 0
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        inner = list(GroupKFold(P["inner_folds"]).split(X[tr], y[tr], groups[tr]))
        gs = GridSearchCV(logreg_pipe(cw), {"lr__C": P["C_grid"]}, scoring="balanced_accuracy",
                          cv=inner, n_jobs=P["n_jobs"], refit=True)
        gs.fit(X[tr], y[tr])
        oof[te] = gs.predict(X[te])
        if proba:
            p = gs.predict_proba(X[te])
            for j, c in enumerate(gs.classes_):
                pr[te, np.searchsorted(classes, c)] = p[:, j]
        chosen.append(float(gs.best_params_["lr__C"]))
        nonconv += int(np.max(gs.best_estimator_["lr"].n_iter_) >= P["logreg"]["max_iter"])
    return oof, pr, classes, chosen, nonconv


# ------------------------------------------------------------------ metrics / bootstrap
def boot_matrix(task, n_donors):
    rng = np.random.default_rng(task_seed(task))
    return rng.integers(0, n_donors, size=(P["n_boot"], n_donors))


def bootstrap(task, unit_donor, fn):
    """fn(idx) -> metric on units idx. Returns (lo, hi, n_valid)."""
    donors = np.unique(unit_donor)
    pos = {d: np.where(unit_donor == d)[0] for d in donors}
    B = boot_matrix(task, len(donors))
    vals = np.empty(len(B))
    for i, row in enumerate(B):
        idx = np.concatenate([pos[donors[k]] for k in row])
        vals[i] = fn(idx)
    ok = np.isfinite(vals)
    lo, hi = np.percentile(vals[ok], P["ci"]) if ok.any() else (np.nan, np.nan)
    return float(lo), float(hi), int(ok.sum())


def bacc(y, p):
    return float(balanced_accuracy_score(y, p))


def summarise_clf(task, y, oof, unit_donor, folds):
    fm = [bacc(y[folds == f], oof[folds == f]) for f in np.unique(folds)]
    lo, hi, nv = bootstrap(task, unit_donor, lambda i: bacc(y[i], oof[i]))
    return dict(metric="balanced_accuracy", fold_mean=float(np.mean(fm)), fold_values=fm,
                pooled=bacc(y, oof), ci_lo=lo, ci_hi=hi, n_boot_valid=nv)


def braak_metrics(y, p):
    p = np.asarray(p)
    sp = spearmanr(y, p).statistic if (np.ptp(p) > 0 and np.ptp(y) > 0) else np.nan
    return dict(exact=float(np.mean(p == y)), within1=float(np.mean(np.abs(p - y) <= 1)),
                mae=float(np.mean(np.abs(p - y))), spearman=float(sp))


def summarise_braak(task, y, pred, donors, folds):
    """All Braak models share the resample matrix of task 'braak' (paired comparisons)."""
    keys = ["exact", "within1", "mae", "spearman"]
    fold_m = [braak_metrics(y[folds == f], pred[folds == f]) for f in np.unique(folds)]
    pooled = braak_metrics(y, pred)
    ud = np.unique(donors)
    pos = {d: np.where(donors == d)[0] for d in ud}
    B = boot_matrix("braak", len(ud))
    vals = np.array([[braak_metrics(y[i], pred[i])[k] for k in keys]
                     for i in (np.concatenate([pos[ud[j]] for j in row]) for row in B)])
    out = {}
    for c, k in enumerate(keys):
        v = vals[:, c][np.isfinite(vals[:, c])]
        lo, hi = np.percentile(v, P["ci"]) if len(v) else (np.nan, np.nan)
        fv = [m[k] for m in fold_m]
        out[k] = dict(fold_mean=float(np.nanmean(fv)), n_folds_defined=int(np.sum(np.isfinite(fv))),
                      pooled=pooled[k], ci_lo=float(lo), ci_hi=float(hi), n_boot_valid=int(len(v)))
    return out


# ------------------------------------------------------------------ cache
CACHE_TAG = ""  # set in main(): md5 of sorted blind_ids + protocol dict


def cached(task, enc, compute):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{task}__{enc}__{CACHE_TAG}.json")
    if os.path.exists(path):
        return json.load(open(path))
    t = time.time()
    r = compute()
    r["seconds"] = round(time.time() - t, 1)
    json.dump(r, open(path, "w"))
    print(f"  {task:22s} {enc:10s} {r['seconds']:7.1f}s  {headline(r)}", flush=True)
    return r


def headline(r):
    if "summary" in r and "pooled" in r["summary"]:
        s = r["summary"]
        return f"fold-mean {s['fold_mean']:.3f} pooled {s['pooled']:.3f} [{s['ci_lo']:.3f},{s['ci_hi']:.3f}]"
    if "summary" in r:
        s = r["summary"]
        return f"exact {s['exact']['pooled']:.3f} mae {s['mae']['pooled']:.3f} rho {s['spearman']['pooled']:.3f}"
    return ""


# ------------------------------------------------------------------ tasks
def task_slide(task, s, feats, enc, mask, label_col, classes):
    sub = s[mask].reset_index(drop=True)
    sub = sub[sub[label_col].isin(classes)].reset_index(drop=True)

    def compute():
        X = slide_means(feats[enc], sub.blind_id)
        y = sub[label_col].to_numpy().astype(str)
        g, f = sub.donor.to_numpy(), sub.cv_fold.to_numpy()
        oof, _, _, C, nc = cv_classify(X, y, g, f)
        return dict(task=task, encoder=enc, n_units=len(sub), n_donors=int(sub.donor.nunique()),
                    classes=list(classes), chosen_C=C, nonconverged_refits=nc,
                    summary=summarise_clf(task, y, oof, g, f),
                    oof=dict(blind_id=list(sub.blind_id), y=list(y), pred=list(map(str, oof))))
    return cached(task, enc, compute)


def layer_units(s):
    rows = []
    for r in s.itertuples():
        if r.region_short not in ("DLPFC", "MTG"):
            continue
        z = np.load(os.path.join(ROOT, "tiles", f"{r.blind_id}_layers.npz"))
        if not bool(z["aligned"]):
            continue
        lab = z["layer_label"].astype(int)
        idx = np.where(lab >= 0)[0]
        if len(idx) == 0:
            continue
        k = min(P["layer"]["max_tiles_per_slide"], len(idx))
        idx = np.sort(sub_rng(r.blind_id).choice(idx, k, replace=False))
        for i in idx:
            rows.append((r.blind_id, r.donor, r.cv_fold, r.stain, int(i), int(lab[i])))
    return pd.DataFrame(rows, columns=["blind_id", "donor", "cv_fold", "stain", "tile", "label"])


def task_layer(s, feats, enc, U):
    def compute():
        X = np.stack([feats[enc][b][t].astype(np.float32) for b, t in zip(U.blind_id, U.tile)])
        y = U.label.to_numpy()
        g, f = U.donor.to_numpy(), U.cv_fold.to_numpy()
        oof, _, _, C, nc = cv_classify(X, y, g, f)
        return dict(task="layer", encoder=enc, n_units=len(U), n_slides=int(U.blind_id.nunique()),
                    n_donors=int(U.donor.nunique()), class_counts=np.bincount(y, minlength=5).tolist(),
                    chosen_C=C, nonconverged_refits=nc, summary=summarise_clf("layer", y, oof, g, f),
                    oof=dict(y=y.tolist(), pred=oof.tolist()))
    return cached("layer", enc, compute)


def tile_region_units(s):
    rows = []
    for r in s.itertuples():
        idx = np.sort(sub_rng(r.blind_id + ":tile_region").choice(256, P["tile_region"]["train_tiles_per_slide"], replace=False))
        for i in idx:
            rows.append((r.blind_id, r.donor, r.cv_fold, r.region_short, int(i)))
    return pd.DataFrame(rows, columns=["blind_id", "donor", "cv_fold", "region", "tile"])


def task_tile_region(s, feats, enc, U):
    """Train tile-level LR on 32 tiles/slide (training fold); test on ALL 256 tiles of each held-out
    slide. Slide prediction = argmax of mean tile probability (same 256 tiles as mean-pooling).
    Also a slide-level probe on the mean of the same 32 subsampled tiles (tile-budget control)."""
    def compute():
        X = np.stack([feats[enc][b][t].astype(np.float32) for b, t in zip(U.blind_id, U.tile)])
        y = U.region.to_numpy().astype(str)
        g, f = U.donor.to_numpy(), U.cv_fold.to_numpy()
        classes = np.array(sorted(REGIONS4))
        ss = s.set_index("blind_id")
        bids = ss.index.to_numpy()
        tile_pred, tile_true, tile_donor, tile_fold = [], [], [], []
        slide_pred = pd.Series(index=bids, dtype=object)
        C, nc = [], 0
        for k in np.unique(f):
            tr = f != k
            inner = list(GroupKFold(P["inner_folds"]).split(X[tr], y[tr], g[tr]))
            gs = GridSearchCV(logreg_pipe("balanced"), {"lr__C": P["C_grid"]}, scoring="balanced_accuracy",
                              cv=inner, n_jobs=P["n_jobs"]).fit(X[tr], y[tr])
            C.append(float(gs.best_params_["lr__C"]))
            nc += int(np.max(gs.best_estimator_["lr"].n_iter_) >= P["logreg"]["max_iter"])
            assert list(gs.classes_) == list(classes)
            for b in bids[(ss.cv_fold == k).to_numpy()]:
                pr = gs.predict_proba(feats[enc][b].astype(np.float32))
                lab = ss.loc[b, "region_short"]
                tile_pred += list(classes[pr.argmax(1)]); tile_true += [lab] * len(pr)
                tile_donor += [ss.loc[b, "donor"]] * len(pr); tile_fold += [k] * len(pr)
                slide_pred[b] = classes[pr.mean(0).argmax()]
        tp, tt, td, tf = map(np.array, (tile_pred, tile_true, tile_donor, tile_fold))
        tile_sum = summarise_clf("tile_region_tile", tt, tp, td, tf)
        sy = ss.region_short.to_numpy().astype(str)
        slide_sum = summarise_clf("region4_pooled", sy, slide_pred.to_numpy().astype(str),
                                  ss.donor.to_numpy(), ss.cv_fold.to_numpy())
        # tile-budget control: slide probe on mean of the same 32 tiles
        Xm = pd.DataFrame(X).groupby(U.blind_id.to_numpy()).mean().loc[bids].to_numpy()
        oof32, _, _, C32, nc32 = cv_classify(Xm, sy, ss.donor.to_numpy(), ss.cv_fold.to_numpy())
        mean32_sum = summarise_clf("region4_pooled", sy, oof32, ss.donor.to_numpy(), ss.cv_fold.to_numpy())
        return dict(task="tile_region", encoder=enc, n_units=int(len(tp)), n_train_tiles=len(U),
                    n_slides=len(bids), n_donors=int(ss.donor.nunique()), chosen_C=C, nonconverged_refits=nc + nc32,
                    summary=tile_sum, slide_agg_summary=slide_sum, mean32_summary=mean32_sum)
    return cached("tile_region", enc, compute)


def braak_table(s):
    d = pd.read_csv(json.load(open(os.path.join(ROOT, "config.json")))["donors_csv"]).set_index("donor")
    at = s[s.stain == "AT"]
    rows = []
    for donor, g in at.groupby("donor"):
        if set(g.region_short) != set(REGIONS4) or len(g) != 4:
            continue
        lab = d.loc[donor, "path_braak_neurofibrillary_tangle_stage"] if donor in d.index else np.nan
        if pd.isna(lab):
            continue
        bmap = dict(zip(g.region_short, g.blind_id))
        rows.append(dict(donor=donor, cv_fold=int(g.cv_fold.iloc[0]), y=int(lab), **{r: bmap[r] for r in REGIONS4}))
    return pd.DataFrame(rows).sort_values("donor").reset_index(drop=True)


def mae_scorer_class():
    return make_scorer(lambda y, p: -np.mean(np.abs(np.asarray(p) - np.asarray(y))))


def ridge_round(p):
    return np.clip(np.rint(p), 0, 6).astype(int)


def task_braak(feats, enc, T):
    def compute():
        X = np.concatenate([slide_means(feats[enc], T[r]) for r in REGIONS4], axis=1)
        y = T.y.to_numpy()
        f = T.cv_fold.to_numpy()
        pl, prr = np.zeros_like(y), np.zeros_like(y)
        Cs, As, nc = [], [], 0
        for k in np.unique(f):
            tr, te = f != k, f == k
            inner = list(KFold(P["inner_folds"], shuffle=True, random_state=SEED).split(X[tr]))
            gs = GridSearchCV(logreg_pipe(None), {"lr__C": P["C_grid"]}, scoring=mae_scorer_class(),
                              cv=inner, n_jobs=P["n_jobs"]).fit(X[tr], y[tr])
            pl[te] = gs.predict(X[te])
            Cs.append(float(gs.best_params_["lr__C"]))
            nc += int(np.max(gs.best_estimator_["lr"].n_iter_) >= P["logreg"]["max_iter"])
            rp = Pipeline([("sc", StandardScaler()), ("rg", Ridge())])
            gr = GridSearchCV(rp, {"rg__alpha": P["ridge_alpha_grid"]},
                              scoring=make_scorer(lambda yt, pp: -np.mean(np.abs(ridge_round(pp) - yt))),
                              cv=inner, n_jobs=P["n_jobs"]).fit(X[tr], y[tr])
            prr[te] = ridge_round(gr.predict(X[te]))
            As.append(float(gr.best_params_["rg__alpha"]))
        donors = T.donor.to_numpy()
        return dict(task="braak", encoder=enc, n_donors=len(T), dim=int(X.shape[1]), chosen_C=Cs, chosen_alpha=As,
                    nonconverged_refits=nc,
                    summary_logreg=summarise_braak("braak_lr", y, pl, donors, f),
                    summary_ridge=summarise_braak("braak_ridge", y, prr, donors, f),
                    oof=dict(donor=list(donors), y=y.tolist(), logreg=pl.tolist(), ridge=prr.tolist()))
    r = cached("braak", enc, compute)
    return r


def braak_baselines(T):
    y, f, donors = T.y.to_numpy(), T.cv_fold.to_numpy(), T.donor.to_numpy()
    maj, med = np.zeros_like(y), np.zeros_like(y)
    for k in np.unique(f):
        tr, te = f != k, f == k
        maj[te] = np.bincount(y[tr]).argmax()
        med[te] = int(np.rint(np.median(y[tr])))
    out = dict(majority=summarise_braak("braak_lr", y, maj, donors, f),
               median=summarise_braak("braak_lr", y, med, donors, f))
    for k in out:  # constant within each fold: rank correlation is not meaningful
        out[k]["spearman"] = dict(pooled=None, note="n/a: constant predictor within each fold")
    # oracle fixed constants chosen on ALL labels (optimistic reference, not a valid model)
    out["oracle_constant"] = {
        f"c={c}": dict(exact=float(np.mean(y == c)), within1=float(np.mean(np.abs(y - c) <= 1)),
                       mae=float(np.mean(np.abs(y - c)))) for c in range(7)}
    return out


# ------------------------------------------------------------------ ranking
def rank_and_tau(score_by_task, encs):
    tasks = list(score_by_task)
    R = {}
    for t in tasks:
        v = np.array([score_by_task[t][e] for e in encs])
        R[t] = rankdata(-v, method="average")  # 1 = best
    mean_rank = {e: float(np.mean([R[t][i] for t in tasks])) for i, e in enumerate(encs)}
    taus = {}
    for i, a in enumerate(tasks):
        for b in tasks[i + 1:]:
            tau = kendalltau(R[a], R[b]).statistic  # tau-b
            taus[f"{a} vs {b}"] = None if not np.isfinite(tau) else float(tau)
    return dict(tasks=tasks, ranks={t: dict(zip(encs, map(float, R[t]))) for t in tasks},
                mean_rank=dict(sorted(mean_rank.items(), key=lambda kv: kv[1])), kendall_tau_b=taus)


# ------------------------------------------------------------------ main
def fmt(s, key="pooled"):
    return f"{s[key]:.3f} [{s['ci_lo']:.3f}, {s['ci_hi']:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="region,stain,layer,braak,tile_region")
    ap.add_argument("--encoders", default=",".join(ALL_ENC))
    ap.add_argument("--time_one", action="store_true", help="time one midnight tile-level fit and exit")
    a = ap.parse_args()
    tasks = a.tasks.split(",")
    encs = a.encoders.split(",")

    # record config
    cfgp = os.path.join(ROOT, "config.json")
    cfg = json.load(open(cfgp))
    cfg["probe"] = P
    json.dump(cfg, open(cfgp, "w"), indent=2)

    t0 = time.time()
    s, feats = load_data(encs)
    global CACHE_TAG
    CACHE_TAG = hashlib.md5((",".join(sorted(s.blind_id)) + json.dumps(P, sort_keys=True)).encode()).hexdigest()[:10]
    print(f"loaded {len(s)} slides, {s.donor.nunique()} donors, encoders {encs} in {time.time()-t0:.0f}s", flush=True)

    if a.time_one:
        U = tile_region_units(s)
        X = np.stack([feats["midnight"][b][t].astype(np.float32) for b, t in zip(U.blind_id, U.tile)])
        y = U.region.to_numpy()
        tr = U.cv_fold.to_numpy() != 0
        for C in [P["C_grid"][0], 1e-2, P["C_grid"][-1]]:
            t = time.time()
            m = logreg_pipe("balanced").set_params(lr__C=C).fit(X[tr], y[tr])
            print(f"midnight tile-level C={C:g}: {time.time()-t:.1f}s n_iter {m['lr'].n_iter_}", flush=True)
        return

    out = dict(n_slides=len(s), n_donors=int(s.donor.nunique()), encoders=ENCODERS, baselines=BASELINES,
               protocol=P, tasks={})

    if "region" in tasks or "stain" in tasks:
        variants = []
        if "region" in tasks:
            for nway, cls in (("region4", REGIONS4), ("region3", REGIONS3)):
                for st in ("pooled", "AT", "I6"):
                    m = np.ones(len(s), bool) if st == "pooled" else (s.stain == st).to_numpy()
                    variants.append((f"{nway}_{st}", m, "region_short", cls))
        if "stain" in tasks:
            variants.append(("stain", np.ones(len(s), bool), "stain", ["AT", "I6"]))
        for name, m, col, cls in variants:
            out["tasks"][name] = {}
            for e in encs:
                r = task_slide(name, s, feats, e, m, col, cls)
                out["tasks"][name][e] = {k: v for k, v in r.items() if k != "oof"}

    if "layer" in tasks:
        U = layer_units(s)
        print(f"layer units: {len(U)} tiles, {U.blind_id.nunique()} slides, {U.donor.nunique()} donors", flush=True)
        out["tasks"]["layer"] = {}
        for e in encs:
            r = task_layer(s, feats, e, U)
            out["tasks"]["layer"][e] = {k: v for k, v in r.items() if k != "oof"}

    if "braak" in tasks:
        T = braak_table(s)
        print(f"braak donors: {len(T)}", flush=True)
        out["tasks"]["braak"] = {"_baselines": braak_baselines(T), "_n_donors": len(T),
                                 "_label_distribution": np.bincount(T.y, minlength=7).tolist(),
                                 "_fold_sizes": {int(k): int(v) for k, v in T.groupby("cv_fold").size().items()},
                                 "_dropped_donors": {"missing_region_or_duplicate": int(s[s.stain == "AT"].donor.nunique() - len(T))}}
        for e in encs:
            r = task_braak(feats, e, T)
            out["tasks"]["braak"][e] = {k: v for k, v in r.items() if k != "oof"}

    if "tile_region" in tasks:
        U = tile_region_units(s)
        out["tasks"]["tile_region"] = {}
        for e in encs:
            r = task_tile_region(s, feats, e, U)
            out["tasks"]["tile_region"][e] = r

    # ranking
    if set(ALL_ENC) <= set(encs) and {"region", "layer", "braak", "tile_region"} <= set(tasks):
        T_ = out["tasks"]
        allsc = {"region4_pooled": {e: T_["region4_pooled"][e]["summary"]["pooled"] for e in ALL_ENC},
                 "region3_pooled": {e: T_["region3_pooled"][e]["summary"]["pooled"] for e in ALL_ENC},
                 "layer": {e: T_["layer"][e]["summary"]["pooled"] for e in ALL_ENC},
                 "tile_region_tile": {e: T_["tile_region"][e]["summary"]["pooled"] for e in ALL_ENC},
                 "braak_ridge_negMAE": {e: -T_["braak"][e]["summary_ridge"]["mae"]["pooled"] for e in ALL_ENC},
                 "braak_logreg_negMAE": {e: -T_["braak"][e]["summary_logreg"]["mae"]["pooled"] for e in ALL_ENC}}
        v = [T_["stain"][e]["summary"]["pooled"] for e in ENCODERS]
        out["stain_saturated"] = bool(max(v) - min(v) < 0.02)
        if not out["stain_saturated"]:
            allsc["stain"] = {e: T_["stain"][e]["summary"]["pooled"] for e in ALL_ENC}
        out["rankings"] = {}
        for bv in ("braak_ridge_negMAE", "braak_logreg_negMAE"):
            prim = ["region4_pooled", "layer", bv] + (["stain"] if "stain" in allsc else [])
            for name, el in (("encoders_only", ENCODERS), ("with_baselines", ALL_ENC)):
                out["rankings"][f"primary[{bv}]_{name}"] = rank_and_tau({t: {e: allsc[t][e] for e in el} for t in prim}, el)
        out["tau_all_tasks_encoders_only"] = rank_and_tau({t: {e: allsc[t][e] for e in ENCODERS} for t in allsc}, ENCODERS)
        out["tau_all_tasks_with_baselines"] = rank_and_tau(allsc, ALL_ENC)

    out["runtime_s"] = round(time.time() - t0, 1)
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, "probe_results.json"), "w"), indent=1)
    write_md(out)
    print("done", out["runtime_s"], "s", flush=True)


CHANCE = {"region4": 0.25, "region3": 1 / 3, "stain": 0.5, "layer": 0.2, "tile_region": 0.25}


def write_md(o):
    T = o["tasks"]
    encs = [e for e in ALL_ENC if any(e in T[t] for t in T)]
    L = ["# Frozen-embedding probe benchmark (donor-held-out)", "",
         f"{o['n_slides']} slides, {o['n_donors']} donors; 5 outer folds = `slides.csv` cv_fold (donor-consistent, "
         "identical for every encoder; donors per fold are uneven). StandardScaler + L2 logistic regression "
         "(max_iter 5000), C chosen by inner donor-grouped 3-fold CV, scaler fitted inside training folds only.", "",
         "Cells: **pooled out-of-fold metric [95% donor-bootstrap CI, 1000 resamples of donors]** / mean over the 5 folds. "
         "The CI belongs to the pooled estimate.", ""]
    rows = [t for t in ["region4_pooled", "region4_AT", "region4_I6", "region3_pooled", "region3_AT",
                        "region3_I6", "stain", "layer"] if t in T]
    if rows:
        L += ["## Classification tasks (balanced accuracy)", "",
              "| task | n units / donors | chance | " + " | ".join(encs) + " |", "|---|---|---|" + "---|" * len(encs)]
        for t in rows:
            r0 = T[t][encs[0]]
            row = f"| {t} | {r0['n_units']} / {r0['n_donors']} | {CHANCE[t.split('_')[0]]:.2f} |"
            row += "".join(f" {fmt(T[t][e]['summary'])} / {T[t][e]['summary']['fold_mean']:.3f} |" for e in encs)
            L.append(row)
        if "tile_region" in T:
            r0 = T["tile_region"][encs[0]]
            for key, lab, n in (("summary", "tile_region: per tile (all 256 test tiles)", f"{r0['n_units']} tiles / {r0['n_donors']}"),
                                ("slide_agg_summary", "tile_region -> slide (mean tile prob, 256 tiles)", f"{r0['n_slides']} / {r0['n_donors']}"),
                                ("mean32_summary", "slide probe on mean of the 32 training-budget tiles", f"{r0['n_slides']} / {r0['n_donors']}")):
                L.append(f"| {lab} | {n} | 0.25 |" + "".join(
                    f" {fmt(T['tile_region'][e][key])} / {T['tile_region'][e][key]['fold_mean']:.3f} |" for e in encs))
        L += ["", "layer: tile-level 5-way (Layer1, Layer2, Layer3, Layer4, Layer5-6) on gate-passing (aligned) DLPFC and MTG "
              "slides only (V1-V2 has no layer polygons), <= 48 labelled tiles per slide, AT and I6 pooled, class_weight balanced. "
              "tile_region: tile LR trained on 32 tiles per training slide; compare its slide-level row with region4_pooled "
              "(mean of 256 tile embeddings).", ""]
    if "braak" in T:
        B = T["braak"]
        L += [f"## Braak stage, donor-level (AT; 4 region means concatenated), n = {B['_n_donors']} donors", "",
              f"Pooled OOF [95% CI] / fold mean (Spearman: pooled only; donors per fold {B['_fold_sizes']} make fold-level correlations meaningless). "
              "All rows share the same donor-resample matrix.", "",
              "| model | exact acc | within-1 acc | MAE (lower better) | Spearman |", "|---|---|---|---|---|"]

        def cell(sm, k):
            if sm[k].get("pooled") is None:
                return "n/a"
            return fmt(sm[k]) + ("" if k == "spearman" else f" / {sm[k]['fold_mean']:.2f}")

        def brow(name, sm):
            return f"| {name} | " + " | ".join(cell(sm, k) for k in ["exact", "within1", "mae", "spearman"]) + " |"
        L.append(brow("majority (training-fold mode)", B["_baselines"]["majority"]))
        L.append(brow("median (training-fold)", B["_baselines"]["median"]))
        for e in encs:
            if e in B:
                L.append(brow(f"{e} logreg", B[e]["summary_logreg"]))
                L.append(brow(f"{e} ridge (rounded, clipped 0-6)", B[e]["summary_ridge"]))
        oc = B["_baselines"]["oracle_constant"]
        best_mae = min(oc.items(), key=lambda kv: kv[1]["mae"])
        best_ex = max(oc.items(), key=lambda kv: kv[1]["exact"])
        best_w1 = max(oc.items(), key=lambda kv: kv[1]["within1"])
        L += ["", "Oracle fixed-constant reference (constant chosen on all labels, optimistic): "
              f"best exact {best_ex[1]['exact']:.3f} ({best_ex[0]}), best within-1 {best_w1[1]['within1']:.3f} ({best_w1[0]}), "
              f"best MAE {best_mae[1]['mae']:.3f} ({best_mae[0]}). The training-fold majority is weaker than this because "
              "holding out a fold shifts the training mode.", ""]
    if "rankings" in o:
        L += ["## Cross-task ranking", "", f"Stain saturated (excluded from ranking): {o.get('stain_saturated')}", ""]
        for key, R in o["rankings"].items():
            L += [f"### {key}", "", "| encoder | " + " | ".join(R["tasks"]) + " | mean rank |",
                  "|---|" + "---|" * (len(R["tasks"]) + 1)]
            for e, mr in R["mean_rank"].items():
                L.append(f"| {e} | " + " | ".join(f"{R['ranks'][t][e]:.1f}" for t in R["tasks"]) + f" | {mr:.2f} |")
            L.append("")
        for key in ("tau_all_tasks_encoders_only", "tau_all_tasks_with_baselines"):
            R = o[key]
            L += [f"### Kendall tau-b between task rankings ({key.replace('tau_all_tasks_', '')})", "",
                  "| | " + " | ".join(R["tasks"]) + " |", "|---|" + "---|" * len(R["tasks"])]
            for a_ in R["tasks"]:
                cells = []
                for b_ in R["tasks"]:
                    v = 1.0 if a_ == b_ else R["kendall_tau_b"].get(f"{a_} vs {b_}", R["kendall_tau_b"].get(f"{b_} vs {a_}"))
                    cells.append("nan" if v is None else f"{v:.2f}")
                L.append(f"| {a_} | " + " | ".join(cells) + " |")
            L.append("")
        L += ["Tau over 5 encoders is coarse (one swap = 0.2); several adjacent-rank differences lie within overlapping CIs, "
              f"especially for Braak (n = {T['braak']['_n_donors']} donors)." if 'braak' in T else "", ""]
    open(os.path.join(RES, "probe_results.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
