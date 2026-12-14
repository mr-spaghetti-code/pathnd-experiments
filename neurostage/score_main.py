"""Score the NeuroStage main study (protocol v1, viewer v2) with donor-bootstrap 95% CIs.

Compares, on the same donors:
  navigator   : first navigator run per (donor, stain)  [results/main_v1, groups dev_reserve/sealed]
  HALO-LOO    : multinomial LR on HALO features, leave-one-donor-out over all 84 donors (halo_baseline.py)
  prior       : majority class of the 84-donor cohort
  no-image    : mean of the no-image control distributions (results/control_v1), same for every donor
Metrics: exact, within-1, mean |err|, Spearman, mean p(true), and the paired difference
navigator - HALO in mean |err| (CI from 2000 donor bootstrap resamples). Repeat agreement from the
'repeat' runs. Usage: python score_main.py [--group sealed|dev_reserve|all]
"""
import argparse, glob, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
ROMAN = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}


def si(k):
    if k is None:
        return None
    if isinstance(k, (int, float)):
        return int(k)
    t = str(k).replace("≥", "").replace(">=", "").replace("Braak", "").strip()
    return ROMAN.get(t.upper(), None) if not t.lstrip("-").isdigit() else int(t)


def tl(t):
    return 0 if t == 0 else (1 if t == 1 else 2)


def load_runs():
    plan = pd.read_csv(ROOT / "sealed/run_plan.csv").set_index("tag")
    rows = []
    for f in glob.glob(str(ROOT / "results/main_v1/*.json")):
        o = json.load(open(f)); tag = Path(f).stem
        if tag not in plan.index:
            continue
        st = o.get("stage", {})
        p = {si(k): float(v) for k, v in (st.get("probs") or {}).items()}
        tlp = {si(k): float(v) for k, v in (st.get("thal_lite_probs") or {}).items()}
        rows.append(dict(tag=tag, donor=plan.loc[tag, "donor"], stain=plan.loc[tag, "stain"], group=plan.loc[tag, "group"],
                         best=si(st.get("best")), probs=p, tl_best=si(st.get("thal_lite_best")), tl_probs=tlp,
                         refused=bool(o.get("refused")) or any(s.get("refused") for s in o.get("slides", {}).values())))
    return pd.DataFrame(rows)


def halo_loo():
    """Return {target: DataFrame(donor -> pred, probs)} using halo_baseline's feature build."""
    import runpy, io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        g = runpy.run_path(str(ROOT / "halo_baseline.py"))
    X, targets = g["X"], g["targets"]
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    out = {}
    for name, y in targets.items():
        rec = {}
        for d in X.index:
            tr = X.index != d
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, max_iter=5000))
            m.fit(X[tr], y[tr])
            p = dict(zip(m.classes_, m.predict_proba(X.loc[[d]])[0]))
            rec[d] = (max(p, key=p.get), p)
        out[name] = rec
    return out


def metrics(pred, true, ptrue):
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    err = np.abs(pred - true)
    return dict(exact=np.mean(err == 0), within1=np.mean(err <= 1), mae=err.mean(),
                spearman=spearmanr(pred, true)[0] if len(set(pred)) > 1 else np.nan, p_true=np.mean(ptrue))


def boot_ci(fn, n, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return np.nanpercentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group", default="sealed"); a = ap.parse_args()
    don = pd.read_csv(ROOT / "sealed/donors.csv").set_index("donor")
    runs = load_runs()
    halo = halo_loo()
    ctrl = {}
    for f in glob.glob(str(ROOT / "results/control_v1/ctrl*.json")):
        o = json.load(open(f)); st = o["stage"]; s = o["stain"]
        ctrl.setdefault((s, "main"), []).append({si(k): float(v) for k, v in st["probs"].items()})
        if st.get("thal_lite_probs"):
            ctrl.setdefault((s, "tl"), []).append({si(k): float(v) for k, v in st["thal_lite_probs"].items()})
    first = runs[runs.group.isin(["dev_reserve", "sealed"] if a.group == "all" else [a.group])]
    print(f"runs scored: {len(first)} (group={a.group}); refusals: {int(first.refused.sum())}")

    specs = [("Braak", "AT", "path_braak_neurofibrillary_tangle_stage", "best", "probs", "main", lambda v: int(v)),
             ("CERAD", "I6", "path_cerad", "best", "probs", "main", lambda v: int(v)),
             ("Thal-lite", "I6", "path_thal", "tl_best", "tl_probs", "tl", lambda v: tl(int(v)))]
    for name, stain, col, bcol, pcol, ckey, conv in specs:
        r = first[(first.stain == stain) & first[bcol].notna()].reset_index(drop=True)
        if r.empty:
            continue
        true = np.array([conv(don.loc[d, col]) for d in r.donor])
        nav_pred = r[bcol].astype(int).values
        nav_pt = np.array([p.get(t, 0.0) for p, t in zip(r[pcol], true)])
        h = halo[name]
        h_pred = np.array([h[d][0] for d in r.donor]); h_pt = np.array([h[d][1].get(t, 0.0) for d, t in zip(r.donor, true)])
        cohort = pd.Series([conv(v) for v in don[col]]); maj = cohort.value_counts().idxmax()
        cdist = {k: np.mean([c.get(k, 0) for c in ctrl.get((stain, ckey), [{}])]) for k in range(7)}
        c_best = max(cdist, key=cdist.get)
        rows = {"navigator": (nav_pred, nav_pt), "HALO-LOO": (h_pred, h_pt),
                "majority prior": (np.full(len(r), maj), (cohort == maj).mean() * np.ones(len(r))),
                "no-image control": (np.full(len(r), c_best), np.array([cdist.get(t, 0) for t in true]))}
        print(f"\n== {name}  (n={len(r)} donors) ==")
        for k, (p, pt) in rows.items():
            m = metrics(p, true, pt)
            ci = boot_ci(lambda i: np.abs(p[i] - true[i]).mean(), len(r))
            ci_ex = boot_ci(lambda i: np.mean(p[i] == true[i]), len(r))
            print(f"  {k:17s} exact={m['exact']:.2f} [{ci_ex[0]:.2f},{ci_ex[1]:.2f}]  within1={m['within1']:.2f}  "
                  f"MAE={m['mae']:.2f} [{ci[0]:.2f},{ci[1]:.2f}]  spearman={m['spearman']:.2f}  p(true)={m['p_true']:.2f}")
        d = np.abs(nav_pred - true) - np.abs(h_pred - true)
        ci = boot_ci(lambda i: d[i].mean(), len(r))
        print(f"  paired MAE difference navigator - HALO = {d.mean():+.2f}  95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]")
        d2 = np.abs(nav_pred - true) - np.abs(maj - true)
        ci2 = boot_ci(lambda i: d2[i].mean(), len(r))
        e2 = (nav_pred == true).astype(float) - (maj == true).astype(float)
        ci3 = boot_ci(lambda i: e2[i].mean(), len(r))
        print(f"  paired MAE difference navigator - majority prior = {d2.mean():+.2f}  95% CI [{ci2[0]:+.2f}, {ci2[1]:+.2f}];"
              f"  exact-accuracy difference = {e2.mean():+.2f}  95% CI [{ci3[0]:+.2f}, {ci3[1]:+.2f}]")

    rep = runs[runs.group == "repeat"]
    if not rep.empty:
        base = runs[runs.group.isin(["dev_reserve", "sealed"])].set_index(["donor", "stain"])
        pairs = [(base.loc[(x.donor, x.stain), "best"], x.best) for x in rep.itertuples() if (x.donor, x.stain) in base.index]
        if pairs:
            p = np.array(pairs, float)
            print(f"\nrepeat runs: n={len(p)}  same best={np.mean(p[:, 0] == p[:, 1]):.2f}  "
                  f"within1={np.mean(np.abs(p[:, 0] - p[:, 1]) <= 1):.2f}")


if __name__ == "__main__":
    main()
