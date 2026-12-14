"""Score the NeuroStage tools-arm experiment, paired on the same donors.

Methods compared (first run per donor x stain; same donors in every row):
  fable+tools   : toolsarm/runs/tools     (Agent SDK, Fable 5.2, no advisor, dedicated tools)
  fable plain   : toolsarm/runs/plain     (same harness, viewer only)
  navigator v1  : results/main_v1         (Claude Code subagent, Fable + Fable advisor, viewer only)
  burden-LOO    : multinomial LR on the tools' own m1/m2 burdens per region, leave-one-donor-out (no LLM)
  HALO-LOO, majority prior                (as in score_main.py)
A run that ended without a submitted report is scored as the majority-prior class with p(true)=0
("failure"), and counted. Primary contrast: fable+tools vs fable plain, paired MAE with donor bootstrap CI.

  python score_arms.py [--group sealed|dev_reserve|all]
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
NS = ROOT.parent
sys.path.insert(0, str(NS))
import score_main as SM  # noqa: E402  (si, tl, halo_loo, metrics, boot_ci)

ORDER = ["HIP-MEC", "MTG", "DLPFC", "V1-V2"]


def load_dir(d: Path, plan: pd.DataFrame, allow_fail: bool) -> pd.DataFrame:
    rows = []
    tags = {Path(f).stem for f in glob.glob(str(d / "*.json")) if not f.endswith((".meta.json",))}
    if allow_fail:
        tags |= {Path(f).name[:-len(".meta.json")] for f in glob.glob(str(d / "*.meta.json"))}
    for tag in sorted(tags):
        if tag not in plan.index:
            continue
        f = d / f"{tag}.json"
        o = json.load(open(f)) if f.exists() else None
        st = (o or {}).get("stage", {})
        meta = json.load(open(d / f"{tag}.meta.json")) if (d / f"{tag}.meta.json").exists() else {}
        rows.append(dict(tag=tag, donor=plan.loc[tag, "donor"], stain=plan.loc[tag, "stain"], group=plan.loc[tag, "group"],
                         failed=o is None, best=SM.si(st.get("best")),
                         probs={SM.si(k): float(v) for k, v in (st.get("probs") or {}).items()},
                         tl_best=SM.si(st.get("thal_lite_best")),
                         tl_probs={SM.si(k): float(v) for k, v in (st.get("thal_lite_probs") or {}).items()},
                         cost=meta.get("cost"), views=meta.get("views_total"), turns=meta.get("turns")))
    return pd.DataFrame(rows)


def burden_loo(don: pd.DataFrame) -> dict:
    """LR on log burdens (m1, m2 for each region, per stain) -> {target: {donor: (pred, probs)}}."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    man = pd.read_csv(NS / "sealed/main_manifest.csv")
    coh = {r["bid"]: r for r in json.load(open(NS.parent / "foundation/out/cohort.json"))["slides"]}
    feats = {}
    for r in man.itertuples():
        c = coh.get(r.blind_id)
        if c is None:
            continue
        for m in ("m1", "m2"):
            v = c.get(m)
            if v is not None:
                feats.setdefault(r.stain, {}).setdefault(r.donor, {})[f"{r.region_short}_{m}"] = np.log10(float(v) + 1e-4)
    specs = {"Braak": ("AT", "path_braak_neurofibrillary_tangle_stage", int),
             "CERAD": ("I6", "path_cerad", int),
             "Thal-lite": ("I6", "path_thal", lambda v: SM.tl(int(v)))}
    out = {}
    for name, (stain, col, conv) in specs.items():
        X = pd.DataFrame(feats[stain]).T
        X = X[[c for c in [f"{g}_{m}" for g in ORDER for m in ("m1", "m2")] if c in X.columns]]
        ok = [d for d in X.index if d in don.index and pd.notna(don.loc[d, col])]
        X = X.loc[ok]; y = np.array([conv(don.loc[d, col]) for d in ok])
        rec = {}
        for i, d in enumerate(ok):
            tr = np.arange(len(ok)) != i
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, max_iter=5000))
            m.fit(X.values[tr], y[tr])
            p = dict(zip(m.classes_, m.predict_proba(X.values[[i]])[0]))
            rec[d] = (max(p, key=p.get), p)
        out[name] = rec
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group", default="sealed"); a = ap.parse_args()
    groups = ["dev_reserve", "sealed"] if a.group == "all" else [a.group]
    plan = pd.read_csv(NS / "sealed/run_plan.csv").set_index("tag")
    don = pd.read_csv(NS / "sealed/donors.csv").set_index("donor")
    arms = {"fable hybrid": load_dir(ROOT / "runs/hybrid", plan, True),
            "fable+tools": load_dir(ROOT / "runs/tools", plan, True),
            "fable plain": load_dir(ROOT / "runs/plain", plan, True),
            "navigator v1": load_dir(NS / "results/main_v1", plan, False)}
    for k in arms:
        df = arms[k]
        arms[k] = df[df.group.isin(groups)] if len(df) else df
    for k, df in arms.items():
        if len(df) and df.cost.notna().any():
            print(f"{k}: runs={len(df)} failed={int(df.failed.sum())} cost total=${df.cost.sum():.2f} "
                  f"mean=${df.cost.mean():.2f}/run  views mean={df.views.mean():.0f}  turns mean={df.turns.mean():.0f}")
    halo, bur = SM.halo_loo(), burden_loo(don)
    specs = [("Braak", "AT", "path_braak_neurofibrillary_tangle_stage", "best", "probs", lambda v: int(v)),
             ("CERAD", "I6", "path_cerad", "best", "probs", lambda v: int(v)),
             ("Thal-lite", "I6", "path_thal", "tl_best", "tl_probs", lambda v: SM.tl(int(v)))]
    for name, stain, col, bcol, pcol, conv in specs:
        sets = {k: df[df.stain == stain].drop_duplicates("donor").set_index("donor") for k, df in arms.items() if len(df)}
        common = sorted(set.intersection(*[set(s.index) for s in sets.values() if len(s)])) if sets else []
        sets = {k: s for k, s in sets.items() if len(s)}
        if not common:
            continue
        true = np.array([conv(don.loc[d, col]) for d in common])
        cohort = pd.Series([conv(v) for v in don[col].dropna()]); maj = int(cohort.value_counts().idxmax())
        preds = {}
        for k, s in sets.items():
            s = s.loc[common]
            p = np.array([maj if f else int(b) for f, b in zip(s.failed, s[bcol])])
            pt = np.array([0.0 if f else pr.get(t, 0.0) for f, pr, t in zip(s.failed, s[pcol], true)])
            preds[k] = (p, pt, int(s.failed.sum()))
        for k, src in (("burden-LOO (no LLM)", bur[name]), ("HALO-LOO", halo[name])):
            preds[k] = (np.array([src[d][0] for d in common]), np.array([src[d][1].get(t, 0.0) for d, t in zip(common, true)]), 0)
        preds["majority prior"] = (np.full(len(common), maj), (cohort == maj).mean() * np.ones(len(common)), 0)
        print(f"\n== {name}  (n={len(common)} donors, same donors in every row) ==")
        for k, (p, pt, nf) in preds.items():
            m = SM.metrics(p, true, pt)
            ci = SM.boot_ci(lambda i: np.abs(p[i] - true[i]).mean(), len(common))
            print(f"  {k:20s} exact={m['exact']:.2f}  within1={m['within1']:.2f}  MAE={m['mae']:.2f} [{ci[0]:.2f},{ci[1]:.2f}]  "
                  f"spearman={m['spearman']:.2f}  p(true)={m['p_true']:.2f}" + (f"  failed={nf}" if nf else ""))
        for x, y in (("fable hybrid", "fable plain"), ("fable hybrid", "burden-LOO (no LLM)"), ("fable hybrid", "HALO-LOO"),
                     ("fable+tools", "fable plain"), ("fable+tools", "navigator v1"), ("fable+tools", "burden-LOO (no LLM)"),
                     ("fable+tools", "HALO-LOO"), ("fable plain", "navigator v1")):
            if x in preds and y in preds:
                d = np.abs(preds[x][0] - true) - np.abs(preds[y][0] - true)
                ci = SM.boot_ci(lambda i: d[i].mean(), len(common))
                print(f"  paired MAE {x} - {y} = {d.mean():+.2f}  95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]")


if __name__ == "__main__":
    main()
