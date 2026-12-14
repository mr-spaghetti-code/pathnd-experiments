"""Find the best staging setup from everything already run, without flattering the winner.

Per sealed donor, collects every method's prediction:
  LLM arms   : fable plain, fable+tools (toolsarm/runs), navigator v1 (results/main_v1)
  numbers    : burden-LOO (pipeline m1/m2 per region), embedding ridge probes (bench OOF), HALO-LOO
  "numbers+" : LR leave-one-donor-out on burden features + embedding probe predictions (deployable: no HALO)
Combinations: weighted average of expected stage (LLM probs vs numbers model), weight chosen by NESTED
leave-one-donor-out (the weight for donor d is picked on the other donors only), then rounded.
Writes toolsarm/best_setup.md and toolsarm/priors.json (numbers+ LOO stage distributions per donor x stain,
used as the calibrated prior in the hybrid arm).

  python best_setup.py
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent; NS = ROOT.parent; PATHND = NS.parent
sys.path.insert(0, str(NS)); sys.path.insert(0, str(ROOT))
import score_main as SM  # noqa: E402
import score_arms as SA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402

ORDER = ["HIP-MEC", "MTG", "DLPFC", "V1-V2"]
TASKS = {"Braak": dict(stain="AT", col="path_braak_neurofibrillary_tangle_stage", conv=int, K=7, bcol="best", pcol="probs",
                       probe="braak", emb=["midnight@256", "dinov2_l@256"]),
         "CERAD": dict(stain="I6", col="path_cerad", conv=int, K=4, bcol="best", pcol="probs",
                       probe="cerad", emb=["dinov2_s@256", "dinov2_l@256"]),
         "Thal-lite": dict(stain="I6", col="path_thal", conv=lambda v: SM.tl(int(v)), K=3, bcol="tl_best", pcol="tl_probs",
                           probe="thal_lite", emb=["neurofm@256", "dinov2_s@256"])}


def burden_feats():
    man = pd.read_csv(NS / "sealed/main_manifest.csv")
    coh = {r["bid"]: r for r in json.load(open(PATHND / "foundation/out/cohort.json"))["slides"]}
    F = {}
    for r in man.itertuples():
        c = coh.get(r.blind_id)
        if c is None:
            continue
        for m in ("m1", "m2"):
            if c.get(m) is not None:
                F.setdefault(r.stain, {}).setdefault(r.donor, {})[f"{r.region_short}_{m}"] = np.log10(float(c[m]) + 1e-4)
    return {s: pd.DataFrame(v).T for s, v in F.items()}


def loo_lr(X: pd.DataFrame, y: np.ndarray, K: int) -> np.ndarray:
    """Leave-one-donor-out multinomial LR -> (n, K) probability matrix."""
    P = np.zeros((len(y), K))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, max_iter=5000))
        m.fit(X.values[tr], y[tr])
        for c, p in zip(m.classes_, m.predict_proba(X.values[[i]])[0]):
            P[i, int(c)] = p
    return P


def ev(P):  # expected stage
    return P @ np.arange(P.shape[1])


def nested_blend(e_llm, e_num, true, grid=np.linspace(0, 1, 21)):
    """For each donor pick w on the others (min MAE of round(w*llm + (1-w)*num)), apply to the donor."""
    n = len(true); pred = np.zeros(n, int); ws = []
    for i in range(n):
        o = np.arange(n) != i
        errs = [np.abs(np.rint(w * e_llm[o] + (1 - w) * e_num[o]) - true[o]).mean() for w in grid]
        w = grid[int(np.argmin(errs))]; ws.append(w)
        pred[i] = int(np.rint(w * e_llm[i] + (1 - w) * e_num[i]))
    return pred, float(np.median(ws))


def to_P(d: dict, K: int) -> np.ndarray:
    p = np.array([d.get(k, 0.0) for k in range(K)], float)
    return p / p.sum() if p.sum() > 0 else np.full(K, 1 / K)


def main():
    plan = pd.read_csv(NS / "sealed/run_plan.csv").set_index("tag")
    don = pd.read_csv(NS / "sealed/donors.csv").set_index("donor")
    arms = {"fable plain": SA.load_dir(ROOT / "runs/plain", plan, True),
            "fable+tools": SA.load_dir(ROOT / "runs/tools", plan, True),
            "navigator v1": SA.load_dir(NS / "results/main_v1", plan, False)}
    oof = json.load(open(PATHND / "bench/results/upgrade/donor_probes_oof.json"))
    BF = burden_feats()
    halo = SM.halo_loo()
    out_md, priors = [], {}
    for name, T in TASKS.items():
        # ---- numbers models on ALL 84 donors (LOO), then restrict to sealed for scoring ----
        X = BF[T["stain"]][[c for c in [f"{g}_{m}" for g in ORDER for m in ("m1", "m2")] if c in BF[T["stain"]].columns]]
        pr = oof[T["probe"]]; E = pd.DataFrame({k: pr["preds"][k] for k in T["emb"]}, index=pr["donors"])
        alld = [d for d in X.index if d in don.index and pd.notna(don.loc[d, T["col"]]) and d in E.index]
        y = np.array([T["conv"](don.loc[d, T["col"]]) for d in alld])
        P_burden = loo_lr(X.loc[alld], y, T["K"])
        P_plus = loo_lr(pd.concat([X.loc[alld], E.loc[alld]], axis=1), y, T["K"])
        idx = {d: i for i, d in enumerate(alld)}
        for d in alld:
            priors.setdefault(T["stain"], {}).setdefault(d, {})[name] = [round(float(v), 3) for v in P_plus[idx[d]]]
        # ---- sealed donors done by every LLM arm ----
        sets = {k: v[(v.group == "sealed") & (v.stain == T["stain"])].drop_duplicates("donor").set_index("donor")
                for k, v in arms.items()}
        common = sorted(set.intersection(*[set(s.index) for s in sets.values()]) & set(alld))
        true = np.array([T["conv"](don.loc[d, T["col"]]) for d in common])
        maj = int(pd.Series(y).value_counts().idxmax())
        R = {}
        for k, s in sets.items():
            s = s.loc[common]
            R[k] = np.array([maj if f else int(b) for f, b in zip(s.failed, s[T["bcol"]])])
        Pl = {k: np.array([to_P(p, T["K"]) if not f else np.eye(T["K"])[maj] for f, p in zip(sets[k].loc[common].failed,
                                                                                                sets[k].loc[common][T["pcol"]])])
              for k in sets}
        ii = [idx[d] for d in common]
        R["burden-LOO"] = P_burden[ii].argmax(1)
        R["numbers+ (burden+embeddings, LOO)"] = P_plus[ii].argmax(1)
        for k in T["emb"]:
            R[f"embedding probe {k}"] = np.clip(np.rint(E.loc[common, k].values), 0, T["K"] - 1).astype(int)
        R["HALO-LOO (lab data)"] = np.array([halo[name][d][0] for d in common])
        R["majority prior"] = np.full(len(common), maj)
        wnote = {}
        for llm in ("fable plain", "navigator v1", "fable+tools"):
            p, w = nested_blend(ev(Pl[llm]), ev(P_plus[ii]), true)
            R[f"blend {llm} + numbers+ (nested w)"] = p; wnote[llm] = w
        # avg of two Fable runs (plain + v1): a cheap 2-run ensemble
        R["ensemble fable plain + v1 (avg probs)"] = (Pl["fable plain"] + Pl["navigator v1"]).argmax(1)
        out_md.append(f"\n## {name} (n={len(common)} sealed donors done by all LLM arms)\n")
        out_md.append("| method | MAE [95% CI] | exact | within1 | Spearman |\n|---|---|---|---|---|")
        res = []
        for k, p in R.items():
            m = SM.metrics(p, true, np.zeros(len(true)))
            ci = SM.boot_ci(lambda i: np.abs(p[i] - true[i]).mean(), len(true))
            res.append((m["mae"], k, ci, m))
        for mae, k, ci, m in sorted(res):
            out_md.append(f"| {k} | {mae:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | {m['exact']:.2f} | {m['within1']:.2f} | {m['spearman']:.2f} |")
        best = sorted(res)[0][1]
        out_md.append(f"\nMedian nested blend weight on the LLM: " + ", ".join(f"{k} {v:.2f}" for k, v in wnote.items()))
        for ref in ("fable plain", "numbers+ (burden+embeddings, LOO)"):
            if ref != best:
                d = np.abs(R[best] - true) - np.abs(R[ref] - true)
                ci = SM.boot_ci(lambda i: d[i].mean(), len(true))
                out_md.append(f"\nBest ({best}) minus {ref}: {d.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
    (ROOT / "best_setup.md").write_text("# Best setup from existing runs (sealed donors)\n\nAll numbers models are "
                                        "leave-one-donor-out; blend weights are nested (chosen without the scored donor). "
                                        "HALO-LOO uses lab quantification that a new bank would not have.\n" + "\n".join(out_md) + "\n")
    (ROOT / "priors.json").write_text(json.dumps(priors))
    print("\n".join(out_md))


if __name__ == "__main__":
    main()
