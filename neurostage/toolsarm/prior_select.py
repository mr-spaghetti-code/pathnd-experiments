"""Pick the calibrated 'proposal' model per task: small LOO multinomial LRs on all 84 donors, scored by log loss."""
import json, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent))
import best_setup as B
don = pd.read_csv(B.NS / "sealed/donors.csv").set_index("donor")
oof = json.load(open(B.PATHND / "bench/results/upgrade/donor_probes_oof.json")); BF = B.burden_feats()
cands = {"Braak": {"emb2": ["midnight@256", "dinov2_l@256"], "emb2+m1": ["midnight@256", "dinov2_l@256", "HIP-MEC_m1", "MTG_m1"],
                   "burden_m1": ["HIP-MEC_m1", "MTG_m1", "DLPFC_m1", "V1-V2_m1"]},
         "CERAD": {"burden_m1": ["HIP-MEC_m1", "MTG_m1", "DLPFC_m1", "V1-V2_m1"], "neo_m1": ["MTG_m1", "DLPFC_m1", "V1-V2_m1"],
                   "neo_m1+emb": ["MTG_m1", "DLPFC_m1", "V1-V2_m1", "dinov2_s@256"]},
         "Thal-lite": {"burden_m1": ["HIP-MEC_m1", "MTG_m1", "DLPFC_m1", "V1-V2_m1"], "hip_m1": ["HIP-MEC_m1"]}}
out = {}
for name, T in B.TASKS.items():
    pr = oof[T["probe"]]; E = pd.DataFrame(pr["preds"], index=pr["donors"])
    X = pd.concat([BF[T["stain"]], E], axis=1)
    d = [x for x in X.index if x in don.index and pd.notna(don.loc[x, T["col"]]) and x in E.index]
    y = np.array([T["conv"](don.loc[x, T["col"]]) for x in d])
    best = None
    for cn, cols in cands[name].items():
        P = B.loo_lr(X.loc[d, cols], y, T["K"])
        ll = -np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1))); mae = np.abs(P.argmax(1) - y).mean()
        print(f"{name:9s} {cn:12s} logloss={ll:.3f} MAE={mae:.3f}")
        if best is None or ll < best[0]:
            best = (ll, cn, P, mae)
    out[name] = {"model": best[1], "features": cands[name][best[1]], "loo_mae_84": round(best[3], 3),
                 "probs": {x: [round(float(v), 3) for v in best[2][i]] for i, x in enumerate(d)}}
    print(" -> chosen", best[1])
json.dump(out, open(Path(__file__).parent / "priors.json", "w"))
