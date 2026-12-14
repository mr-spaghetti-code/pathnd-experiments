"""Slide-level plausibility: navigator semi-quantitative density calls vs HALO for the same slide.

AT: max(tangles, threads) call vs HALO %AT8 area (grey matter, that donor x region).
I6: amyloid_plaques_total call vs HALO %6e10 area.
Scale: none=0, sparse=1, moderate=2, frequent=3 (first matching word in the call string; ranges like
"sparse-moderate" take the first word). Also prints HALO checks for two report claims: pTDP-43 in
d1's hippocampus and dense-core amyloid in d3's V1.
"""
import json, glob, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
man = pd.read_csv(ROOT / "sealed/pilot_manifest.csv").set_index("blind_id")
REG = {"DLPFC": ["DFC"], "HIP-MEC": ["HIP", "MEC"], "MTG": ["MTG"], "V1-V2": ["V1C"]}
halo = pd.concat([pd.read_csv(f) for f in (ROOT / "sealed/halo").glob("*_all-values_*.csv")])
gm = halo[halo["analysis region"] == "Grey matter"]
SCALE = {"none": 0, "absent": 0, "negative": 0, "sparse": 1, "rare": 1, "occasional": 1, "mild": 1,
         "moderate": 2, "frequent": 3, "severe": 3, "abundant": 3}


def score(v):
    if v is None:
        return None
    m = re.search("|".join(SCALE), str(v).lower())
    return SCALE[m.group(0)] if m else None


def find(f, *keys):
    for k in f:
        if any(k.lower().startswith(x) for x in keys):
            return f[k]
    return None


rows = []
for path in glob.glob(str(ROOT / "results/pilot_v0/v1*.json")):
    o = json.load(open(path))
    for bid, s in o["slides"].items():
        f = s.get("findings", {})
        r = man.loc[bid]
        h = gm[(gm["Donor ID"] == r.donor) & gm["brain region"].isin(REG[r.region_short])]
        if o["stain"] == "AT":
            call = max(filter(lambda x: x is not None, [score(find(f, "tangle")), score(find(f, "neuropil", "thread"))]), default=None)
            hv = h["percent AT8 positive area"].mean()
        else:
            call = score(find(f, "amyloid_plaques_total", "plaques_total", "amyloid"))
            hv = h["percent 6e10 positive area"].mean()
        rows.append(dict(agent=o["agent_tag"], stain=o["stain"], region=r.region_short, call=call, halo=hv))
df = pd.DataFrame(rows)
for st, g in df.groupby("stain"):
    g = g.dropna()
    print(f"{st}: n={len(g)} slides  spearman(call, HALO)={spearmanr(g.call, g.halo)[0]:+.2f}")
    print(g.groupby("call").halo.agg(["count", "median", "min", "max"]).round(3).to_string(), "\n")
    print(g.sort_values(["agent", "region"]).to_string(index=False), "\n")

# claim checks: cohort percentiles of the relevant HALO measures
don = pd.read_csv(ROOT / "sealed/donors.csv").set_index("donor")
split = json.load(open(ROOT / "sealed/split_v0.json"))["pilot_dev"]
by_braak = don.loc[split, "path_braak_neurofibrillary_tangle_stage"].astype(int)
d1 = by_braak[by_braak == 6].index[0]; d3 = by_braak[by_braak == 4].index[0]
for reg, col in [("HIP", "number of pTDP43 positive cells per area"), ("MEC", "number of pTDP43 positive cells per area"),
                 ("HIP", "percent pTDP43 positive area")]:
    v = gm[gm["brain region"] == reg].groupby("Donor ID")[col].mean()
    print(f"d1 {reg} {col}: {v[d1]:.4g}  cohort percentile {100 * (v < v[d1]).mean():.0f}  (cohort median {v.median():.4g})")
for col in ["percent 6e10 dense core plaque area", "number of 6e10 positive objects per area", "percent 6e10 positive area"]:
    v = gm[gm["brain region"] == "V1C"].groupby("Donor ID")[col].mean()
    print(f"d3 V1C {col}: {v[d3]:.4g}  cohort percentile {100 * (v < v[d3]).mean():.0f}  (cohort median {v.median():.4g})")
