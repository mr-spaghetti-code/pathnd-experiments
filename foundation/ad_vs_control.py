"""Module 3 proof of concept: does the pipeline's pathology measure separate AD from controls?

Per slide, the validated marker from cohort.json (AT8 on AT slides, 6E10 on I6 slides: the
fraction of tissue in that chromogen's colour family) is compared between donor groups set by
SEA-AD's neuropathology diagnosis:
    "AD"         NIA-AA ADNC = High
    "low / none" NIA-AA ADNC = Not AD or Low      (the nearest SEA-AD has to controls)
Intermediate ADNC is reported in the per-stage medians but left out of the two-group test.
Also: Spearman of the marker with Braak stage (AT8) or Thal phase (6E10), across donors.

AUC = probability an AD donor's slide scores higher than a low/none donor's slide in the same
region; 95 % CI from a donor bootstrap (1,000 resamples). One slide per donor per region and stain,
so each donor counts once per row. Output is aggregate only (no donor rows): out/ad_vs_control.md.
Groups come from the same diagnosis that defines AD, so this is a check that the measurement
tracks pathology, not an independent diagnostic test.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
C = json.load(open(ROOT / "out/cohort.json"))
S = pd.DataFrame(C["slides"])
slides = pd.read_csv(P / "bench/slides.csv").set_index("blind_id")
don = pd.read_csv(P / "neurostage/sealed/donors.csv").set_index("donor")
S["donor"] = slides.loc[S.bid, "donor"].values
S["adnc"] = don.loc[S.donor, "nia_aa_adnc_score"].values
S["braak"] = don.loc[S.donor, "path_braak_neurofibrillary_tangle_stage"].values
S["thal"] = don.loc[S.donor, "path_thal"].values
S["group"] = S.adnc.map({"High": "AD", "Intermediate": "intermediate", "Low": "low/none", "none": "low/none"})
MARK = {"AT": ("AT8", "braak", "Braak"), "I6": ("6E10", "thal", "Thal")}
REG = ["DLPFC", "MTG", "HIP-MEC", "V1-V2"]


def auc(a, b):
    return mannwhitneyu(a, b).statistic / (len(a) * len(b))


def boot_auc(d, B=1000, seed=0):
    rng = np.random.default_rng(seed); donors = d.donor.unique(); v = []
    by = {k: g for k, g in d.groupby("donor")}
    for _ in range(B):
        s = pd.concat([by[k] for k in rng.choice(donors, len(donors))])
        a, b = s[s.group == "AD"].m1, s[s.group == "low/none"].m1
        if len(a) > 1 and len(b) > 1:
            v.append(auc(a, b))
    return np.percentile(v, [2.5, 97.5])


md = ["# AD vs low/no AD pathology: does the pipeline's measure separate them?", "",
      f"From `ad_vs_control.py`. Marker = fraction of tissue in the validated chromogen colour family ({C['version']}).",
      "AD = NIA-AA ADNC High; low/none = ADNC Low or Not AD. AUC: chance an AD slide scores higher than a low/none slide "
      "in the same region (0.5 = no separation, 1 = perfect). 95% CI by donor bootstrap.", "",
      "| stain | region | n AD / low-none | median AD | median low/none | AUC [95% CI] | Mann-Whitney p | Spearman vs stage |",
      "|---|---|---|---|---|---|---|---|"]
summary = {}
for st, (name, stage, sname) in MARK.items():
    for R in REG:
        d = S[(S.stain == st) & (S.region == R)]
        a, b = d[d.group == "AD"].m1, d[d.group == "low/none"].m1
        A = auc(a, b); lo, hi = boot_auc(d[d.group.isin(["AD", "low/none"])])
        p = mannwhitneyu(a, b).pvalue
        rho = spearmanr(d[stage], d.m1).statistic
        summary[f"{name} {R}"] = round(A, 3)
        md.append(f"| {name} | {R} | {len(a)} / {len(b)} | {100 * a.median():.2f}% | {100 * b.median():.3f}% | "
                  f"**{A:.2f}** [{lo:.2f}–{hi:.2f}] | {p:.1e} | {sname} ρ = {rho:.2f} |")
md += ["", "## Median marker by ADNC level (all regions pooled, % of tissue)", "", "| stain | none | Low | Intermediate | High |", "|---|---|---|---|---|"]
for st, (name, _, _) in MARK.items():
    m = S[S.stain == st].groupby("adnc").m1.median() * 100
    md.append(f"| {name} | " + " | ".join(f"{m.get(k, float('nan')):.3f}" for k in ["none", "Low", "Intermediate", "High"]) + " |")
(ROOT / "out/ad_vs_control.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
