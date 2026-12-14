"""Step 4: robustness checks requested in review (no retraining; uses saved OOF predictions).

A. Median baselines: training-fold median (rounded) per bench fold, and the 84-donor cohort median
   (the NeuroStage-style prior), next to the mode. MAE favours the median, so the mode is a weak baseline.
B. Paired encoder - colorhist and encoder - median MAE differences for the donor targets.
C. Navigator (NeuroStage sealed first runs) vs every mean-pool probe@256 and vs the cohort median and mode,
   paired, on the sealed donors, for Braak, CERAD, Thal-lite. All probes are reported, not a chosen one.
Output: results/upgrade/checks.md (no donor IDs).
"""
import io, contextlib, runpy, json, sys
import numpy as np, pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *  # noqa

oof = json.load(open(OUT / "donor_probes_oof.json"))
L = ["# Bench upgrade, step 4: robustness checks (development data)\n",
     "Paired MAE differences: negative = first-named better. 95% donor-bootstrap CIs (2000).\n"]


def dstr(t):
    return f"{t[0]:+.2f} [{t[1][0]:+.2f}, {t[1][1]:+.2f}]"


# ---------------- A + B
L.append("\n## A/B. Baselines and paired probe comparisons (all 84 donors, bench folds)\n")
L.append("| target | mode MAE | fold-median MAE | cohort-median MAE | best probe@256 | probe − fold-median | probe − colorhist |")
L.append("|---|---|---|---|---|---|---|")
med_preds = {}
for t, (stain, lab, ymax) in TARGETS.items():
    o = oof[t]; dn = np.array(o["donors"]); y = np.array(o["y"]); folds = FOLD.loc[dn].values
    B = boot_idx(len(dn))
    med = np.zeros(len(y))
    for f in np.unique(folds):
        med[folds == f] = np.rint(np.median(y[folds != f]))
    cmed = np.full(len(y), np.rint(np.median(y)))
    med_preds[t] = med
    probes = {k: np.array(v) for k, v in o["preds"].items() if k.endswith("@256")}
    for enc, p in probes.items():
        pass
    lines = []
    for enc in ENCODERS + ["colorhist", "randproj"]:
        p = probes[f"{enc}@256"]
        lines.append((metrics(y, p)["mae"], enc, paired_mae(y, p, med, B),
                      paired_mae(y, p, probes["colorhist@256"], B) if enc != "colorhist" else None))
    best = min(lines)
    L.append(f"| {t} | {metrics(y, np.array(o['preds']['majority']))['mae']:.2f} | {metrics(y, med)['mae']:.2f} | "
             f"{metrics(y, cmed)['mae']:.2f} | {best[1]} {best[0]:.2f} | {dstr(best[2])} | {dstr(best[3]) if best[3] else ''} |")
    L.append("")
    L.append(f"<details><summary>{t}: every probe</summary>\n")
    L.append("| probe | MAE | − fold-median | − colorhist |"); L.append("|---|---|---|---|")
    for m, enc, a, b in lines:
        L.append(f"| {enc} | {m:.2f} | {dstr(a)} | {dstr(b) if b else ''} |")
    L.append("\n</details>\n")

# ---------------- C
with contextlib.redirect_stdout(io.StringIO()):
    S = runpy.run_path(str(NS / "score_main.py"))
runs = S["load_runs"]()
first = runs[runs.group == "sealed"]
L.append("\n## C. NeuroStage navigator vs probes and priors, sealed donors (paired)\n")
L.append("Navigator: first sealed run per donor and stain, zero-shot. Probes: bench out-of-fold predictions (supervised, 5-fold).\n")
spec = [("braak", "AT", "best", lambda v: int(v)), ("cerad", "I6", "best", lambda v: int(v)),
        ("thal_lite", "I6", "tl_best", lambda v: int(v))]
for t, stain, bcol, conv in spec:
    o = oof[t]; dn = list(o["donors"]); y_all = np.array(o["y"])
    r = first[(first.stain == stain) & first[bcol].notna()].set_index("donor")
    common = [d for d in r.index if d in dn]
    ix = np.array([dn.index(d) for d in common])
    y = y_all[ix]; nav = np.array([conv(r.loc[d, bcol]) for d in common])
    B = boot_idx(len(common))
    lab = TARGETS[t][1]
    mode = lab.value_counts().idxmax(); cmed = np.rint(lab.median())
    L.append(f"\n### {t} (n = {len(common)} sealed donors; navigator MAE {np.abs(nav - y).mean():.2f})\n")
    L.append("| comparator | comparator MAE | navigator − comparator |"); L.append("|---|---|---|")
    for name, p in [(f"cohort mode ({mode})", np.full(len(y), mode)), (f"cohort median ({int(cmed)})", np.full(len(y), cmed))] + \
                   [(f"{e}@256 probe", np.array(o["preds"][f"{e}@256"])[ix]) for e in ENCODERS + ["colorhist", "randproj"]]:
        L.append(f"| {name} | {np.abs(p - y).mean():.2f} | {dstr(paired_mae(y, nav, p, B))} |")

open(OUT / "checks.md", "w").write("\n".join(L))
print("\n".join(L))
