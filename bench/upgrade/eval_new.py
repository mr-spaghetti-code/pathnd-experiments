"""Paired comparison of new encoders against reference encoders, on every bench task.

Usage: BENCH_TAG=<tag> BENCH_EXTRA=<new,...> .venv/bin/python upgrade/eval_new.py --pairs new:ref,new:ref
Needs donor_probes.py and slide_halo.py to have been run with the same BENCH_TAG/BENCH_EXTRA.
Tasks: Braak/CERAD/Thal/Thal-lite (ridge on mean-pool@256, MAE), slide HALO (within-region Spearman),
region4_pooled and cortical layer (probe.py's own task code and cache, balanced accuracy).
All differences paired by donor bootstrap (2000); "new - ref", so negative MAE / positive rho or bacc = new better.
"""
import argparse, hashlib, io, contextlib, json, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *  # noqa
from slide_halo import within_region_spearman, COLS
sys.path.insert(0, str(BENCH))
import probe  # noqa


def dci(vals):
    return ci(vals)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pairs", required=True)
    pairs = [tuple(p.split(":")) for p in ap.parse_args().pairs.split(",")]
    L = ["# New encoders vs references (paired; development data)\n",
         "Differences are new − reference with 95% donor-bootstrap CIs. MAE: negative = new better. "
         "Spearman / balanced accuracy: positive = new better.\n"]
    oof = json.load(open(OUT / "donor_probes_oof.json"))
    # ---- donor targets
    L.append("\n## Donor-level targets (ridge on 4-region mean embedding, MAE; all 84 donors)\n")
    L.append("| new | ref | " + " | ".join(f"{t} new / ref / Δ" for t in TARGETS) + " |")
    L.append("|---|---|" + "---|" * len(TARGETS))
    for new, ref in pairs:
        cells = []
        for t in TARGETS:
            o = oof[t]; y = np.array(o["y"]); B = boot_idx(len(y))
            pn, pr = np.array(o["preds"][f"{new}@256"]), np.array(o["preds"][f"{ref}@256"])
            m, c = paired_mae(y, pn, pr, B)
            cells.append(f"{np.abs(pn - y).mean():.2f} / {np.abs(pr - y).mean():.2f} / {m:+.2f} [{c[0]:+.2f}, {c[1]:+.2f}]")
        L.append(f"| {new} | {ref} | " + " | ".join(cells) + " |")
    # ---- slide HALO
    L.append("\n## Slide-level HALO regression (within-region Spearman)\n")
    for stain in ["AT", "I6"]:
        z = np.load(OUT / f"slide_halo_preds_{stain}.npz")
        Y, reg, dn = z["Y"], z["region"], z["donor"]
        ud = np.unique(dn); pos = {d: np.where(dn == d)[0] for d in ud}
        Bs = [np.concatenate([pos[ud[j]] for j in row]) for row in boot_idx(len(ud))]
        L.append(f"\n### {stain}\n"); L.append("| new | ref | " + " | ".join(COLS[stain]) + " |"); L.append("|---|---|" + "---|" * len(COLS[stain]))
        for new, ref in pairs:
            cells = []
            for c in range(len(COLS[stain])):
                y, pn, pr = Y[:, c], z[f"P_{new}"][:, c], z[f"P_{ref}"][:, c]
                a, b = within_region_spearman(y, pn, reg), within_region_spearman(y, pr, reg)
                dd = [within_region_spearman(y, pn, reg, i) - within_region_spearman(y, pr, reg, i) for i in Bs]
                q = dci(dd); cells.append(f"{a:.3f} / {b:.3f} / {a - b:+.3f} [{q[0]:+.2f}, {q[1]:+.2f}]")
            L.append(f"| {new} | {ref} | " + " | ".join(cells) + " |")
    # ---- region4 + layer via probe.py task code (its cache, its protocol)
    encs = sorted({e for p in pairs for e in p})
    with contextlib.redirect_stdout(io.StringIO()):
        s, feats = probe.load_data(encs)
    probe.CACHE_TAG = hashlib.md5((",".join(sorted(s.blind_id)) + json.dumps(probe.P, sort_keys=True)).encode()).hexdigest()[:10]
    U = probe.layer_units(s)
    res = {}
    for e in encs:
        r4 = probe.task_slide("region4_pooled", s, feats, e, np.ones(len(s), bool), "region_short", probe.REGIONS4)
        ly = probe.task_layer(s, feats, e, U)
        res[e] = (r4, ly)
    L.append("\n## Region (4-way, slide) and cortical layer (tile), balanced accuracy\n")
    L.append("| new | ref | region4 new / ref / Δ | layer new / ref / Δ |"); L.append("|---|---|---|---|")
    don_slide = dict(zip(s.blind_id, s.donor))
    for new, ref in pairs:
        cells = []
        # region4: units = slides
        a, b = res[new][0]["oof"], res[ref][0]["oof"]
        assert a["blind_id"] == b["blind_id"]
        y = np.array(a["y"]); pn, pr = np.array(a["pred"]), np.array(b["pred"]); dn = np.array([don_slide[x] for x in a["blind_id"]])
        ud = np.unique(dn); pos = {d: np.where(dn == d)[0] for d in ud}
        Bs = [np.concatenate([pos[ud[j]] for j in row]) for row in boot_idx(len(ud))]
        f = lambda yy, pp: balanced_accuracy_score(yy, pp)
        dd = [f(y[i], pn[i]) - f(y[i], pr[i]) for i in Bs]; q = ci(dd)
        cells.append(f"{f(y, pn):.3f} / {f(y, pr):.3f} / {f(y, pn) - f(y, pr):+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]")
        a, b = res[new][1]["oof"], res[ref][1]["oof"]
        y = np.array(a["y"]); pn, pr = np.array(a["pred"]), np.array(b["pred"]); dn = U.donor.values
        ud = np.unique(dn); pos = {d: np.where(dn == d)[0] for d in ud}
        Bs = [np.concatenate([pos[ud[j]] for j in row]) for row in boot_idx(len(ud))[:500]]
        dd = [f(y[i], pn[i]) - f(y[i], pr[i]) for i in Bs]; q = ci(dd)
        cells.append(f"{f(y, pn):.3f} / {f(y, pr):.3f} / {f(y, pn) - f(y, pr):+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]")
        L.append(f"| {new} | {ref} | " + " | ".join(cells) + " |")
    L.append("\n(layer CI: 500 donor resamples.)")
    open(OUT / "eval_new.md", "w").write("\n".join(L)); print("\n".join(L))


if __name__ == "__main__":
    main()
