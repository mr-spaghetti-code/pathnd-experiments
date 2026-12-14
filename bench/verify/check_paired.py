"""Paired donor-bootstrap differences from cached OOF predictions (same resample matrix as probe.py)."""
import glob, json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "."); import probe
from sklearn.metrics import balanced_accuracy_score as bac
from scipy.stats import spearmanr
TAG = "ca0064fa98"
def load(t, e): return json.load(open(f"results/cache/{t}__{e}__{TAG}.json"))["oof"]
# Braak: MAE difference encoder - randproj (negative = encoder better)
base = load("braak", "randproj"); donors = np.array(base["donor"]); y = np.array(base["y"])
B = probe.boot_matrix("braak", len(donors))  # one row per donor, sorted donors as in probe
for kind in ("ridge", "logreg"):
    rb = np.array(base[kind])
    for e in probe.ENCODERS:
        o = load("braak", e); assert o["donor"] == base["donor"]
        p = np.array(o[kind]); d = np.abs(p - y) - np.abs(rb - y)
        bs = np.array([d[row].mean() for row in B])
        print(f"braak {kind:6s} {e:10s} MAE - randproj MAE = {d.mean():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")
# Region4: paired bacc differences vs neurofm
o0 = pd.DataFrame(load("region4_pooled", "neurofm")); s = pd.read_csv("slides.csv").set_index("blind_id")
dn = s.loc[o0.blind_id, "donor"].to_numpy(); ud = np.unique(dn); pos = {d: np.where(dn == d)[0] for d in ud}
B2 = probe.boot_matrix("region4_pooled", len(ud))
for e in probe.ENCODERS[1:] + ["colorhist"]:
    o = pd.DataFrame(load("region4_pooled", e)); assert list(o.blind_id) == list(o0.blind_id)
    vals = []
    for row in B2:
        i = np.concatenate([pos[ud[k]] for k in row]); vals.append(bac(o0.y[i], o0.pred[i]) - bac(o.y[i], o.pred[i]))
    print(f"region4 neurofm - {e:10s} = {bac(o0.y,o0.pred)-bac(o.y,o.pred):+.3f} [{np.percentile(vals,2.5):+.3f}, {np.percentile(vals,97.5):+.3f}]")
