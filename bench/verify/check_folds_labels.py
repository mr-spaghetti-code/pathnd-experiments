"""Adversarial checks: donor leakage across folds (outer + inner) and label provenance. CPU only."""
import sys, json, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import probe
from sklearn.model_selection import GroupKFold, KFold
CFG = json.load(open("config.json"))
s = pd.read_csv("slides.csv")
man = pd.concat([pd.read_csv(p) for p in CFG["manifests"]], ignore_index=True)
npers = pd.read_csv(CFG["nonpersonal_csv"])
print("nonpersonal cols:", list(npers.columns)[:30])
m = s.merge(man[["blind_id", "slide", "donor", "region_short", "stain"]], on="blind_id", suffixes=("", "_m"))
assert len(m) == len(s)
for c in ["donor", "region_short", "stain"]:
    print(c, "mismatch vs manifest:", int((m[c] != m[c + "_m"]).sum()))
m2 = m.merge(npers, on="slide", how="left", suffixes=("", "_np"))
print("cv_fold mismatch vs nonpersonal:", int((m2.cv_fold != m2.cv_fold_np).sum()))
for c in ["region_short", "stain", "region"]:
    if c + "_np" in m2: print(c, "mismatch vs nonpersonal:", int((m2[c] != m2[c + "_np"]).sum()))
    elif c in npers.columns and c not in m.columns: pass
print("donors per fold:", s.groupby("cv_fold").donor.nunique().to_dict())
print("donor->n folds max:", s.groupby("donor").cv_fold.nunique().max())

def check(name, groups, folds, inner=True):
    bad = 0
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        bad += len(set(groups[tr]) & set(groups[te]))
        if inner:
            for a, b in GroupKFold(3).split(np.zeros(tr.sum()), groups=groups[tr]):
                bad += len(set(groups[tr][a]) & set(groups[tr][b]))
    print(f"{name}: units {len(groups)}, donors {len(set(groups))}, overlapping donors (outer+inner) = {bad}")

check("slide tasks", s.donor.to_numpy(), s.cv_fold.to_numpy())
U = probe.layer_units(s); check("layer tiles", U.donor.to_numpy(), U.cv_fold.to_numpy())
U2 = probe.tile_region_units(s); check("tile_region train tiles", U2.donor.to_numpy(), U2.cv_fold.to_numpy())
T = probe.braak_table(s)
print("braak: rows", len(T), "unique donors", T.donor.nunique())
bad = 0
for f in np.unique(T.cv_fold):
    tr = T.cv_fold.to_numpy() != f
    bad += len(set(T.donor[tr]) & set(T.donor[~tr]))
    for a, b in KFold(3, shuffle=True, random_state=0).split(np.zeros(tr.sum())):
        bad += len(set(T.donor[tr].iloc[a]) & set(T.donor[tr].iloc[b]))
print("braak overlapping donors:", bad)
# Braak region slides really belong to that donor/region/AT
ss = s.set_index("blind_id")
ok = all(ss.loc[T[r], "region_short"].eq(r).all() and ss.loc[T[r], "donor"].eq(T.donor.values).all() and ss.loc[T[r], "stain"].eq("AT").all() for r in probe.REGIONS4)
print("braak slide->donor/region/AT consistent:", ok)
d = pd.read_csv(CFG["donors_csv"]).set_index("donor")
print("braak label == donors.csv path_braak col:", bool((d.loc[T.donor, "path_braak_neurofibrillary_tangle_stage"].astype(int).values == T.y.values).all()))
print("braak label distribution (aggregate):", np.bincount(T.y, minlength=7).tolist())
# cached OOF y vs manifest
import glob
for fpath in glob.glob("results/cache/region4_pooled__neurofm__*.json"):
    r = json.load(open(fpath)); o = r["oof"]
    print("cached region4 y matches manifest:", all(ss.loc[b, "region_short"] == y for b, y in zip(o["blind_id"], o["y"])), os.path.basename(fpath))
for fpath in glob.glob("results/cache/braak__neurofm__*.json"):
    r = json.load(open(fpath)); o = r["oof"]
    print("cached braak y matches donors.csv:", bool((d.loc[o["donor"], "path_braak_neurofibrillary_tangle_stage"].astype(int).values == np.array(o["y"])).all()))
# tile_region test fold assignment from ss.cv_fold; verify tile test donors never seen in train
