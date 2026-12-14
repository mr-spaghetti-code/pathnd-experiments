"""Extra analyses for the NeuroStage main-study report (sealed group, first run per donor x stain).

1. Confusion matrices navigator vs truth (Braak, CERAD) and mean signed error (bias).
2. Error by true stage (where do navigators miss?).
3. Same-donor comparison with the Project 3 frozen-embedding Braak probes (bench/, 672-slide v2 run,
   donor-held-out 5-fold OOF): midnight ridge, neurofm ridge, randproj ridge. Paired MAE difference with
   2000-resample donor bootstrap.
4. Repeat stability: per-donor |best_run1 - best_run2| and change in p(true).
Output: printed; no donor IDs are printed.
"""
import json, glob
from pathlib import Path
import numpy as np, pandas as pd
import runpy, io, contextlib

ROOT = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    S = runpy.run_path(str(ROOT / "score_main.py"))
runs = S["load_runs"]()
don = pd.read_csv(ROOT / "sealed/donors.csv").set_index("donor")
first = runs[runs.group == "sealed"]
rng = np.random.default_rng(0)


def boot(fn, n, B=2000):
    v = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return np.percentile(v, [2.5, 97.5])


for name, stain, col, K in [("Braak", "AT", "path_braak_neurofibrillary_tangle_stage", 7), ("CERAD", "I6", "path_cerad", 4)]:
    r = first[first.stain == stain]
    y = np.array([int(don.loc[d, col]) for d in r.donor]); p = r.best.astype(int).values
    cm = pd.crosstab(pd.Series(y, name="true"), pd.Series(p, name="navigator")).reindex(index=range(K), columns=range(K), fill_value=0)
    print(f"\n== {name}: confusion (rows true, cols navigator), n={len(r)} ==\n{cm}")
    print(f"mean signed error (navigator - true) = {np.mean(p - y):+.2f}  "
          f"CI {boot(lambda i: np.mean(p[i] - y[i]), len(y)).round(2)}")
    print("MAE by true stage:", {int(k): round(float(np.mean(np.abs(p[y == k] - k))), 2) for k in np.unique(y)},
          " n:", {int(k): int((y == k).sum()) for k in np.unique(y)})

# 3. Project 3 comparison (Braak, same donors)
cache = sorted(glob.glob(str(ROOT.parent / "bench/results/cache/braak__midnight__*.json")))
tag = None
for f in cache:
    o = json.load(open(f))
    if o["n_donors"] == 84:
        tag = Path(f).stem.split("__")[-1]
print(f"\n== Braak: navigator vs frozen-embedding probes on the same sealed donors (bench cache tag {tag}) ==")
r = first[first.stain == "AT"].set_index("donor")
y = np.array([int(don.loc[d, "path_braak_neurofibrillary_tangle_stage"]) for d in r.index]); nav = r.best.astype(int).values
for enc in ["midnight", "neurofm", "dinov2_l", "randproj"]:
    o = json.load(open(ROOT.parent / f"bench/results/cache/braak__{enc}__{tag}.json"))["oof"]
    m = pd.DataFrame(o).set_index("donor")
    common = [d for d in r.index if d in m.index]
    if len(common) < len(r):
        print(f"  {enc}: only {len(common)} of {len(r)} donors in probe OOF")
    pr = np.array([int(m.loc[d, "ridge"]) for d in common])
    yy = np.array([int(don.loc[d, 'path_braak_neurofibrillary_tangle_stage']) for d in common])
    nv = np.array([int(r.loc[d, "best"]) for d in common])
    dlt = np.abs(nv - yy) - np.abs(pr - yy)
    print(f"  {enc:9s} ridge: MAE {np.abs(pr - yy).mean():.2f} exact {np.mean(pr == yy):.2f} | navigator MAE {np.abs(nv - yy).mean():.2f} "
          f"| paired diff (nav - probe) {dlt.mean():+.2f} CI {boot(lambda i: dlt[i].mean(), len(dlt)).round(2)}  n={len(common)}")

# 4. repeats
rep = runs[runs.group == "repeat"]
base = runs[runs.group.isin(["sealed", "dev_reserve"])].set_index(["donor", "stain"])
rows = []
for x in rep.itertuples():
    b = base.loc[(x.donor, x.stain)]
    rows.append(dict(stain=x.stain, d=abs(int(b.best) - int(x.best)),
                     tl=(abs(int(b.tl_best) - int(x.tl_best)) if x.stain == "I6" else np.nan)))
rp = pd.DataFrame(rows)
print("\n== repeats ==")
print(rp.groupby("stain").agg(n=("d", "size"), same=("d", lambda s: (s == 0).mean()), within1=("d", lambda s: (s <= 1).mean())))
print("Thal-lite same on repeat:", (rp.tl.dropna() == 0).mean().round(2))
