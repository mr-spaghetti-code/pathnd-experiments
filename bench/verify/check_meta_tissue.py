"""Scanner/batch metadata by region, and tissue fraction of sampled tiles. CPU only."""
import numpy as np, pandas as pd, openslide, collections
from PIL import Image
s = pd.read_csv("slides.csv")
rows = []
for r in s.itertuples():
    p = openslide.OpenSlide(r.svs).properties
    rows.append(dict(region=r.region_short, stain=r.stain, scanner=p.get("aperio.ScanScope ID", "?"),
                     date=p.get("aperio.Date", "?")[:5] if p.get("aperio.Date") else "?",
                     mpp=p.get("aperio.MPP", "?"), mag=p.get("aperio.AppMag", "?"),
                     icc="aperio.ICC Profile" in p or any("icc" in k.lower() for k in p.keys())))
m = pd.DataFrame(rows)
for c in ["scanner", "mpp", "mag", "icc"]:
    print(f"--- {c} by region"); print(pd.crosstab(m[c], m.region).to_string())
m["year"] = m.date.str[-2:]
print("--- scan month/year (MM/YY) by region"); print(pd.crosstab(m.date.str[:2] + "/" + m.year, m.region).to_string())
# tissue fraction of sampled tiles: 24 slides x 256 tiles
rng = np.random.default_rng(0)
fr = []
for r in s.sample(24, random_state=0).itertuples():
    sl = openslide.OpenSlide(r.svs)
    lvl = sl.level_count - 1
    g = np.asarray(sl.read_region((0, 0), lvl, sl.level_dimensions[lvl]).convert("L"), float)
    bg = np.percentile(g, 99)
    for x, y in np.load(f"tiles/{r.blind_id}.npz")["coords"]:
        a = np.asarray(sl.read_region((int(x), int(y)), 0, (224, 224)).convert("L"), float)
        fr.append(((a < bg - 15)).mean())
fr = np.array(fr)
print(f"tile tissue fraction (pixels darker than glass-15): n={len(fr)} mean {fr.mean():.3f} median {np.median(fr):.3f} "
      f"p5 {np.percentile(fr,5):.3f}; <25%: {(fr<0.25).mean():.3f}; <50%: {(fr<0.5).mean():.3f}")
