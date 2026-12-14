"""Step 0: discover the chromogen colour vectors of each SEA-AD stain from the data.

For each stain (AT = AT8 + pTDP-43, I6 = 6E10 + Iba1, both with a haematoxylin counterstain), pool
optical-density (OD) vectors of stained pixels from 40 slides at ~2 um/px and cluster their
directions. Cluster centres are candidate stain vectors. Which cluster is which marker is decided
later, by correlating each channel's slide-level area with the HALO measurements (validate.py).

Writes foundation/out/stain_clusters.json and foundation/out/stain_swatches.png.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, openslide
from PIL import Image, ImageDraw
from sklearn.cluster import MiniBatchKMeans as KMeans
import time; T0 = time.time()

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
slides = pd.read_csv(ROOT.parent / "bench/slides.csv")
rng = np.random.default_rng(0)
K = int(sys.argv[1]) if len(sys.argv) > 1 else 6
THR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8   # OD norm: 0.8 keeps strongly stained pixels (deposits, dark nuclei)


def od(rgb):
    return -np.log(np.clip(rgb.astype(np.float32), 1, 255) / 255.0)


res = {}
sw = Image.new("RGB", (60 * K + 120, 140), "white"); d = ImageDraw.Draw(sw)
for row, stain in enumerate(["AT", "I6"]):
    S = slides[slides.stain == stain].sample(40, random_state=0)
    pool = []
    for _, r in S.iterrows():
        s = openslide.OpenSlide(r.svs)
        lvl = 2
        th = np.asarray(s.read_region((0, 0), lvl, s.level_dimensions[lvl]).convert("RGB"))
        ys, xs = np.nonzero(th.min(-1) < 200)              # tissue at low res (uint8 test: no big float arrays)
        if len(ys) < 50:
            continue
        ds = s.level_downsamples[lvl]
        for i in rng.choice(len(ys), 12, replace=False):  # 12 random 256 px patches at level 1 (~2 um/px)
            x, y = int(xs[i] * ds), int(ys[i] * ds)
            p = np.asarray(s.read_region((x, y), 1, (256, 256)).convert("RGB")).reshape(-1, 3)
            v = od(p)
            n = np.linalg.norm(v, axis=1)
            sel = n > THR                                  # clearly stained pixels only
            if sel.sum():
                pool.append(np.c_[v[sel] / n[sel, None], p[sel]][rng.permutation(sel.sum())[:1500]])
    P = np.concatenate(pool)
    print(stain, "pixels", len(P), round(time.time() - T0), "s", flush=True)
    km = KMeans(K, n_init=3, random_state=0, batch_size=4096).fit(P[:, :3])
    cl = []
    for k in np.argsort(-np.bincount(km.labels_)):
        m = km.labels_ == k
        c = km.cluster_centers_[k]; c = c / np.linalg.norm(c)
        rgb = np.median(P[m, 3:], 0).astype(int).tolist()
        cl.append({"od_vec": c.round(4).tolist(), "frac": round(m.mean(), 4), "median_rgb": rgb})
    res[stain] = {"n_pixels": len(P), "clusters": cl}
    d.text((5, 15 + row * 65), stain, fill="black")
    for j, c in enumerate(cl):
        d.rectangle([60 + 60 * j, 5 + row * 65, 110 + 60 * j, 55 + row * 65], fill=tuple(c["median_rgb"]))
        d.text((62 + 60 * j, 57 + row * 65 - 12), f"{j}:{c['frac']:.2f}", fill="white")
    print(stain, json.dumps(cl), flush=True)
json.dump(res, open(OUT / "stain_clusters.json", "w"), indent=1)
sw.save(OUT / "stain_swatches.png")
