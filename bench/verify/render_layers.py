"""Render sampled tiles coloured by layer label on the slide thumbnail + labelled tile crops."""
import numpy as np, pandas as pd, openslide, sys
from PIL import Image, ImageDraw
s = pd.read_csv("slides.csv"); L = pd.read_csv("layers_summary.csv")
al = L[(L.aligned == True) & (L.layers == 5)].merge(s[["blind_id", "region_short", "stain", "svs"]], on="blind_id")
COL = [(255, 0, 0), (255, 160, 0), (0, 180, 0), (0, 120, 255), (160, 0, 200)]
NAMES = ["L1", "L2", "L3", "L4", "L5-6"]
pick = pd.concat([al[(al.region_short == r) & (al.stain == st)].sample(1, random_state=1) for r in ("DLPFC", "MTG") for st in ("AT", "I6")])
for r in pick.itertuples():
    sl = openslide.OpenSlide(r.svs); z = np.load(f"tiles/{r.blind_id}_layers.npz"); c = np.load(f"tiles/{r.blind_id}.npz")["coords"]
    lab = z["layer_label"]
    W, H = sl.dimensions; sc = 2000 / max(W, H)
    th = sl.get_thumbnail((int(W * sc), int(H * sc))).convert("RGB"); d = ImageDraw.Draw(th)
    for (x, y), l in zip(c, lab):
        d.rectangle([x * sc, y * sc, (x + 224) * sc, (y + 224) * sc], outline=COL[l] if l >= 0 else (90, 90, 90), width=3 if l >= 0 else 1)
    for i, n in enumerate(NAMES):
        d.rectangle([10, 10 + 30 * i, 35, 35 + 30 * i], fill=COL[i]); d.text((42, 18 + 30 * i), n, fill=(0, 0, 0))
    th.save(f"verify/layers_{r.blind_id}_{r.region_short}_{r.stain}_overview.png")
    # crops: up to 4 tiles per layer, 448px context with tile box in the centre
    grid = Image.new("RGB", (5 * 4 * 160, 160 + 20), "white"); gd = ImageDraw.Draw(grid)
    k = 0
    for li in range(5):
        for i in np.where(lab == li)[0][:4]:
            x, y = c[i]
            im = sl.read_region((int(x) - 112, int(y) - 112), 0, (448, 448)).convert("RGB")
            ImageDraw.Draw(im).rectangle([112, 112, 336, 336], outline=COL[li], width=6)
            grid.paste(im.resize((160, 160)), (k * 160, 20)); gd.text((k * 160 + 4, 4), f"{NAMES[li]} f={z['layer_frac'][i, li]:.2f}", fill=(0, 0, 0)); k += 1
    grid.save(f"verify/layers_{r.blind_id}_{r.region_short}_{r.stain}_tiles.png")
    print(r.blind_id, r.region_short, r.stain, np.bincount(lab[lab >= 0], minlength=5))
