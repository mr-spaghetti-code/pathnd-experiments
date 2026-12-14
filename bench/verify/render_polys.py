import numpy as np, pandas as pd, openslide, sys, glob
from PIL import Image, ImageDraw
sys.path.insert(0, ".")
import layers as LY
s = pd.read_csv("slides.csv").set_index("blind_id")
COL = np.array([(255, 0, 0), (255, 160, 0), (0, 180, 0), (0, 120, 255), (160, 0, 200)], np.uint8)
for bid in sys.argv[1:]:
    r = s.loc[bid]; sl = openslide.OpenSlide(r.svs); W, H = sl.dimensions
    shape = (int(np.ceil(H / 16)), int(np.ceil(W / 16)))
    masks, _ = LY.rasterise(sorted(glob.glob(f"masks/{bid}/*.annotations")), shape)
    lab = np.full(shape, -1, np.int8)
    for i, c in enumerate(LY.LAYERS):
        if ("layer", c) in masks: lab[masks[("layer", c)]] = i
    ys, xs = np.where(lab >= 0); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    # crop to annotated bbox at 1/16 scale
    th = sl.read_region((int(x0 * 16), int(y0 * 16)), 0, (1, 1))  # touch
    lvl = sl.get_best_level_for_downsample(16); ds = sl.level_downsamples[lvl]
    im = sl.read_region((int(x0 * 16), int(y0 * 16)), lvl, (int((x1 - x0) * 16 / ds), int((y1 - y0) * 16 / ds))).convert("RGB")
    im = im.resize((x1 - x0, y1 - y0))
    a = np.asarray(im).copy(); L = lab[y0:y1, x0:x1]
    # draw only class boundaries so tissue stays visible
    edge = np.zeros_like(L, bool); edge[:-1] |= L[:-1] != L[1:]; edge[:, :-1] |= L[:, :-1] != L[:, 1:]
    for i in range(5):
        sel = edge & (L == i); a[sel] = COL[i]
    out = Image.fromarray(a); d = ImageDraw.Draw(out)
    z = np.load(f"tiles/{bid}_layers.npz"); c = np.load(f"tiles/{bid}.npz")["coords"]
    for (x, y), l in zip(c, z["layer_label"]):
        if l >= 0:
            X, Y = x / 16 - x0, y / 16 - y0; d.rectangle([X, Y, X + 14, Y + 14], fill=tuple(int(v) for v in COL[l]))
    sc = 1800 / max(out.size); out = out.resize((int(out.size[0] * sc), int(out.size[1] * sc)))
    out.save(f"verify/polys_{bid}_{r.region_short}_{r.stain}.png"); print(bid, out.size)
