"""Build grey-matter segmentation data from SEA-AD's HALO analysis polygons.

Label: grey matter = union of every HALO analysis polygon on the slide (DLPFC/MTG: cortical layers 1-6;
HIP-MEC: hippocampal subfields + entorhinal/transentorhinal cortex; V1-V2: primary + higher-order
visual cortex), minus NegativeROA. Non-grey = tissue (foundation scan mask) outside those polygons.
The polygons cover only the cortex SEA-AD analysed, not all grey matter on the slide (e.g. side
pieces of DLPFC, other gyri of MTG), so tissue outside them is NOT reliably white matter. The
supervision/evaluation region is therefore `valid` = tissue within the convex hull of the polygons,
dilated by 0.5 mm: mostly the analysed cortex plus the white-matter core it wraps around.
Only slides that passed the layer alignment gate (bench/layers_summary.csv) are used.

Writes segment/data/<bid>.npz at 16 um/px: rgb (H,W,3) uint8, gm, tissue, valid (H,W) bool.
Usage: build_gm.py [--overlay bid,bid,...]
"""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd, openslide
from PIL import Image
ROOT = Path(__file__).resolve().parent
P = ROOT.parents[1]
sys.path.insert(0, str(P / "bench"))
import layers as L  # rasterise() at 1/16, same grid as level 2 of SEA-AD svs

OUT = ROOT / "data"; OUT.mkdir(exist_ok=True)
S = pd.read_csv(P / "bench/slides.csv").merge(pd.read_csv(P / "bench/layers_summary.csv")[["blind_id", "aligned"]], on="blind_id")
S = S[S.aligned]


def build(r):
    files = sorted(glob.glob(str(P / "bench/masks" / r.blind_id / "*.annotations")))
    z = np.load(P / "foundation/out/maps" / f"{r.blind_id}.npz")
    shp = tuple(z["mask_shape"]); n = shp[0] * shp[1]
    tissue = np.unpackbits(z["tissue"])[:n].reshape(shp).astype(bool)
    s = openslide.OpenSlide(r.svs)
    assert s.level_dimensions[2] == (shp[1], shp[0]), "level 2 != mask grid"
    rgb = np.asarray(s.read_region((0, 0), 2, s.level_dimensions[2]).convert("RGB"))
    masks, _ = L.rasterise(files, shp)
    gm = np.zeros(shp, bool)
    for m in masks.values():
        gm |= m
    h, w = shp[0] // 2 * 2, shp[1] // 2 * 2       # 8 -> 16 um/px
    ds = lambda a: a[:h, :w].reshape(h // 2, 2, w // 2, 2, *a.shape[2:])
    rgb16 = ds(rgb).mean((1, 3)).astype(np.uint8)
    gm16 = ds(gm).mean((1, 3)) >= 0.5
    t16 = ds(tissue).mean((1, 3)) >= 0.5
    from scipy.ndimage import binary_dilation
    from scipy.spatial import ConvexHull
    from PIL import ImageDraw
    hull = np.zeros_like(gm16)
    if gm16.sum() > 10:
        yx = np.argwhere(gm16)
        v = yx[ConvexHull(yx).vertices]
        im = Image.new("1", (gm16.shape[1], gm16.shape[0]), 0)
        ImageDraw.Draw(im).polygon([(int(x), int(y)) for y, x in v], fill=1)
        hull = np.asarray(im, bool)
    valid = binary_dilation(hull, iterations=int(500 / 16)) & t16
    np.savez_compressed(OUT / f"{r.blind_id}.npz", rgb=rgb16, gm=gm16 & t16, tissue=t16, valid=valid)
    return rgb16, gm16, t16, valid


def overlay(bid, rgb, gm, t, valid):
    o = rgb.copy().astype(np.float32)
    t = t & valid
    o[gm & t] = o[gm & t] * .6 + np.array([0, 160, 0]) * .4
    o[~gm & t] = o[~gm & t] * .6 + np.array([40, 60, 220]) * .4
    (ROOT / "overlays").mkdir(exist_ok=True)
    Image.fromarray(o.astype(np.uint8)).save(ROOT / "overlays" / f"{bid}.png")


if __name__ == "__main__":
    only = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[1] == "--overlay" else None
    rows = S[S.blind_id.isin(only)] if only else S
    import os
    k, n = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARD", 1))
    rows = rows.iloc[k::n]
    for i, r in enumerate(rows.itertuples()):
        if not only and (OUT / f"{r.blind_id}.npz").exists():
            continue
        try:
            rgb, gm, t, valid = build(r)
            if only:
                overlay(r.blind_id, rgb, gm, t, valid)
            print(r.blind_id, r.region_short, f"gm/valid={(gm & valid).sum() / max(1, valid.sum()):.2f} valid/tissue={valid.sum() / max(1, t.sum()):.2f}", flush=True)
        except Exception as e:
            print(r.blind_id, "FAILED", type(e).__name__, e, flush=True)
