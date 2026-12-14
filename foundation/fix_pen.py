"""scan 0.4 -> 0.4.1 post-fix: the 'pen' mask also caught the scanner's black border bands (dark strips
along the image edge, outside the tissue). Pen components that touch the image border are dropped, and
pen_mm2 is recomputed. Applied in place to out/maps and out/qc, and recorded in each qc json."""
import glob, json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

OUT = Path(__file__).resolve().parent / "out"
n_changed = 0
for f in sorted(glob.glob(str(OUT / "qc/*.json"))):
    q = json.load(open(f))
    if q.get("pen_fix") or "scan 0.4 " not in q["version"]:   # 0.5+ does this inside scan.py
        continue
    mp = OUT / "maps" / f"{q['bid']}.npz"
    z = dict(np.load(mp))
    shp = tuple(z["mask_shape"]); n = shp[0] * shp[1]
    pen = np.unpackbits(z["pen"])[:n].reshape(shp).astype(bool)
    lab, k = ndi.label(pen)
    edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]); edge = edge[edge > 0]
    pen2 = pen & ~np.isin(lab, edge)
    px_mm2 = (q["mpp"] * (q["width"] / shp[1]) / 1000) ** 2
    q["pen_mm2_before_fix"] = q["pen_mm2"]; q["pen_mm2"] = round(float(pen2.sum() * px_mm2), 3)
    q["pen_fix"] = "0.4.1: dropped dark components touching the image border (scanner border bands)"
    q["version"] = q["version"].replace("0.4 ", "0.4.1 ")
    z["pen"] = np.packbits(pen2)
    np.savez_compressed(mp, **z); json.dump(q, open(f, "w"), indent=1)
    n_changed += q["pen_mm2"] != q["pen_mm2_before_fix"]
print("pen masks updated; changed on", n_changed, "slides")
