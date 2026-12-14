"""Module 4 write-back: per-slide annotation documents in the large_image / HistomicsUI format,
so QC results can be loaded into BDSA (the Brain Digital Slide Archive) as overlay layers.

For each slide, out/bdsa/<bid>.json holds three annotation documents:
  1. "QC: focus samples": point elements, red where the patch is in the slide's lowest 10 % for focus.
  2. "QC: artifacts": rectangles over fold, pen and tear blobs (bounding boxes).
  3. "Marker burden + ROIs": a griddata heatmap of the primary marker (AT8 or 6E10) on a 256 um
     grid, plus the proposed spatial-omics ROIs as rectangles.
Coordinates are level-0 pixels, as the large_image annotation schema expects.

I could not test this against a live BDSA instance. It follows the published schema (element types
point / rectangle / griddata), and the upload is one POST per document to
/api/v1/annotation?itemId=<item>.
"""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"; (OUT / "bdsa").mkdir(exist_ok=True)
C = json.load(open(OUT / "cohort.json"))
VERSION = C["version"]


def boxes(mask, sx, sy, min_px=4):
    lab, n = ndi.label(mask)
    out = []
    for sl in ndi.find_objects(lab):
        if sl is None:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        if (y1 - y0) * (x1 - x0) >= min_px:
            out.append(((x0 + x1) / 2 * sx, (y0 + y1) / 2 * sy, (x1 - x0) * sx, (y1 - y0) * sy))
    return out


n = 0
for row in C["slides"]:
    bid = row["bid"]
    qc = json.load(open(OUT / "qc" / f"{bid}.json")); z = np.load(OUT / "maps" / f"{bid}.npz")
    W, H = qc["width"], qc["height"]; shp = tuple(z["mask_shape"]); npx = shp[0] * shp[1]
    un = lambda k: np.unpackbits(z[k])[:npx].reshape(shp).astype(bool)
    sx, sy = W / shp[1], H / shp[0]
    foc = z["focus"]; lo = np.percentile(foc[:, 2], 10) if len(foc) else 0
    d_focus = {"name": "QC: focus samples", "description": f"{VERSION}; Laplacian variance on 512 px patches",
               "elements": [{"type": "point", "center": [float(fx * W), float(fy * H), 0],
                             "lineColor": "rgb(224,49,49)" if v <= lo else "rgb(55,178,77)", "label": {"value": f"focus {v:.0f}"}}
                            for fx, fy, v in foc]}
    els = []
    for kind, col in [("fold", "rgb(250,150,0)"), ("pen", "rgb(150,0,200)"), ("holes", "rgb(230,40,40)")]:
        for cx, cy, w, h in boxes(un(kind), sx, sy):
            els.append({"type": "rectangle", "center": [cx, cy, 0], "width": w, "height": h, "rotation": 0,
                        "lineColor": col, "lineWidth": 2, "label": {"value": kind}})
    d_art = {"name": "QC: artifacts", "description": f"{VERSION}; bounding boxes of detected blobs", "elements": els}
    fams = [str(f) for f in z["families"]]; prim = C["marker_family"][row["stain"]][0]
    pos = z["pos_frac"][fams.index(prim)].astype(np.float32)
    f = 4                                                    # 64 um -> 256 um cells keeps each file small
    pos = pos[: pos.shape[0] // f * f, : pos.shape[1] // f * f].reshape(pos.shape[0] // f, f, pos.shape[1] // f, f).mean((1, 3))
    gh, gw = pos.shape
    g = float(z["grid_um"]) * f / qc["mpp"]                  # cell size in level-0 px
    els = [{"type": "griddata", "interpretation": "heatmap", "gridWidth": int(gw), "origin": [0, 0, 0], "dx": g, "dy": g,
            "values": [round(float(v), 4) for v in pos.ravel()], "radius": float(g),
            "colorRange": ["rgba(255,255,255,0)", "rgba(220,30,30,0.8)"], "rangeValues": [0, float(np.percentile(pos[pos > 0], 99)) if (pos > 0).any() else 1]}]
    for i, R in enumerate(row["rois"]):
        x0, y0, x1, y1 = R["box"]
        els.append({"type": "rectangle", "center": [(x0 + x1) / 2 * W, (y0 + y1) / 2 * H, 0], "width": (x1 - x0) * W, "height": (y1 - y0) * H,
                    "rotation": 0, "lineColor": "rgb(245,159,0)", "lineWidth": 4, "label": {"value": f"ROI {i + 1}: {R['why']}"}})
    d_burden = {"name": f"Marker burden ({C['marker_names'][row['stain']][0]}) + ROIs", "description": f"{VERSION}; fraction positive per 256 um cell", "elements": els}
    json.dump([d_focus, d_art, d_burden], open(OUT / "bdsa" / f"{bid}.json", "w"))
    n += 1
print(n, "slides exported to out/bdsa/")
