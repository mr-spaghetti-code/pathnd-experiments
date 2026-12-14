"""Thumbnails, Reinhard colour statistics, and stain normalisation (SOW Module 4, first pass).

For every slide:
  * a 480 px thumbnail (out/thumbs/<bid>.jpg);
  * Reinhard statistics: mean and std of each LAB channel over tissue pixels (out/colour_stats.csv).
Then, per stain:
  * the reference slide is the one whose statistics sit closest to the stain's cohort median (a
    stand-in until a neuropathologist nominates one, as the SOW asks);
  * every thumbnail is normalised to that reference (out/thumbs_norm/<bid>.jpg);
  * colour drift across scan batches (scanner date, by month) is measured before and after
    normalisation, as the spread of slide mean colour between batches (out/normalisation.md).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, openslide
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
for d in ("thumbs", "thumbs_norm", "figs"):
    (OUT / d).mkdir(exist_ok=True)
slides = pd.read_csv(ROOT.parent / "bench/slides.csv")
intake = pd.read_csv(OUT / "intake.csv").set_index("bid")


def rgb2lab(rgb):
    """sRGB uint8 (N,3) -> CIE LAB (N,3), D65."""
    c = rgb.astype(np.float32) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def lab2rgb(lab):
    fy = (lab[:, 0] + 16) / 116; fx = fy + lab[:, 1] / 500; fz = fy - lab[:, 2] / 200
    f = np.stack([fx, fy, fz], 1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883], np.float32)
    Minv = np.linalg.inv(np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32))
    c = xyz @ Minv.T
    c = np.where(c > 0.0031308, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055, 12.92 * c)
    return (np.clip(c, 0, 1) * 255).astype(np.uint8)


rows, cache = [], {}
for _, r in slides.iterrows():
    s = openslide.OpenSlide(r.svs)
    im = s.get_thumbnail((480, 480)).convert("RGB")
    im.save(OUT / "thumbs" / f"{r.blind_id}.jpg", quality=82)
    a = np.asarray(im).reshape(-1, 3)
    mn = a.min(1); glass = np.percentile(mn, 95)
    t = mn < glass - 7
    lab = rgb2lab(a[t]) if t.sum() > 100 else rgb2lab(a)
    rows.append(dict(bid=r.blind_id, stain=r.stain, region=r.region_short, scan_date=intake.loc[r.blind_id, "scan_date"],
                     **{f"{k}_mean": float(lab[:, i].mean()) for i, k in enumerate("Lab")},
                     **{f"{k}_std": float(lab[:, i].std()) for i, k in enumerate("Lab")}))
C = pd.DataFrame(rows)
C["month"] = pd.to_datetime(C.scan_date, format="%m/%d/%y", errors="coerce").dt.to_period("M").astype(str)
C.to_csv(OUT / "colour_stats.csv", index=False)

md = ["# Stain normalisation and scan-batch colour drift", "",
      "Reinhard normalisation (match each slide's tissue LAB mean and std to a reference slide). The reference",
      "for each stain is the slide closest to the cohort median. That is a placeholder: the SOW has a",
      "neuropathologist nominate the reference.", "",
      "**How to read the tables:** the *before* row is the real finding: how much the average slide colour drifts",
      "between scan batches (months). Reinhard matches every slide's mean colour to the reference, so the *after*",
      "row is close to zero by construction. That proves the code works, not that the biology survives. The",
      "real test, still to do, is whether marker measurements still agree with HALO after normalisation.", ""]
refs = {}
for stain in ["AT", "I6"]:
    D = C[C.stain == stain]
    cols = [f"{k}_{m}" for k in "Lab" for m in ("mean", "std")]
    z = (D[cols] - D[cols].median()) / D[cols].std()
    ref = D.iloc[int(np.argmin((z ** 2).sum(1).values))]
    refs[stain] = ref.bid
    mu_r = np.array([ref[f"{k}_mean"] for k in "Lab"]); sd_r = np.array([ref[f"{k}_std"] for k in "Lab"])
    after = []
    for _, r in D.iterrows():
        im = np.asarray(Image.open(OUT / "thumbs" / f"{r.bid}.jpg").convert("RGB"))
        a = im.reshape(-1, 3); mn = a.min(1); glass = np.percentile(mn, 95); t = mn < glass - 7
        mu = np.array([r[f"{k}_mean"] for k in "Lab"]); sd = np.array([r[f"{k}_std"] for k in "Lab"])
        lab = rgb2lab(a)
        lab_n = np.where(t[:, None], (lab - mu) / np.maximum(sd, 1e-3) * sd_r + mu_r, lab)
        out = lab2rgb(lab_n.astype(np.float32)).reshape(im.shape)
        Image.fromarray(out).save(OUT / "thumbs_norm" / f"{r.bid}.jpg", quality=82)
        after.append(rgb2lab(out.reshape(-1, 3)[t]).mean(0) if t.sum() > 100 else mu)
    after = np.array(after)
    # batch drift: spread (std) of per-batch median colour across scan months with >= 5 slides
    D = D.assign(La=after[:, 0], aa=after[:, 1], ba=after[:, 2])
    big = D.groupby("month").filter(lambda g: len(g) >= 5)
    nb = big.month.nunique()
    before = big.groupby("month")[["L_mean", "a_mean", "b_mean"]].median().std()
    aft = big.groupby("month")[["La", "aa", "ba"]].median().std()
    md += [f"## {stain}: reference slide `{ref.bid}` ({ref.region})", "",
           f"{len(D)} slides in {D.month.nunique()} scan months; {nb} months have at least 5 slides.", "",
           "| between-batch spread of median colour | L (lightness) | a (green-red) | b (blue-yellow) |", "|---|---|---|---|",
           f"| before normalisation | {before.L_mean:.2f} | {before.a_mean:.2f} | {before.b_mean:.2f} |",
           f"| after Reinhard (≈0 by construction) | {aft.La:.2f} | {aft.aa:.2f} | {aft.ba:.2f} |", ""]
    # contact sheet: 2 rows (before / after) x 8 slides from different months
    pick = D.sort_values("month").groupby("month").head(1).head(8)
    sheet = Image.new("RGB", (8 * 160, 2 * 130 + 20), "white")
    for i, (_, r) in enumerate(pick.iterrows()):
        for j, folder in enumerate(("thumbs", "thumbs_norm")):
            im = Image.open(OUT / folder / f"{r.bid}.jpg"); im.thumbnail((156, 126))
            sheet.paste(im, (i * 160 + 2, j * 130 + 2))
    fn = f"norm_sheet_{stain}.jpg"; sheet.save(OUT / "figs" / fn, quality=85)
    md += [f"Top row: one slide per scan month, as scanned. Bottom row: after normalisation.", "", f"![{stain} normalisation](/fig/{fn})", ""]
json.dump(refs, open(OUT / "norm_refs.json", "w"))
(OUT / "normalisation.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
