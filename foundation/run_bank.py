"""Run the foundation intake + QC on a new brain bank, without touching the SEA-AD outputs.

    python foundation/run_bank.py foundation/banks/<bank>            # all slides
    python foundation/run_bank.py foundation/banks/<bank> --limit 20 # first 20, as a smoke test

A bank folder holds:
  manifest.csv  slide_id, donor, region, stain, path  (path relative to the bank folder, or absolute)
  policy.json   allowed mpp / objective, pyramid needs (um/px), QC thresholds, and which stains have
                calibrated colour families (empty list = report no stain burden at all)

Writes into <bank>/out/: intake.csv/.md, qc/*.json, maps/*.npz, overlays/*.png, qc_summary.md.

What carries over from SEA-AD and what doesn't:
  * tissue / folds / tears / pen / focus masks are stain-agnostic intensity rules, so they run as is,
    but their thresholds were proposed on SEA-AD IHC and need a look on each new bank;
  * stain-family burden is only meaningful for stains whose chromogen colours were calibrated
    (stains.json was fitted to SEA-AD AT8/pTDP-43 and 6E10/Iba1). For any other stain the numbers
    are still saved in the QC json but left out of the summary;
  * within-bank outlier flags (3 MAD) need ~20+ slides per stain, so they are skipped below that.
Donor IDs stay in the manifest only; nothing here leaves the machine.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import intake, scan  # noqa: E402


def overlay(out, bid, svs):
    """Thumbnail with tissue outline (green), folds (orange), holes (cyan), pen (magenta), focus points."""
    import openslide
    from PIL import Image
    from scipy import ndimage as ndi
    z = np.load(out / "maps" / f"{bid}.npz")
    shp = tuple(z["mask_shape"]); n = shp[0] * shp[1]
    m = {k: np.unpackbits(z[k])[:n].reshape(shp).astype(bool) for k in ["tissue", "fold", "holes", "pen"]}
    s = openslide.OpenSlide(svs)
    img = np.asarray(s.get_thumbnail((shp[1], shp[0])).convert("RGB").resize((shp[1], shp[0]))).copy()
    edge = m["tissue"] & ~ndi.binary_erosion(m["tissue"], iterations=2)
    for k, c, a in [("fold", (255, 140, 0), .55), ("holes", (0, 200, 220), .55), ("pen", (230, 0, 200), .7)]:
        img[m[k]] = (img[m[k]] * (1 - a) + np.array(c) * a).astype(np.uint8)
    img[edge] = (0, 170, 0)
    f = z["focus"]
    if len(f):
        cut = np.percentile(f[:, 2], 10)
        for x, y, v in f:
            cx, cy = int(x * shp[1]), int(y * shp[0])
            img[max(0, cy - 3):cy + 4, max(0, cx - 3):cx + 4] = (220, 0, 0) if v <= cut else (30, 30, 30)
    (out / "overlays").mkdir(exist_ok=True)
    Image.fromarray(img).save(out / "overlays" / f"{bid}.png")


def mad_flags(df, col, by="stain", k=3.0, min_n=20, log=False):
    flags = pd.Series(False, index=df.index)
    for _, g in df.groupby(by):
        if len(g) < min_n:
            continue
        x = np.log(g[col].astype(float).clip(lower=1e-6)) if log else g[col].astype(float)
        med = x.median(); mad = 1.4826 * (x - med).abs().median()
        if mad > 0:
            flags[g.index] = (x - med).abs() > k * mad
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-overlays", action="store_true")
    a = ap.parse_args()
    bank = a.bank.resolve(); out = bank / "out"
    pol = json.load(open(bank / "policy.json"))
    man = pd.read_csv(bank / "manifest.csv")
    need = {"slide_id", "donor", "region", "stain", "path"}
    if need - set(man.columns):
        sys.exit(f"manifest.csv is missing columns: {sorted(need - set(man.columns))}")
    man["path"] = [p if Path(p).is_absolute() else str(bank / p) for p in man.path]
    if a.limit:
        man = man.head(a.limit)

    print(f"== intake: {len(man)} slides")
    T = intake.run_intake(man, pol, out)
    ok = man[man.slide_id.isin(T[T.status == "pass"].bid)]

    print(f"\n== QC scan: {len(ok)} slides that passed intake")
    scan.configure(out)
    qcs = []
    for r in ok.itertuples():
        try:
            q = scan.scan(r.slide_id, r.path, r.stain, mpp_fallback=pol.get("mpp_fallback"))
            q["region"] = r.region
            qcs.append(q)
            if not a.no_overlays:
                overlay(out, r.slide_id, r.path)
            print(f"{r.slide_id} ok {q['seconds']}s", flush=True)
        except Exception as e:
            print(f"{r.slide_id} FAILED {type(e).__name__}: {e}", flush=True)

    th = pol["qc_thresholds"]
    Q = pd.DataFrame(qcs)
    md = [f"# QC summary: {pol.get('bank', bank.name)}", "",
          f"{len(man)} slides in the manifest, {len(ok)} passed intake, {len(Q)} scanned "
          f"({time.strftime('%Y-%m-%d')}, {scan.VERSION}). Thresholds are the SEA-AD proposals and are unvalidated on this bank.", ""]
    if len(Q):
        Q["fail"] = [", ".join(x for x, bad in [
            ("little tissue", q.tissue_mm2 < th["tissue_mm2_min"]), ("folds", q.fold_frac > th["fold_frac_max"]),
            ("tears/holes", q.hole_frac > th["hole_frac_max"]), ("pen", q.pen_mm2 > th["pen_mm2_max"])] if bad)
            for q in Q.itertuples()]
        Q["focus_outlier"] = mad_flags(Q, "focus_median", log=True)
        n_small = (Q.groupby("stain").size() < 20).sum()
        md += [f"- **Hard-threshold flags:** {(Q.fail != '').sum()} of {len(Q)}",
               f"- **Focus outliers (3 MAD, log scale, per stain):** {int(Q.focus_outlier.sum())}"
               + (f" (skipped for {n_small} stain group(s) with < 20 slides)" if n_small else ""), "",
               "| slide | stain | region | tissue mm² | fold % | holes % | pen mm² | focus median | flags |",
               "|---|---|---|---|---|---|---|---|---|"]
        md += [f"| {q.bid} | {q.stain} | {q.region} | {q.tissue_mm2:.0f} | {100 * q.fold_frac:.1f} | {100 * q.hole_frac:.1f} | "
               f"{q.pen_mm2:.2f} | {q.focus_median} | {q.fail or ('focus outlier' if q.focus_outlier else '')} |"
               for q in Q.itertuples()]
        cal = set(pol.get("calibrated_stains", []))
        unc = sorted(set(Q.stain) - cal)
        md += ["", "## Stain quantification", ""]
        if unc:
            md.append(f"Not reported for {', '.join(unc)}: the colour families in stains.json were fitted to SEA-AD "
                      "IHC and mean nothing for these stains. Calibrate first (stain_calib.py on ~40 slides, then check against "
                      "a reference such as HALO or pathologist scores).")
        Q.drop(columns=["params", "families"], errors="ignore").to_csv(out / "qc_table.csv", index=False)
    (out / "qc_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
