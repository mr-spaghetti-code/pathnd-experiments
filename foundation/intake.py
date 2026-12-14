"""Stage 1 / Module 1: slide intake and integrity checks.

For every slide, without reading the whole image:
  * the file opens, and its format and vendor are recorded;
  * the pyramid has the levels downstream steps need (full resolution plus a ~4x and ~16x level);
  * the resolution is what the policy expects (0.50 um/px, 20x objective, within 5 %);
  * nine spread-out 256 px tiles at full resolution decode without error, so the file is not
    truncated and has no corrupt tile blocks;
  * acquisition metadata is extracted: scanner date, objective, um/px, dimensions, compression.
Slides failing a hard check would be quarantined with the reason. Here they are only listed.

Writes out/intake.csv and out/intake.md.

Other banks: run_intake(manifest, policy, out_dir) takes a manifest with columns slide_id, stain,
region, path and a policy dict (see banks/*/policy.json). mpp and objective may be lists of allowed
values (e.g. a bank that scans at both 20x and 40x); pyramid needs are given in um/px (need_um).
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, openslide

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
# SEA-AD policy. need_um = 4x and 16x of 0.5016 um/px, so the check is the same as the old downsample one.
POLICY = dict(mpp=[0.5016], mpp_tol=0.05, objective=["20"], need_um=[2.0064, 8.0256], level_tol=0.1)


def check_slide(path, policy):
    rec, fails = {}, []
    if not Path(path).exists():
        return dict(status="quarantine", reasons=f"file not found: {path}")
    try:
        s = openslide.OpenSlide(path)
        p = s.properties
        mpp = float(p.get("openslide.mpp-x", "nan"))
        rec.update(vendor=p.get("openslide.vendor"), width=s.dimensions[0], height=s.dimensions[1], levels=s.level_count,
                   downsamples=";".join(f"{d:.1f}" for d in s.level_downsamples), mpp=mpp,
                   objective=p.get("openslide.objective-power") or p.get("aperio.AppMag"),
                   scan_date=p.get("aperio.Date"), compression=p.get("tiff.Compression", p.get("aperio.ImageID", "")) or "",
                   file_gb=round(Path(path).stat().st_size / 1e9, 2))
        if not any(abs(mpp - m) <= policy["mpp_tol"] * m for m in policy["mpp"]):
            fails.append(f"mpp {mpp}")
        if str(rec["objective"]) not in [str(o) for o in policy["objective"]]:
            fails.append(f"objective {rec['objective']}")
        for u in policy["need_um"]:
            if not any(abs(d * mpp - u) / u < policy["level_tol"] for d in s.level_downsamples):
                fails.append(f"no ~{u:g} um/px level")
        W, H = s.dimensions
        bad = 0
        for fx in (0.2, 0.5, 0.8):
            for fy in (0.2, 0.5, 0.8):
                try:
                    a = np.asarray(s.read_region((int(fx * W), int(fy * H)), 0, (256, 256)))
                    if a.shape != (256, 256, 4):
                        bad += 1
                except openslide.OpenSlideError:
                    bad += 1
        if bad:
            fails.append(f"{bad}/9 tiles unreadable")
        rec["probe_tiles_ok"] = 9 - bad
    except Exception as e:
        fails.append(f"cannot open: {type(e).__name__}")
    rec["status"] = "pass" if not fails else "quarantine"
    rec["reasons"] = "; ".join(fails)
    return rec


def run_intake(manifest, policy, out_dir, id_col="slide_id", path_col="path", region_col="region"):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    for _, r in manifest.iterrows():
        rows.append(dict(bid=r[id_col], stain=r.stain, region=r[region_col], **check_slide(r[path_col], policy)))
    cols = ["bid", "stain", "region", "vendor", "width", "height", "levels", "downsamples", "mpp", "objective",
            "scan_date", "compression", "file_gb", "probe_tiles_ok", "status", "reasons"]
    T = pd.DataFrame(rows).reindex(columns=cols)   # same columns even when every slide fails to open
    T.to_csv(out_dir / "intake.csv", index=False)
    n_q = (T.status != "pass").sum()
    md = ["# Slide intake and integrity", "",
          f"{len(T)} slides checked in {time.time() - t0:.0f} s. Policy: {' or '.join(str(m) for m in policy['mpp'])} µm/px ±{int(policy['mpp_tol'] * 100)}%, "
          f"{' or '.join(str(o) for o in policy['objective'])}× objective, pyramid levels at ~{' and ~'.join(f'{u:.0f} µm/px' for u in policy['need_um'])}, 9 probe tiles decode.", "",
          f"- **Pass:** {len(T) - n_q}", f"- **Quarantine:** {n_q}", ""]
    if T.scan_date.notna().any():
        md.append(f"- Scanner dates span {T.scan_date.dropna().min()} … {T.scan_date.dropna().max()} (as written by the scanner, MM/DD/YY)")
    if "file_gb" in T and T.file_gb.notna().any():
        md += [f"- Total size: {T.file_gb.sum():.1f} GB, median {T.file_gb.median():.2f} GB per slide",
               f"- Median slide size: {(T.width * T.mpp).median() / 1000:.1f} × {(T.height * T.mpp).median() / 1000:.1f} mm", ""]
    if n_q:
        md += ["| slide | reasons |", "|---|---|"] + [f"| {r.bid} | {r.reasons} |" for r in T[T.status != "pass"].itertuples()]
    (out_dir / "intake.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return T


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    run_intake(pd.read_csv(ROOT.parent / "bench/slides.csv"), POLICY, out,
               id_col="blind_id", path_col="svs", region_col="region_short")
