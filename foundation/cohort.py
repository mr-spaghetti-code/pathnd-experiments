"""Cohort step: marker identity, HALO validation, proposed QC thresholds, flags, and ROI ranking.

Reads out/qc/*.json and out/maps/*.npz from scan.py. Writes:
  out/cohort.json      table for the explorer (no donor IDs; donors are hashed)
  out/validation.md    which chromogen is which marker, and agreement with HALO quantification
  out/calibration.md   QC metric distributions with proposed thresholds, for neuropathologist sign-off
  out/figs/*.png       histograms used by calibration.md

Rules, fixed before looking at the outcomes:
  * Marker identity: for each stain, each chromogen channel is matched to the HALO marker whose
    slide-level percent-positive area it tracks best (within-region Spearman, grey-matter HALO).
  * Proposed QC thresholds (to be confirmed by a neuropathologist, not used to reject slides):
      focus:   slide median Laplacian variance below cohort median - 3 MAD (log scale), per stain
      tissue:  under 20 mm^2 of tissue
      folds:   over 5 % of tissue;   tears: over 5 % of tissue;   pen: over 2 mm^2
    plus "outlier" flags for any metric beyond 3 MAD from its stain x region median.
  * ROIs: square windows (Visium-sized 6.5 mm by default) slid over the 64 um grid, scored by
    mean marker-1 burden x tissue fraction x (1 - artifact fraction); the top 3 non-overlapping
    windows per slide.
"""
import glob, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import uniform_filter
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"; (OUT / "figs").mkdir(exist_ok=True)
BENCH = ROOT.parent / "bench"
NS = ROOT.parent / "neurostage"
slides = pd.read_csv(BENCH / "slides.csv").set_index("blind_id")
REGIONS = ["DLPFC", "MTG", "HIP-MEC", "V1-V2"]
RMAP = {"DLPFC": ["DFC"], "MTG": ["MTG"], "HIP-MEC": ["HIP", "MEC"], "V1-V2": ["V1C", "ESOC"]}
HALO_MARKERS = {"AT": {"AT8": "percent AT8 positive area", "pTDP-43": "percent pTDP43 positive area"},
                "I6": {"6E10 (amyloid)": "percent 6e10 positive area", "Iba1 (microglia)": "percent Iba1 positive area"}}
ROI_MM = 6.5
THR = dict(tissue_mm2_min=20, fold_frac_max=0.05, hole_frac_max=0.05, pen_mm2_max=2.0, focus_mad=3.0, outlier_mad=3.0)

qcs = {Path(f).stem: json.load(open(f)) for f in glob.glob(str(OUT / "qc/*.json"))}
bids = sorted(qcs)
print(len(bids), "slides scanned")


def halo():
    out = []
    for f in sorted(glob.glob(str(NS / "sealed/halo/*_all-values_*.csv"))):
        d = pd.read_csv(f); out.append(d[d["analysis region"] == "Grey matter"])
    return pd.concat(out)


def within_region_spearman(y, p, reg):
    v = []
    for R in REGIONS:
        m = (reg == R) & np.isfinite(y) & np.isfinite(p)
        if m.sum() > 5:
            v.append(spearmanr(y[m], p[m]).statistic)
    return float(np.mean(v)), v


def donor_boot(y, p, reg, donors, B=1000, seed=0):
    rng = np.random.default_rng(seed); ud = np.unique(donors); idx = {d: np.nonzero(donors == d)[0] for d in ud}
    vals = []
    for _ in range(B):
        ii = np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])
        vals.append(within_region_spearman(y[ii], p[ii], reg[ii])[0])
    return np.nanpercentile(vals, [2.5, 97.5])


# ---------------- marker identity and HALO validation ----------------
H = halo()
val_lines = ["# Validation: colour deconvolution vs the lab's HALO quantification", "",
             "Each slide's chromogen channels (from `scan.py`) are compared with SEA-AD's published HALO",
             "grey-matter measurements for the same donor and region. Scores are Spearman correlations computed",
             "**within each brain region** and then averaged (so scan batches can't drive them), with 95% CIs from",
             "a donor bootstrap. My maps cover all tissue (grey and white matter); HALO covers grey matter only.", ""]
marker_names, assign, marker_family = {}, {}, {}
from itertools import permutations
for stain in ["AT", "I6"]:
    B = [b for b in bids if qcs[b]["stain"] == stain]
    reg = np.array([slides.loc[b, "region_short"] for b in B]); don = np.array([slides.loc[b, "donor"] for b in B])
    fams = list(qcs[B[0]]["families"])
    feats = {f: np.array([qcs[b]["family_frac"][f] for b in B]) for f in fams}
    feats["all strong stain (mean OD)"] = np.array([qcs[b]["mean_od"] for b in B])
    hv = {}
    for name, col in HALO_MARKERS[stain].items():
        y = []
        for b in B:
            h = H[(H["Donor ID"] == slides.loc[b, "donor"]) & (H["brain region"].isin(RMAP[slides.loc[b, "region_short"]]))]
            y.append(h[col].clip(lower=0).mean() if len(h) else np.nan)
        hv[name] = np.array(y, float)
    val_lines += [f"## {stain} slides ({len(B)} slides, {len(np.unique(don))} donors)", "",
                  "| my colour family (% of tissue) | " + " | ".join(f"vs HALO {n}" for n in hv) + " |", "|---" * (len(hv) + 1) + "|"]
    R = {}
    for fn, x in feats.items():
        cells = []
        for n, y in hv.items():
            r, _ = within_region_spearman(y, x, reg); lo, hi = donor_boot(y, x, reg, don, B=400)
            R[(fn, n)] = (r, lo, hi); cells.append(f"{r:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        val_lines.append(f"| {fn.replace('_', ' ')} | " + " | ".join(cells) + " |")
    mk = list(hv)
    best = max(permutations(fams, 2), key=lambda p: R[(p[0], mk[0])][0] + R[(p[1], mk[1])][0])
    assign[stain] = {best[0]: mk[0], best[1]: mk[1]}
    marker_family[stain] = list(best)
    marker_names[stain] = mk
    weak = [m for m, f in zip(mk, best) if R[(f, m)][0] < 0.5]
    val_lines += ["", f"**Assignment (best one-to-one match):** {best[0].replace('_', ' ')} = **{mk[0]}** "
                  f"(rho {R[(best[0], mk[0])][0]:+.2f}), {best[1].replace('_', ' ')} = **{mk[1]}** (rho {R[(best[1], mk[1])][0]:+.2f})."] + ([f"_Weak match for {', '.join(weak)}: no colour family tracks it well (rho < 0.5), so treat that channel as unresolved._"] if weak else []) + [""]
val_lines += ["## Resolution check", "", "Stain maps are computed at 8 µm/px. On 23 slides also scanned at 4 µm/px, the rank order of slides",
              "agrees closely (Spearman 0.98 for dark blue, 0.97 for brown, 0.94 for light blue). Absolute percentages are",
              "2–4× lower at 8 µm because small deposits blur below the strong-stain threshold, so use these numbers to",
              "**rank and compare** slides, not as absolute % area.", ""]
(OUT / "validation.md").write_text("\n".join(val_lines) + "\n")
print("\n".join(val_lines))


# ---------------- QC flags and calibration report ----------------
def mad_z(x, groups):
    z = np.full(len(x), np.nan)
    for g in np.unique(groups):
        m = groups == g
        med = np.nanmedian(x[m]); mad = max(np.nanmedian(np.abs(x[m] - med)) * 1.4826, 0.05)
        z[m] = (x[m] - med) / mad
    return z


T = pd.DataFrame([{**{k: qcs[b][k] for k in ("tissue_mm2", "fold_frac", "hole_frac", "pen_mm2", "focus_median", "focus_p10")},
                   "bid": b, "stain": qcs[b]["stain"], "region": slides.loc[b, "region_short"]} for b in bids])
grp = (T.stain + "|" + T.region).values
lf = np.log(T.focus_median.astype(float).clip(lower=1))
T["focus_z"] = mad_z(lf.values, T.stain.values)
flags = {b: [] for b in bids}
for i, r in T.iterrows():
    f = flags[r.bid]
    if r.focus_z < -THR["focus_mad"]:
        f.append(dict(name="blurry", level="bad", why=f"focus {r.focus_median:.0f} is {-r.focus_z:.1f} MAD below the stain median"))
    if r.tissue_mm2 < THR["tissue_mm2_min"]:
        f.append(dict(name="little tissue", level="bad", why=f"{r.tissue_mm2:.0f} mm² < {THR['tissue_mm2_min']}"))
    if r.fold_frac > THR["fold_frac_max"]:
        f.append(dict(name="folds", level="bad", why=f"{100 * r.fold_frac:.1f}% of tissue"))
    if r.hole_frac > THR["hole_frac_max"]:
        f.append(dict(name="tears", level="bad", why=f"{100 * r.hole_frac:.1f}% of tissue"))
    if r.pen_mm2 > THR["pen_mm2_max"]:
        f.append(dict(name="pen ink", level="bad", why=f"{r.pen_mm2:.1f} mm²"))
for col in ["tissue_mm2", "fold_frac", "hole_frac"]:
    z = mad_z(np.log1p(T[col].values.astype(float) * (100 if "frac" in col else 1)), grp)
    for b, zz in zip(T.bid, z):
        if abs(zz) > THR["outlier_mad"] and not any(x["level"] == "bad" and col.split("_")[0][:4] in x["name"] for x in flags[b]):
            flags[b].append(dict(name=f"{col.split('_')[0]} outlier", level="warn", why=f"{zz:+.1f} MAD vs {T.loc[T.bid == b, 'stain'].item()} {T.loc[T.bid == b, 'region'].item()} slides"))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
figs = []
for col, lab, thr, logx in [("focus_median", "focus (median Laplacian variance)", None, True), ("tissue_mm2", "tissue area (mm²)", THR["tissue_mm2_min"], False),
                            ("fold_frac", "fold fraction of tissue", THR["fold_frac_max"], False), ("hole_frac", "tear/hole fraction", THR["hole_frac_max"], False),
                            ("pen_mm2", "pen ink (mm²)", THR["pen_mm2_max"], False)]:
    fig, ax = plt.subplots(figsize=(6, 2.4))
    for st, c in [("AT", "#d9480f"), ("I6", "#1c7ed6")]:
        x = T[T.stain == st][col].astype(float).values
        if logx:
            x = np.log10(x.clip(min=1))
        ax.hist(x, bins=40, alpha=.6, color=c, label=st)
        if col == "focus_median":
            lx = np.log(T[T.stain == st].focus_median.astype(float).clip(lower=1)); med = np.median(lx); mad = np.median(np.abs(lx - med)) * 1.4826
            ax.axvline((med - THR["focus_mad"] * mad) / np.log(10), color=c, ls="--")
    if thr is not None:
        ax.axvline(thr, color="k", ls="--")
    ax.set_xlabel(("log10 " if logx else "") + lab); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fn = f"qc_{col}.png"; fig.savefig(OUT / "figs" / fn, dpi=110); plt.close(fig); figs.append((lab, fn))

nf = sum(1 for b in bids if any(x["level"] == "bad" for x in flags[b])); nw = sum(1 for b in bids if flags[b] and not any(x["level"] == "bad" for x in flags[b]))
cal = ["# QC calibration sheet", "",
       f"{len(bids)} slides scanned by `scan.py` ({qcs[bids[0]]['version']}). The thresholds below are **proposals**: the",
       "SOW asks for a neuropathologist to calibrate them on a seed set before any slide is rejected. Use the",
       "*QC sign-off* box on each slide page to record pass / borderline / fail. The sign-offs are saved to",
       "`explorer/qc_verdicts.jsonl`, and this sheet can then report agreement.", "",
       f"- Slides failing at least one proposed threshold: **{nf}**", f"- Slides that are only cohort outliers: **{nw}**",
       f"- Clean: **{len(bids) - nf - nw}**", "",
       "| check | proposed rule | slides flagged |", "|---|---|---|"]
for name, rule in [("blurry", f"median focus < stain median − {THR['focus_mad']} MAD (log scale)"), ("little tissue", f"< {THR['tissue_mm2_min']} mm²"),
                   ("folds", f"> {100 * THR['fold_frac_max']:.0f}% of tissue"), ("tears", f"> {100 * THR['hole_frac_max']:.0f}% of tissue"), ("pen ink", f"> {THR['pen_mm2_max']} mm²")]:
    cal.append(f"| {name} | {rule} | {sum(1 for b in bids if any(x['name'] == name for x in flags[b]))} |")
cal += ["", "Notes for the reviewer:",
        "- **Tears** counts every glass gap fully enclosed by tissue. That includes real tears but also natural gaps (sulci",
        "  pressed shut, ventricles, vessels), so this rule needs the most expert input.",
        "- **Pen ink** v0.4.1 ignores dark bands touching the image edge (the scanner's border), which v0.4 counted as ink.",
        "- **Folds** found none above 5%, so the fold rule (2× darker than the slide's darkest 5% of tissue) is probably too strict.",
        ""] + [f"### {lab}\n\n![{lab}](/fig/{fn})\n" for lab, fn in figs]
vfile = ROOT / "explorer/qc_verdicts.jsonl"
if vfile.exists():
    V = [json.loads(l) for l in open(vfile)]
    last = {}
    for v in V:
        last[(v["reviewer"], v["bid"])] = v
    rows = [(v["verdict"], bool(any(x["level"] == "bad" for x in flags.get(v["bid"], [])))) for v in last.values()]
    if rows:
        cal += ["## Agreement with sign-offs so far", "", "| reviewer verdict | pipeline flagged | pipeline clean |", "|---|---|---|"]
        for verdict in ["pass", "borderline", "fail"]:
            cal.append(f"| {verdict} | {sum(1 for a, f in rows if a == verdict and f)} | {sum(1 for a, f in rows if a == verdict and not f)} |")
(OUT / "calibration.md").write_text("\n".join(cal) + "\n")


# ---------------- ROIs ----------------
def rois(b):
    z = np.load(OUT / "maps" / f"{b}.npz")
    g = int(z["grid_um"]); pos = z["pos_frac"].astype(np.float32); tis = z["tis_frac"].astype(np.float32)
    shp = tuple(z["mask_shape"]); n = shp[0] * shp[1]
    art = (np.unpackbits(z["fold"])[:n] | np.unpackbits(z["pen"])[:n]).reshape(shp).astype(np.float32)
    gh, gw = tis.shape
    # artifact mask (8 um grid) resampled to the 64 um grid
    yy = (np.arange(gh) + .5) / gh * shp[0]; xx = (np.arange(gw) + .5) / gw * shp[1]
    art_g = art[np.clip(yy.astype(int), 0, shp[0] - 1)][:, np.clip(xx.astype(int), 0, shp[1] - 1)]
    win = int(round(ROI_MM * 1000 / g))
    if gh < win or gw < win:
        win = min(gh, gw)
    fams = list(z["families"]); prim = marker_family[qcs[b]["stain"]][0]; ch = fams.index(prim)
    burden = uniform_filter(pos[ch] * tis, win, mode="constant")
    tfrac = uniform_filter(tis, win, mode="constant"); afrac = uniform_filter(art_g, win, mode="constant")
    score = burden * np.clip(tfrac, 0, 1) ** 0.5 * (1 - afrac) * (tfrac > 0.5)
    out = []; s = score.copy()
    for _ in range(3):
        k = np.unravel_index(np.argmax(s), s.shape)
        if s[k] <= 0:
            break
        cy, cx = k; y0, x0 = max(0, cy - win // 2), max(0, cx - win // 2)
        out.append(dict(box=[round(x0 / gw, 4), round(y0 / gh, 4), round(min(gw, x0 + win) / gw, 4), round(min(gh, y0 + win) / gh, 4)],
                        score=float(s[k] / max(score.max(), 1e-9)), size_mm=ROI_MM,
                        why=f"{100 * burden[k] / max(tfrac[k], 1e-6):.1f}% {assign[qcs[b]['stain']][prim]}+, {100 * tfrac[k]:.0f}% tissue, {100 * afrac[k]:.0f}% artefact"))
        s[max(0, cy - win):cy + win, max(0, cx - win):cx + win] = 0   # no overlap
    return out


V = {}
vfile = ROOT / "explorer/qc_verdicts.jsonl"
if vfile.exists():
    for l in open(vfile):
        v = json.loads(l); V[v["bid"]] = V.get(v["bid"], 0) + 1
rows = []
for b in bids:
    q = qcs[b]; mf = marker_family[q["stain"]]
    rows.append(dict(bid=b, region=slides.loc[b, "region_short"], stain=q["stain"],
                     donor_hash=hashlib.sha1(slides.loc[b, "donor"].encode()).hexdigest()[:8],
                     tissue_mm2=q["tissue_mm2"], focus_median=q["focus_median"], fold_frac=q["fold_frac"], hole_frac=q["hole_frac"],
                     pen_mm2=q["pen_mm2"], m1=q["family_frac"][mf[0]], m2=q["family_frac"][mf[1]],
                     flags=flags[b], rois=rois(b), verdicts=V.get(b, 0)))
json.dump(dict(version=qcs[bids[0]]["version"], slides=rows, thresholds=THR, marker_names=marker_names, marker_family=marker_family,
               roi_n=sum(len(r["rois"]) for r in rows), roi_mm=ROI_MM), open(OUT / "cohort.json", "w"))
print("cohort.json written;", nf, "failing,", nw, "outlier-only")
