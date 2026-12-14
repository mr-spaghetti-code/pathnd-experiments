"""One pass per slide: tissue mask, QC metrics, artifact masks, and stain-family maps.

Everything for one slide comes out of a single read, so the cohort is scanned once.

Outputs:
  out/maps/<bid>.npz   masks at ~8 um/px (level 2), stain-family maps on a 64 um grid
  out/qc/<bid>.json    slide-level QC metrics and provenance

Method, with every parameter listed in PARAMS and written into each output:
  * Tissue:  per slide, the glass level G is the 95th percentile of the darkest channel at 8 um/px;
             tissue is where the smoothed darkest channel is below G - tissue_delta (works for very
             pale slides too); small specks removed; holes filled.
  * Holes/tears: glass enclosed by tissue (filled mask minus tissue), at least min_hole_mm2.
  * Folds:   tissue darker than the slide's 5th-percentile tissue grey level minus fold_gap, in blobs
             (folded tissue is double-thick, so it is much darker than the rest of the section).
  * Pen ink: strongly saturated green blobs, or near-black blobs (these chromogens are not green).
  * Focus:   variance of the Laplacian on n_focus 512 px patches at full resolution (0.5 um/px),
             sampled on tissue. Per-patch values are kept, so the aggregation rule stays open.
  * Stains:  every strongly stained pixel (OD norm > strong_od) at 8 um/px (stain_um; set STAIN_UM=2
             STAIN_SUB=2 for 4 um/px) is assigned to the nearest
             colour family in stains.json (dark blue, light blue, neutral, brown). Per 64 um grid
             cell: the fraction of tissue pixels in each family.
             Which family is which marker is decided in cohort.py, by correlation with HALO.

Other brain banks (0.5): pyramid levels are picked by target µm/px (mask_um, stain_um) instead of
fixed level indices, focus is measured at ~0.5 um/px whatever the scan resolution, pen components
touching the image border are dropped (the 0.4.1 fix), and the output folder is set with configure().
On SEA-AD (0.50 um/px, 3 levels at 1x/4x/16x) this picks the same levels as 0.4.

Machine note: while the GPU training job runs, fresh memory is slow to allocate, so the level-1
pass reuses preallocated buffers (np.take / matmul with out=).
"""
import json, os, sys, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd, openslide
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
ST = json.load(open(ROOT / "stains.json"))
FAM = list(ST["families"])
P = np.array([ST["families"][k] for k in FAM], np.float32); P /= np.linalg.norm(P, axis=1, keepdims=True)
VERSION = "foundation-scan 0.5 (2026-12-07)"
PARAMS = dict(tissue_delta=7, min_speck_mm2=0.05, min_hole_mm2=0.02, fold_gap=25, min_fold_mm2=0.05,
              pen_sat=0.45, min_pen_mm2=0.1, n_focus=48, focus_px=512, focus_um=0.5, grid_um=64,
              mask_um=8.0, stain_um=float(os.environ.get('STAIN_UM', 8.0)), sub=int(os.environ.get('STAIN_SUB', 1)),
              strong_od=ST["strong_od"], strip_rows=512)
LUT = (-np.log(np.clip(np.arange(256, dtype=np.float32), 1, 255) / 255.0)).astype(np.float32)
BUF = {}


def configure(out_dir):
    """Send outputs to out_dir/maps and out_dir/qc (default: foundation/out)."""
    global OUT
    OUT = Path(out_dir)
    (OUT / "maps").mkdir(parents=True, exist_ok=True); (OUT / "qc").mkdir(parents=True, exist_ok=True)


def pick_level(s, mpp, target_um):
    """Pyramid level whose resolution is closest to target_um (in log scale)."""
    um = np.array(s.level_downsamples) * mpp
    return int(np.argmin(np.abs(np.log(um / target_um))))


def objective_of(props):
    return props.get("openslide.objective-power") or props.get("aperio.AppMag")


def buf(name, shape, dtype):
    """Reusable scratch arrays (grown when needed, never freed)."""
    n = int(np.prod(shape))
    b = BUF.get(name)
    if b is None or b.size < n or b.dtype != dtype:
        b = BUF[name] = np.empty(max(n, int(1.3 * n)), dtype)
    return b[:n].reshape(shape)


def remove_small(mask, min_px):
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = sizes >= min_px
    return keep[lab]


def scan(bid, svs, stain, mpp_fallback=None):
    t0 = time.time()
    (OUT / "maps").mkdir(parents=True, exist_ok=True); (OUT / "qc").mkdir(parents=True, exist_ok=True)
    s = openslide.OpenSlide(svs)
    mpp = s.properties.get("openslide.mpp-x") or mpp_fallback
    if mpp is None:
        raise ValueError("slide has no openslide.mpp-x and the bank policy gives no mpp_fallback")
    mpp = float(mpp)
    W, H = s.dimensions
    L2, L1 = pick_level(s, mpp, PARAMS["mask_um"]), pick_level(s, mpp, PARAMS["stain_um"])
    d2, d1 = s.level_downsamples[L2], s.level_downsamples[L1]
    px_mm2 = (mpp * d2 / 1000) ** 2
    low = np.asarray(s.read_region((0, 0), L2, s.level_dimensions[L2]).convert("RGB"))
    mn = low.min(-1)
    glass = float(np.percentile(mn, 95))
    tcut = glass - PARAMS["tissue_delta"]
    tissue = ndi.binary_opening(ndi.uniform_filter(mn.astype(np.float32), 3) < tcut, iterations=1)
    tissue = remove_small(tissue, PARAMS["min_speck_mm2"] / px_mm2)
    filled = ndi.binary_fill_holes(tissue)
    holes = remove_small(filled & ~tissue, PARAMS["min_hole_mm2"] / px_mm2)
    gray = low.mean(-1, dtype=np.float32)
    p5 = float(np.percentile(gray[tissue], 5)) if tissue.any() else 0.0
    fold = remove_small(ndi.binary_opening(tissue & (gray < p5 - PARAMS["fold_gap"]), iterations=1), PARAMS["min_fold_mm2"] / px_mm2)
    mx = low.max(-1).astype(np.int16)
    sat = (mx - mn) / np.maximum(mx, 1)
    green = (low[..., 1].astype(np.int16) > low[..., 0] + 20) & (low[..., 1].astype(np.int16) >= low[..., 2] - 5)
    black = mx < 45
    pen = remove_small(ndi.binary_opening((green & (sat > PARAMS["pen_sat"])) | black, iterations=1), PARAMS["min_pen_mm2"] / px_mm2)
    lab, _ = ndi.label(pen)                         # drop scanner border bands (components touching the edge)
    edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]); edge = edge[edge > 0]
    pen = pen & ~np.isin(lab, edge)

    # focus on full-resolution patches sampled on tissue
    rng = np.random.default_rng(int(hashlib.md5(bid.encode()).hexdigest()[:8], 16))
    ys, xs = np.nonzero(tissue & ~fold & ~pen)
    focus = []
    fz = max(1, int(round(PARAMS["focus_um"] / mpp)))   # 1 at 0.5 um/px; 2 for 40x (0.25 um/px) scans
    fpx = PARAMS["focus_px"] * fz
    if len(ys):
        for i in rng.choice(len(ys), min(PARAMS["n_focus"], len(ys)), replace=False):
            x0 = int(xs[i] * d2 - fpx / 2); y0 = int(ys[i] * d2 - fpx / 2)
            p = np.asarray(s.read_region((max(0, x0), max(0, y0)), 0, (fpx,) * 2).convert("L"), np.float32)
            if fz > 1:
                p = p.reshape(PARAMS["focus_px"], fz, PARAMS["focus_px"], fz).mean((1, 3))
            if (p < 220).mean() < 0.5:                  # mostly glass: skip
                continue
            focus.append([round(xs[i] / tissue.shape[1], 4), round(ys[i] / tissue.shape[0], 4), float(ndi.laplace(p).var())])
    focus = np.array(focus) if focus else np.zeros((0, 3))

    # stain families at level 1 subsampled (4 um/px), in strips, aggregated to the 64 um grid
    sub = PARAMS["sub"]
    g = int(round(PARAMS["grid_um"] / (mpp * d1 * sub)))       # subsampled px per grid cell
    w1, h1 = s.level_dimensions[L1]
    gw, gh = w1 // (g * sub), h1 // (g * sub)
    cnt = np.zeros((len(FAM), gh, gw), np.float32); tis = np.zeros((gh, gw), np.float32); odsum = np.zeros((gh, gw), np.float32)
    if tissue.any():
        yy, xx = np.nonzero(tissue)
        cell1 = g * sub                                            # level-1 px per grid cell
        gx0 = int(xx.min() * d2 / d1) // cell1; gx1 = min(gw, int((xx.max() + 1) * d2 / d1) // cell1 + 1)
        gy0 = int(yy.min() * d2 / d1) // cell1; gy1 = min(gh, int((yy.max() + 1) * d2 / d1) // cell1 + 1)
        rows_cells = max(1, PARAMS["strip_rows"] // g)
        for cy in range(gy0, gy1, rows_cells):
            nc = min(rows_cells, gy1 - cy); ncx = gx1 - gx0
            a = np.asarray(s.read_region((int(gx0 * cell1 * d1), int(cy * cell1 * d1)), L1, (ncx * cell1, nc * cell1)).convert("RGB"))[::sub, ::sub]
            hh, ww = nc * g, ncx * g
            a = a[:hh, :ww]
            od = buf("od", (hh, ww, 3), np.float32); np.take(LUT, a, out=od)
            sq = buf("sq", (hh, ww, 3), np.float32); np.square(od, out=sq)
            nrm = buf("nrm", (hh, ww), np.float32); np.sum(sq, axis=-1, out=nrm); np.sqrt(nrm, out=nrm)
            dots = buf("dots", (hh, ww, len(FAM)), np.float32); np.matmul(od, P.T, out=dots)
            cls = buf("cls", (hh, ww), np.int64); np.argmax(dots, axis=-1, out=cls)
            strong = buf("strong", (hh, ww), bool); np.greater(nrm, PARAMS["strong_od"], out=strong)
            t = buf("t", (hh, ww), bool); np.less(a.min(-1), tcut, out=t)
            m = buf("m", (hh, ww), bool)
            agg = lambda x: x.reshape(nc, g, ncx, g).sum((1, 3), dtype=np.float32)
            sl = (slice(cy, cy + nc), slice(gx0, gx1))
            tis[sl] = agg(t)
            np.multiply(nrm, t, out=nrm); odsum[sl] = agg(nrm)
            for j in range(len(FAM)):
                np.equal(cls, j, out=m); np.logical_and(m, strong, out=m); np.logical_and(m, t, out=m)
                cnt[j][sl] = agg(m)
    with np.errstate(invalid="ignore", divide="ignore"):
        pos_frac = np.where(tis > 0, cnt / np.maximum(tis, 1), 0).astype(np.float16)
    tis_frac = (tis / (g * g)).astype(np.float16)

    ta = tissue.sum(); T = max(1.0, float(tis.sum()))
    qc = dict(bid=bid, stain=stain, version=VERSION, params=PARAMS, families=ST["families"],
              mpp=mpp, width=W, height=H, objective=objective_of(s.properties),
              vendor=s.properties.get("openslide.vendor"), mask_level=L2, stain_level=L1,
              scan_date=s.properties.get("aperio.Date"), levels=s.level_count,
              tissue_mm2=round(float(ta * px_mm2), 2), tissue_frac=round(float(tissue.mean()), 4),
              hole_frac=round(float(holes.sum() / max(1, filled.sum())), 4),
              fold_frac=round(float(fold.sum() / max(1, ta)), 4),
              pen_mm2=round(float(pen.sum() * px_mm2), 3),
              tissue_gray_p5=round(p5, 1), glass_level=round(glass, 1), tissue_cut=round(tcut, 1),
              focus_n=int(len(focus)),
              focus_median=round(float(np.median(focus[:, 2])), 2) if len(focus) else None,
              focus_p10=round(float(np.percentile(focus[:, 2], 10)), 2) if len(focus) else None,
              family_frac={f: round(float(cnt[j].sum() / T), 6) for j, f in enumerate(FAM)},
              mean_od=round(float(odsum.sum() / T), 4),
              seconds=round(time.time() - t0, 1))
    np.savez_compressed(OUT / "maps" / f"{bid}.npz", tissue=np.packbits(tissue), holes=np.packbits(holes),
                        fold=np.packbits(fold), pen=np.packbits(pen), mask_shape=np.array(tissue.shape),
                        pos_frac=pos_frac, tis_frac=tis_frac, focus=focus.astype(np.float32),
                        families=np.array(FAM), grid_um=PARAMS["grid_um"])
    json.dump(qc, open(OUT / "qc" / f"{bid}.json", "w"), indent=1)
    return qc


if __name__ == "__main__":
    configure(OUT)
    slides = pd.read_csv(ROOT.parent / "bench/slides.csv")
    part, nparts = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    for i, r in slides.iterrows():
        if i % nparts != part or (only and r.blind_id not in only):
            continue
        if (OUT / "qc" / f"{r.blind_id}.json").exists() and not only:
            continue
        try:
            q = scan(r.blind_id, r.svs, r.stain)
            print(f"{r.blind_id} ok {q['seconds']}s", flush=True)
        except Exception as e:  # keep going; report at the end
            print(f"{r.blind_id} FAILED {type(e).__name__}: {e}", flush=True)
