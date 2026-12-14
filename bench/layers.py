"""Per-tile anatomical labels from SEA-AD HALO annotation polygons (public S3, small XML files only).

Sources per slide (listed, never assumed):
  <slide dir>/analysis_masks/*.annotations   (DLPFC: one file per layer; HIP-MEC: subfields; V1-V2: areas)
  <slide dir>/<slide>.annotations            (MTG: all layers in one file)
Polygon vertices are level-0 pixels of the .svs (verified: same byte size as the S3 .svs, overlay
and tissue-overlap QC below). Polygons are rasterised at 1/16 scale; NegativeROA regions subtracted.

Output tiles/<blind_id>_layers.npz, rows aligned with tiles/<blind_id>.npz coords:
  layer_names (5,)  layer_frac (N,5) float32  layer_label (N,) int8  (-1 = no class >= purity)
  sub_names (K,)    sub_frac (N,K)            sub_label (N,)          (HIP subfields L/R merged, V1 areas)
  aligned (bool): passed the alignment QC gate (config layers.alignment_gate); if False all labels are -1.
Some slides' polygons visibly do not match the local scan (shifted / drawn on another section), hence the gate.
Slides with no annotations get an npz with empty name arrays and all -1 labels.
Also writes layers_summary.csv with per-slide QC (no donor fields).
"""
import json, os, re, sys, time, traceback, urllib.request, xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, openslide
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())
LC = CFG["layers"]
BUCKET = "https://sea-ad-quantitative-neuropathology.s3.amazonaws.com/"
CACHE = ROOT / "masks"
MAX_BYTES = 20_000_000  # safety: never fetch anything big
LAYERS = LC["classes"]
DS = LC["raster_downsample"]
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"

sys.path.insert(0, str(ROOT))
from tiles import tissue_mask  # noqa: E402


def http(url, method="GET"):
    req = urllib.request.Request(url, method=method)
    for i in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.headers, (r.read() if method == "GET" else b"")
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return e.code, None, b""
            time.sleep(2 ** i)
        except Exception:
            time.sleep(2 ** i)
    raise RuntimeError(f"failed {url}")


def list_sources(key_dir, slide):
    """Return [(key, size)] of small .annotations files for this slide."""
    out = []
    _, _, body = http(f"{BUCKET}?list-type=2&prefix={key_dir}/analysis_masks/")
    for c in ET.fromstring(body).iter(NS + "Contents"):
        k, sz = c.find(NS + "Key").text, int(c.find(NS + "Size").text)
        if k.endswith(".annotations"):
            out.append((k, sz))
    k = f"{key_dir}/{slide}.annotations"
    st, hd, _ = http(BUCKET + k, "HEAD")
    if st == 200:
        out.append((k, int(hd["Content-Length"])))
    return out


def fetch(bid, key, size):
    if size > MAX_BYTES:
        raise RuntimeError(f"refusing large file {key} ({size} B)")
    d = CACHE / bid
    d.mkdir(parents=True, exist_ok=True)
    p = d / key.rsplit("/", 1)[1]
    if not p.exists() or p.stat().st_size != size:
        _, _, body = http(BUCKET + key)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(body)
        os.replace(tmp, p)
    return p


def canon(name):
    """Annotation name -> (group, class). group 'layer' for cortical layers, 'sub' otherwise."""
    n = name.strip().replace(" ", "-")
    if n in LAYERS:
        return "layer", n
    m = re.fullmatch(r"(CA1|CA2|CA3|CA4|DG|EC|SB|TEC)(-[LR])?", n)
    if m:
        return "sub", m.group(1)
    if n in ("Primary-Visual", "Higher-Order-Visual"):
        return "sub", n
    return None, n


def rasterise(files, shape):
    """-> {(group, class): bool mask at 1/DS}, list of unrecognised names."""
    masks, unknown = {}, set()
    for f in files:
        for ann in ET.parse(f).getroot().iter("Annotation"):
            grp, cls = canon(ann.get("Name", ""))
            if grp is None:
                unknown.add(cls)
                continue
            pos = Image.new("1", (shape[1], shape[0]), 0)
            neg = Image.new("1", (shape[1], shape[0]), 0)
            for reg in ann.iter("Region"):
                v = [(float(e.get("X")) / DS, float(e.get("Y")) / DS) for e in reg.iter("V")]
                if len(v) < 3:
                    continue
                ImageDraw.Draw(neg if reg.get("NegativeROA") == "1" else pos).polygon(v, fill=1)
            m = np.asarray(pos, bool) & ~np.asarray(neg, bool)
            masks[(grp, cls)] = masks.get((grp, cls), np.zeros(shape, bool)) | m
    return masks, sorted(unknown)


def tile_frac(m, coords, tile):
    t = max(1, int(round(tile / DS)))
    out = np.zeros(len(coords), np.float32)
    for i, (x, y) in enumerate(coords):
        x0, y0 = int(x // DS), int(y // DS)
        out[i] = m[y0:y0 + t, x0:x0 + t].mean() if y0 < m.shape[0] and x0 < m.shape[1] else 0
    return out


def labels(frac):
    if frac.shape[1] == 0:
        return np.full(frac.shape[0], -1, np.int8)
    lab = frac.argmax(1).astype(np.int8)
    lab[frac.max(1) < LC["purity_threshold"]] = -1
    return lab


def work(row):
    bid, svs, uri = row
    out = ROOT / "tiles" / f"{bid}_layers.npz"
    if out.exists():
        return None
    try:
        key_dir, fname = uri.replace("s3://sea-ad-quantitative-neuropathology/", "").rsplit("/", 1)
        slide = fname[:-4]
        files = [fetch(bid, k, s) for k, s in list_sources(key_dir, slide)]
        coords = np.load(ROOT / "tiles" / f"{bid}.npz")["coords"]
        s = openslide.OpenSlide(svs)
        W, H = s.dimensions
        shape = (int(np.ceil(H / DS)), int(np.ceil(W / DS)))
        masks, unknown = rasterise(files, shape)
        lay = [c for c in LAYERS if ("layer", c) in masks]
        sub = sorted(c for g, c in masks if g == "sub")
        # classes absent from this slide's annotations get fraction 0 (previously a KeyError; latent,
        # no current slide has a partial layer set)
        lf = np.stack([tile_frac(masks[("layer", c)], coords, CFG["tile_px"]) if ("layer", c) in masks
                       else np.zeros(len(coords), np.float32) for c in LAYERS], 1) if lay \
            else np.zeros((len(coords), 0), np.float32)
        sf = np.stack([tile_frac(masks[("sub", c)], coords, CFG["tile_px"]) for c in sub], 1) if sub \
            else np.zeros((len(coords), 0), np.float32)
        ln = np.array(LAYERS if lay else [], dtype=object).astype(str)
        ll, sl = labels(lf), labels(sf)
        # QC: annotated area on tissue; Layer1 near glass vs Layer5-6.
        qc = {}
        if masks:
            tm, lvl, ds = tissue_mask(s)
            tm = np.asarray(Image.fromarray(tm).resize((shape[1], shape[0]), Image.NEAREST))
            union = np.any(np.stack(list(masks.values())), 0)
            qc["annot_on_tissue"] = float(tm[union].mean()) if union.any() else np.nan
            if ("layer", "Layer1") in masks and ("layer", "Layer5-6") in masks:
                near_glass = binary_dilation(~tm, iterations=int(round(200 / (DS * CFG["mpp"]))))  # 200 um
                qc["L1_near_glass"] = float(near_glass[masks[("layer", "Layer1")]].mean())
                qc["L56_near_glass"] = float(near_glass[masks[("layer", "Layer5-6")]].mean())
        g = LC["alignment_gate"]
        aligned = bool(masks) and qc.get("annot_on_tissue", 0) >= g["min_annot_on_tissue"]
        if aligned and "L56_near_glass" in qc:
            aligned = qc["L56_near_glass"] <= g["max_L56_near_glass"] and \
                qc["L1_near_glass"] >= g["min_L1_over_L56_ratio"] * qc["L56_near_glass"]
        if not aligned:  # polygons do not match this scan: keep raw fractions, drop labels
            ll[:] = -1
            sl[:] = -1
        tmp = ROOT / "tiles" / f".{bid}_layers.tmp.npz"
        np.savez(tmp, layer_names=ln, layer_frac=lf, layer_label=ll, aligned=aligned,
                 sub_names=np.array(sub, dtype=str), sub_frac=sf, sub_label=sl)
        os.replace(tmp, out)
        return dict(blind_id=bid, aligned=aligned, n_files=len(files), layers=len(lay), sub=len(sub), unknown=";".join(unknown),
                    n_tiles=len(coords), n_layer_labeled=int((ll >= 0).sum()), n_sub_labeled=int((sl >= 0).sum()),
                    **{f"n_{c}": int((ll == i).sum()) for i, c in enumerate(LAYERS)}, **qc)
    except Exception:
        return dict(blind_id=bid, error=traceback.format_exc().splitlines()[-1])


def main():
    df = pd.read_csv(ROOT / "slides.csv")
    rows = [(b, p, u) for b, p, u in zip(df.blind_id, df.svs, df.public_s3_uri)
            if (ROOT / "tiles" / f"{b}.npz").exists()]
    res = []
    with Pool(8) as pool:
        for r in pool.imap_unordered(work, rows):
            if r:
                res.append(r)
                print(r, flush=True)
    summ = ROOT / "layers_summary.csv"
    old = pd.read_csv(summ) if summ.exists() else pd.DataFrame()
    new = pd.concat([old, pd.DataFrame(res)], ignore_index=True)
    if len(new):
        new = new.drop_duplicates("blind_id", keep="last").sort_values("blind_id")
        new.to_csv(summ, index=False)


if __name__ == "__main__":
    sys.exit(main())
