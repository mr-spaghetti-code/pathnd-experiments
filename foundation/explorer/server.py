"""Path-ND Explorer: one local web app over the foundation-layer outputs.

  * Cohort page: every slide with its QC metrics, flags, marker burden and top ROI.
  * Slide page: deep-zoom viewer with switchable overlays (tissue, folds, tears, pen, focus,
    marker heatmaps, ROIs), "find similar tissue" search, and a QC sign-off form for
    neuropathologist calibration (verdicts are appended to explorer/qc_verdicts.jsonl).
  * Report pages: QC calibration distributions, HALO validation, retrieval benchmark.

Local only (127.0.0.1). Usage: ../../bench/.venv/bin/python server.py [--port 8790]
"""
import argparse, io, json, sys, threading, time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np, pandas as pd, openslide
from openslide.deepzoom import DeepZoomGenerator
from PIL import Image

HERE = Path(__file__).resolve().parent
F = HERE.parent
OUT = F / "out"
sys.path.insert(0, str(F / "search"))
LOCK = threading.Lock()
SLIDES = pd.read_csv(F.parent / "bench/slides.csv").set_index("blind_id")
VERDICTS = HERE / "qc_verdicts.jsonl"
DZ = {}

try:
    import search as SEARCH  # built by foundation/search (optional until it exists)
except Exception:
    SEARCH = None


def dz(bid):
    with LOCK:
        if bid not in DZ:
            DZ[bid] = DeepZoomGenerator(openslide.OpenSlide(SLIDES.loc[bid, "svs"]), tile_size=254, overlap=1)
        return DZ[bid]


def cohort():
    p = OUT / "cohort.json"
    return json.load(open(p)) if p.exists() else {"slides": [], "thresholds": {}}


@lru_cache(maxsize=64)
def maps(bid):
    z = np.load(OUT / "maps" / f"{bid}.npz")
    shp = tuple(z["mask_shape"])
    un = lambda k: np.unpackbits(z[k])[: shp[0] * shp[1]].reshape(shp).astype(bool)
    return dict(tissue=un("tissue"), holes=un("holes"), fold=un("fold"), pen=un("pen"),
                pos=z["pos_frac"].astype(np.float32), tis=z["tis_frac"].astype(np.float32),
                focus=z["focus"], families=[str(f) for f in z["families"]])


# RGBA colour ramps for overlays
def ramp(x, rgb, vmax):
    a = np.clip(x / vmax, 0, 1)
    img = np.zeros(x.shape + (4,), np.uint8)
    img[..., :3] = rgb
    img[..., 3] = (a ** 0.7 * 220).astype(np.uint8)
    return img


def overlay_png(bid, kind):
    m = maps(bid)
    if kind in ("tissue", "holes", "fold", "pen"):
        col = {"tissue": (40, 160, 90), "holes": (230, 40, 40), "fold": (250, 150, 0), "pen": (150, 0, 200)}[kind]
        mk = m[kind] if kind != "tissue" else ~m["tissue"]   # tissue overlay shades what was EXCLUDED as glass
        img = np.zeros(mk.shape + (4,), np.uint8); img[mk] = col + ((90 if kind == "tissue" else 170),)
    elif kind.startswith("marker"):
        j = int(kind[-1])                                     # 1 or 2: the two markers of this stain
        fam = cohort()["marker_family"][SLIDES.loc[bid, "stain"]][j - 1]
        x = m["pos"][m["families"].index(fam)] * (m["tis"] > 0.2)
        vmax = max(1e-3, float(np.percentile(x[x > 0], 99)) if (x > 0).any() else 1)
        img = ramp(x, (220, 30, 30) if j == 1 else (30, 90, 230), vmax)
    else:
        raise KeyError(kind)
    b = io.BytesIO(); Image.fromarray(img, "RGBA").save(b, "PNG"); return b.getvalue()


def records(path):
    return [json.loads(l) for l in open(path)] if path.exists() else []


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json", cache=False):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, default=lambda o: o.item() if hasattr(o, "item") else str(o)).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        p = u.path.strip("/").split("/")
        try:
            if u.path in ("/", "/index.html"):
                return self.send(200, (HERE / "static/index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/cohort":
                return self.send(200, cohort())
            if p[:2] == ["api", "slide"]:
                bid = p[2]; c = cohort()
                row = next((s for s in c["slides"] if s["bid"] == bid), None)
                qc = json.load(open(OUT / "qc" / f"{bid}.json"))
                v = [r for r in records(VERDICTS) if r["bid"] == bid]
                return self.send(200, {"bid": bid, "row": row, "qc": qc, "verdicts": v,
                                       "focus": maps(bid)["focus"].tolist(), "search": SEARCH is not None})
            if p[0] == "overlay" and len(p) == 3:
                return self.send(200, overlay_png(p[1], p[2].split(".")[0]), "image/png", cache=True)
            if p[0] == "dz" and len(p) == 2:
                g = dz(p[1][:-5]); w, h = g.level_dimensions[-1]
                return self.send(200, {"width": w, "height": h, "tile": 254, "overlap": 1, "levels": g.level_count})
            if p[0] == "dz" and len(p) == 4:
                c, r = map(int, p[3].split(".")[0].split("_"))
                img = dz(p[1]).get_tile(int(p[2]), (c, r)).convert("RGB")
                b = io.BytesIO(); img.save(b, "JPEG", quality=85)
                return self.send(200, b.getvalue(), "image/jpeg", cache=True)
            if u.path == "/api/search":
                if SEARCH is None:
                    return self.send(503, {"error": "search index not built yet"})
                enc = q.get("enc") or ("neurofm" if (F / "search/index_neurofm.npz").exists() else "midnight")
                ix = SEARCH.load(enc)
                row, dist = SEARCH.nearest_tile(q["bid"], float(q["fx"]), float(q["fy"]), encoder=enc)
                res = SEARCH.query(row, k=int(q.get("k", 24)), same_stain=q.get("same_stain", "1") == "1",
                                   exclude_same_donor=True, region=q.get("region") or None, encoder=enc)
                return self.send(200, {"encoder": enc, "query_row": {"fx": float(ix.fx[row]), "fy": float(ix.fy[row])},
                                       "snap_um": dist, "hits": res})
            if p[0] == "tile" and len(p) == 4:
                return self.send(200, SEARCH.tile_jpeg(p[1], int(p[2]), int(p[3].split(".")[0])), "image/jpeg", cache=True)
            if p[0] == "report" and len(p) == 2:
                f = {"calibration": OUT / "calibration.md", "validation": OUT / "validation.md",
                     "retrieval": F / "search/benchmark.md", "intake": OUT / "intake.md",
                     "normalisation": OUT / "normalisation.md", "about": F / "README.md"}[p[1]]
                return self.send(200, f.read_text() if f.exists() else "_not built yet_", "text/plain; charset=utf-8")
            if p[0] in ("thumb", "thumbn") and len(p) == 2:
                f = OUT / ("thumbs" if p[0] == "thumb" else "thumbs_norm") / Path(p[1]).name
                return self.send(200, f.read_bytes(), "image/jpeg", cache=True)
            if p[0] == "fig" and len(p) == 2:
                f = OUT / "figs" / Path(p[1]).name
                return self.send(200, f.read_bytes(), "image/jpeg" if f.suffix == ".jpg" else "image/png", cache=True)
            return self.send(404, {"error": "not found"})
        except (KeyError, FileNotFoundError, IndexError) as e:
            return self.send(404, {"error": f"not found: {e}"})
        except Exception as e:
            return self.send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        if self.path != "/api/verdict":
            return self.send(404, {"error": "not found"})
        try:
            r = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except ValueError:
            return self.send(400, {"error": "bad json"})
        if not str(r.get("reviewer", "")).strip() or r.get("bid") not in SLIDES.index or r.get("verdict") not in ("pass", "borderline", "fail"):
            return self.send(400, {"error": "need reviewer, bid and verdict pass|borderline|fail"})
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "reviewer": str(r["reviewer"])[:60], "bid": r["bid"],
               "verdict": r["verdict"], "artifacts": r.get("artifacts", []), "notes": str(r.get("notes", ""))[:2000]}
        with LOCK, VERDICTS.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return self.send(200, rec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8790); a = ap.parse_args()
    print(f"Path-ND Explorer: http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
