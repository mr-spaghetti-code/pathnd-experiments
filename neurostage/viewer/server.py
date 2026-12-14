"""Blinded whole-slide viewer for NeuroStage agents.

Serves views of SEA-AD slides by blinded ID only. The label/macro images are never exposed,
and slide names / donor IDs never appear in responses. Every request is logged (JSONL) so
we can count views per slide and audit navigation.

Usage: python viewer/server.py --manifest sealed/pilot_manifest.csv --port 8765
"""
import argparse, csv, io, json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import openslide
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
MAX_OUT = 1024          # longest side of any returned image, px
MIN_MPP = 0.5016        # native scan resolution; never upsample past it
LOCK = threading.Lock()
SLIDES = {}             # blind_id -> {"path":..., "region":..., "stain":...}
HANDLES = {}
STRETCH = {}            # blind_id -> (lo, hi) per-channel
STAIN_STRETCH = {}      # stain -> (lo, hi), loaded from viewer/stain_stretch.json
LOG = None


def handle(bid):
    with LOCK:
        if bid not in HANDLES:
            HANDLES[bid] = openslide.OpenSlide(str(SLIDES[bid]["path"]))
            st = SLIDES[bid]["stain"]
            # fixed per-STAIN stretch (comparable darkness across a donor's slides); per-slide fallback
            STRETCH[bid] = STAIN_STRETCH[st] if st in STAIN_STRETCH else slide_stretch(HANDLES[bid])
        return HANDLES[bid]


def slide_stretch(s):
    """One linear contrast stretch per slide: white point = glass, black point = darkest tissue
    (0.5th percentile at low resolution). Same mapping for every view, so darkness is comparable
    across views and glass stays white (per-view autocontrast amplified JPEG noise on blank areas)."""
    import numpy as np
    from PIL import ImageFilter
    lvl = s.level_count - 1
    rgb = s.read_region((0, 0), lvl, s.level_dimensions[lvl]).convert("RGB")
    a = np.asarray(rgb).reshape(-1, 3).astype(float)
    g = np.asarray(rgb.convert("L").filter(ImageFilter.GaussianBlur(4))).reshape(-1).astype(float)
    bg = np.percentile(g, 99)
    sel = (g < bg - 8) & (g > 60)   # exclude near-black debris/ink, which otherwise anchors the black point
    tissue = a[sel] if sel.sum() > 1000 else a
    hi = np.percentile(a, 99, axis=0)
    lo = np.percentile(tissue, 1, axis=0)
    lo = np.minimum(lo, hi - 40)
    return lo, hi


def apply_stretch(img, lo, hi):
    import numpy as np
    a = np.asarray(img).astype(float)
    a = np.clip((a - lo) / (hi - lo), 0, 1) * 255
    return Image.fromarray(a.astype("uint8"))


def font(sz):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", sz)
    except OSError:
        return ImageFont.load_default()


def render(bid, x0, y0, x1, y1, grid=False, enhance=False):
    """Render fractional box [x0,x1]x[y0,y1] of the slide at <= MAX_OUT px."""
    s = handle(bid)
    W, H = s.dimensions
    x0, x1 = sorted((max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))))
    y0, y1 = sorted((max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))))
    bw, bh = max(1, int((x1 - x0) * W)), max(1, int((y1 - y0) * H))
    scale = max(bw, bh) / MAX_OUT          # base px per output px
    scale = max(scale, 1.0)                # cap at native resolution
    level = s.get_best_level_for_downsample(scale)
    ds = s.level_downsamples[level]
    lw, lh = int(bw / ds), int(bh / ds)
    img = s.read_region((int(x0 * W), int(y0 * H)), level, (lw, lh)).convert("RGB")
    out = (max(1, int(bw / scale)), max(1, int(bh / scale)))
    img = img.resize(out, Image.LANCZOS)
    if enhance:
        img = apply_stretch(img, *STRETCH[bid])
    mpp = MIN_MPP * scale
    d = ImageDraw.Draw(img)
    # scale bar
    for um in (1000, 500, 200, 100, 50, 20, 10):
        px = um / mpp
        if px <= out[0] * 0.25:
            break
    d.rectangle([10, out[1] - 22, 10 + px, out[1] - 14], fill=(0, 0, 0))
    bb = d.textbbox((14 + px, out[1] - 28), f"{um} µm", font=font(14))
    d.rectangle([bb[0] - 2, bb[1] - 2, bb[2] + 2, bb[3] + 2], fill=(255, 255, 255))
    d.text((14 + px, out[1] - 28), f"{um} µm", fill=(0, 0, 0), font=font(14))
    for i in range(1, 10):  # fractional coordinates: full grid on overviews, edge ticks on zooms
        gx, gy = int(out[0] * i / 10), int(out[1] * i / 10)
        if grid:
            d.line([(gx, 0), (gx, out[1])], fill=(0, 120, 255), width=1)
            d.line([(0, gy), (out[0], gy)], fill=(0, 120, 255), width=1)
        else:
            d.line([(gx, 0), (gx, 8)], fill=(0, 90, 220), width=2)
            d.line([(0, gy), (8, gy)], fill=(0, 90, 220), width=2)
        if True:
            fx = x0 + (x1 - x0) * i / 10
            fy = y0 + (y1 - y0) * i / 10
            for pos, txt in (((gx + 3, 10), f"{fx:.3f}"), ((10, gy + 3), f"{fy:.3f}")):
                bb = d.textbbox(pos, txt, font=font(13))
                d.rectangle([bb[0] - 1, bb[1] - 1, bb[2] + 1, bb[3] + 1], fill=(255, 255, 255))
                d.text(pos, txt, fill=(0, 60, 200), font=font(13))
    width_um = bw * MIN_MPP
    return img, {"mpp": round(mpp, 3), "field_width_um": round(width_um), "box": [x0, y0, x1, y1],
                 "approx_magnification": f"{20 / scale:.1f}x"}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        bid = q.get("id")
        rec = {"t": time.time(), "path": u.path, "q": q, "agent": q.get("agent", "")}
        try:
            if u.path == "/info":
                s = handle(bid)
                W, H_ = s.dimensions
                body = {"id": bid, "region": SLIDES[bid]["region"], "stain": SLIDES[bid]["stain"],
                        "width_um": round(W * MIN_MPP), "height_um": round(H_ * MIN_MPP),
                        "native_mpp": MIN_MPP}
                self._send(200, json.dumps(body).encode())
            elif u.path in ("/overview", "/view"):
                if u.path == "/overview":
                    box, grid = (0, 0, 1, 1), True
                    q.setdefault("enhance", "1")
                else:
                    box = tuple(float(q[k]) for k in ("x0", "y0", "x1", "y1"))
                    grid = q.get("grid", "0") == "1"
                img, meta = render(bid, *box, grid=grid, enhance=q.get("enhance", "0") == "1")
                buf = io.BytesIO()
                clean = Image.new("RGB", img.size)   # drop the slide's embedded ICC profile (huge iCCP chunk broke PNG readers)
                clean.paste(img)
                clean.save(buf, "PNG")
                rec["meta"] = meta
                self._send(200, buf.getvalue(), "image/png", {"X-View-Meta": json.dumps(meta)})
            else:
                self._send(404, b'{"error":"unknown endpoint"}')
                rec["error"] = "404"
        except KeyError:
            self._send(400, b'{"error":"unknown or missing slide id / params"}')
            rec["error"] = "400"
        except Exception as e:  # noqa
            self._send(500, json.dumps({"error": str(e)}).encode())
            rec["error"] = str(e)
        with LOCK:
            LOG.write(json.dumps(rec) + "\n")
            LOG.flush()


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--log", default=str(ROOT / "logs" / "viewer_requests.jsonl"))
    a = ap.parse_args()
    for r in csv.DictReader(open(a.manifest)):
        p = ROOT / "data" / "slides" / f"{r['blind_id']}.svs"
        SLIDES[r["blind_id"]] = {"path": p, "region": r["region_short"], "stain": r["stain"]}
    import numpy as np
    sf = ROOT / "viewer" / "stain_stretch.json"
    if sf.exists():
        for k, v in json.load(open(sf)).items():
            STAIN_STRETCH[k] = (np.array(v["lo"]), np.array(v["hi"]))
    LOG = open(a.log, "a")
    print(f"serving {len(SLIDES)} slides on 127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
