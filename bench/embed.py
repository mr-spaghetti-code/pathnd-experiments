"""Embed sampled tiles with one encoder: emb/<name>/<blind_id>.npz (feats float16, coords).

Usage (callers hold the GPU lock; this script does NOT take it):
    flock /tmp/bench_gpu.lock .venv/bin/python embed.py --encoder resnet50_imagenet [--batch 128]

Resumable: slides with an existing output are skipped; writes are atomic. Tile reading runs in a
background thread (8 reader threads, openslide releases the GIL) so I/O overlaps the GPU.
Throughput is logged to logs/embed_<name>.log.
"""
import argparse, importlib, json, logging, os, queue, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, openslide, torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())
sys.path.insert(0, str(ROOT))


def read_tiles(svs, coords, tile, input_px, pool, base=224):
    """tile > base: a wider region with the SAME centre as the base tile (wide field-of-view variant)."""
    s = openslide.OpenSlide(svs)
    off = (tile - base) // 2

    def one(xy):
        im = s.read_region((int(xy[0]) - off, int(xy[1]) - off), 0, (tile, tile)).convert("RGB")
        if input_px != tile:
            im = im.resize((input_px, input_px), Image.BICUBIC)
        return np.asarray(im)

    out = list(pool.map(one, coords))
    s.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="embed at most this many slides (0 = all)")
    ap.add_argument("--tile_px", type=int, default=0, help="level-0 region size (default config tile_px=224); "
                    "e.g. 448 = same centres, 2x field of view, resized to INPUT_PX")
    ap.add_argument("--suffix", default="", help="output dir suffix, e.g. _wide -> emb/<name>_wide/")
    a = ap.parse_args()

    enc = importlib.import_module(f"encoders.{a.encoder}")
    name = enc.NAME + a.suffix
    out_dir = ROOT / "emb" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / "logs" / f"embed_{name}.log"),
                                  logging.StreamHandler()])
    log = logging.info
    for noisy in ("httpx", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    df = pd.read_csv(ROOT / "slides.csv")
    todo = [(b, p) for b, p in zip(df.blind_id, df.svs)
            if (ROOT / "tiles" / f"{b}.npz").exists() and not (out_dir / f"{b}.npz").exists()]
    if a.limit:
        todo = todo[:a.limit]
    log(f"encoder={name} hf_id={enc.HF_ID} input_px={enc.INPUT_PX} batch={a.batch}: "
        f"{len(todo)} slides to embed")
    if not todo:
        return

    torch.manual_seed(CFG["seed"])
    model, preprocess = enc.build()
    tile = a.tile_px or CFG["tile_px"]
    log(f"level-0 region {tile}px (base {CFG['tile_px']}px), output emb/{name}/")

    # Producer: read + preprocess tiles of the next slides while the GPU works.
    q = queue.Queue(maxsize=2)

    def producer():
        with ThreadPoolExecutor(8) as pool:
            for bid, svs in todo:
                try:
                    coords = np.load(ROOT / "tiles" / f"{bid}.npz")["coords"]
                    t0 = time.time()
                    arrs = read_tiles(svs, coords, tile, enc.INPUT_PX, pool)
                    x = torch.stack(list(pool.map(preprocess, arrs))) if arrs else None
                    q.put((bid, coords, x, time.time() - t0, None))
                except Exception as e:  # report and continue with the next slide
                    q.put((bid, None, None, 0.0, repr(e)))
        q.put(None)

    threading.Thread(target=producer, daemon=True).start()
    n_tiles, t_start, fails = 0, time.time(), 0
    while (item := q.get()) is not None:
        bid, coords, x, t_read, err = item
        if err:
            fails += 1
            log(f"{bid}: FAIL {err}")
            continue
        t0 = time.time()
        feats = []
        if x is not None:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                for i in range(0, len(x), a.batch):
                    feats.append(np.asarray(enc.embed(model, x[i:i + a.batch].cuda(non_blocking=True)),
                                            dtype=np.float32))
        torch.cuda.synchronize()
        feats = np.concatenate(feats) if feats else np.zeros((0, 0), np.float32)
        assert len(feats) == len(coords), (bid, feats.shape, coords.shape)
        if not np.isfinite(feats).all():
            log(f"{bid}: WARNING non-finite features")
        tmp = out_dir / f".{bid}.tmp.npz"
        np.savez(tmp, feats=feats.astype(np.float16), coords=coords, encoder=name, hf_id=enc.HF_ID)
        os.replace(tmp, out_dir / f"{bid}.npz")
        dt = time.time() - t0
        n_tiles += len(coords)
        log(f"{bid}: {len(coords)} tiles D={feats.shape[1] if feats.ndim == 2 else 0} "
            f"read {t_read:.1f}s gpu {dt:.2f}s ({len(coords) / max(dt, 1e-6):.0f} tiles/s gpu)")
    el = time.time() - t_start
    log(f"done: {n_tiles} tiles in {el:.1f}s = {n_tiles / max(el, 1e-6):.1f} tiles/s end-to-end, "
        f"{fails} failures; peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    sys.exit(main())
