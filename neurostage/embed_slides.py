"""Extract tile embeddings from pilot slides with a pathology foundation model.

Pipeline: low-res tissue mask (Otsu on saturation) -> sample N tissue tiles of 224 px at
level 0 (0.50 µm/px, ~20x) -> embed -> save per-slide arrays to features/<model>/<blind_id>.npz
(tile coords + features), plus a mean-pooled slide vector.

Usage: python embed_slides.py --model neurofm --n_tiles 4096
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, openslide
from PIL import Image

ROOT = Path(__file__).resolve().parent
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_model(name):
    if name == "neurofm":
        from huggingface_hub import hf_hub_download
        sys.path.insert(0, str(ROOT / "models/neuroFM_HE20x"))
        import vision_transformer as vt
        m = vt.__dict__["vit_large"](img_size=224, patch_size=14, init_values=1e-5, ffn_layer="swiglufused",
                                     block_chunks=4, qkv_bias=True, proj_bias=True, ffn_bias=True)
        sd = torch.load(hf_hub_download("MountSinaiCompPath/neuroFM_HE20x", "pytorch_model.bin"), map_location="cpu")
        sd = {k.replace("encoder.", ""): v for k, v in sd.items()}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not missing, f"missing keys: {missing[:5]}"
        return m
    raise ValueError(name)


def tissue_tiles(slide, tile=224, n=512, seed=0):
    lvl = slide.level_count - 1
    ds = slide.level_downsamples[lvl]
    # Tissue = distinctly darker than the glass. (Saturation-Otsu was tried first and selected
    # chromogen-stained objects instead of tissue on pale IHC: it biased sampling toward pathology.)
    from PIL import ImageFilter
    rgb = slide.read_region((0, 0), lvl, slide.level_dimensions[lvl]).convert("RGB")
    g = np.asarray(rgb.convert("L").filter(ImageFilter.GaussianBlur(4))).astype(float)
    bg = np.percentile(g, 99)
    hist, edges = np.histogram(g, 256, (0, 256))
    w = np.cumsum(hist); mu = np.cumsum(hist * edges[:-1]); tot = w[-1]
    otsu = edges[np.argmax((mu[-1] * w / tot - mu) ** 2 / (w * (tot - w) + 1e-9))]
    # Otsu alone failed on slides with small very dark objects (ink/folds): it put the threshold
    # far below the tissue. Use the glass-relative rule; drop near-black pixels (ink, debris).
    mask = (g < bg - 8) & (g > 60)
    W, H = slide.dimensions
    xs, ys = np.arange(0, W - tile, tile), np.arange(0, H - tile, tile)
    cand = [(x, y) for y in ys for x in xs
            if mask[int((y + tile / 2) / ds) % mask.shape[0], int((x + tile / 2) / ds) % mask.shape[1]]]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(cand), size=min(n, len(cand)), replace=False)
    return [cand[i] for i in idx], len(cand)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="neurofm")
    ap.add_argument("--n_tiles", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    out = ROOT / "features" / a.model
    out.mkdir(parents=True, exist_ok=True)
    m = load_model(a.model).cuda().eval().half()
    mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1).half()
    std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1).half()
    man = pd.read_csv(ROOT / "sealed/pilot_manifest.csv")
    for bid in man.blind_id:
        p = ROOT / "data/slides" / f"{bid}.svs"
        if not p.exists() or (out / f"{bid}.npz").exists():
            continue
        t0 = time.time()
        s = openslide.OpenSlide(str(p))
        coords, n_tissue = tissue_tiles(s, n=a.n_tiles)
        feats = []
        for i in range(0, len(coords), a.batch):
            ims = [np.asarray(s.read_region(c, 0, (224, 224)).convert("RGB")) for c in coords[i:i + a.batch]]
            x = torch.from_numpy(np.stack(ims)).cuda().permute(0, 3, 1, 2).half() / 255
            feats.append(m((x - mean) / std).float().cpu().numpy())
        F = np.concatenate(feats)
        np.savez_compressed(out / f"{bid}.npz", coords=np.array(coords), feats=F.astype(np.float16),
                            slide_mean=F.mean(0), n_tissue_tiles=n_tissue)
        print(f"{bid}: {len(coords)} tiles of {n_tissue} tissue, dim {F.shape[1]}, {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
