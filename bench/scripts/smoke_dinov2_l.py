"""Smoke test for encoders/dinov2_l.py on 64 real tiles of the first slide in slides.csv."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from embed import read_tiles
from encoders import dinov2_l as enc

df = pd.read_csv(ROOT / "slides.csv")
bid, svs = df.blind_id[0], df.svs[0]
coords = np.load(ROOT / "tiles" / f"{bid}.npz")["coords"][:64]
with ThreadPoolExecutor(8) as pool:
    arrs = read_tiles(svs, coords, 224, enc.INPUT_PX, pool)
model, pre = enc.build()
x = torch.stack([pre(a) for a in arrs]).cuda()
torch.cuda.reset_peak_memory_stats()
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    f16 = enc.embed(model, x)
    out = model(pixel_values=x)
    cls = out.last_hidden_state[:, 0].float().cpu().numpy()
with torch.inference_mode():
    f32 = enc.embed(model, x)
print("slide", bid, "shape", f16.shape, "finite", np.isfinite(f16).all(), "max|v|", np.abs(f16).max())
print("pooler == last_hidden_state[:,0]:", np.allclose(f16, cls, atol=1e-3))
n = f16 / np.linalg.norm(f16, axis=1, keepdims=True)
S = n @ n.T; off = S[~np.eye(len(S), dtype=bool)]
print("pairwise cos off-diag: min %.3f mean %.3f max %.3f" % (off.min(), off.mean(), off.max()))
print("tile0 vs tile1 cos %.4f, L2 %.3f" % (S[0, 1], np.linalg.norm(f16[0] - f16[1])))
m = f32 / np.linalg.norm(f32, axis=1, keepdims=True)
print("fp16 vs fp32 cos: min %.5f" % (n * m).sum(1).min())
print("fp16 storage roundtrip max abs err", np.abs(f16.astype(np.float16).astype(np.float32) - f16).max())
# throughput probe at batch 128/256
for b in (128, 256):
    xb = x.repeat(b // 64, 1, 1, 1)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(5): enc.embed(model, xb)
    torch.cuda.synchronize()
    print(f"batch {b}: {5*b/(time.time()-t):.0f} tiles/s, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
