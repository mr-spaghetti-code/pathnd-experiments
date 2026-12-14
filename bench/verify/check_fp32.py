"""Independent fp32 recompute of 16 tiles per encoder (official/torchvision preprocessing, no autocast)
vs stored fp16-autocast feats. GPU, run under flock /tmp/bench_gpu.lock."""
import sys, numpy as np, pandas as pd, openslide, torch, importlib
from torchvision import transforms as Tv
sys.path.insert(0, ".")
s = pd.read_csv("slides.csv"); bid = s.blind_id.iloc[37]; svs = s.svs.iloc[37]
c = np.load(f"tiles/{bid}.npz")["coords"][:16]; sl = openslide.OpenSlide(svs)
ims = [sl.read_region((int(x), int(y)), 0, (224, 224)).convert("RGB") for x, y in c]
IMN = Tv.Compose([Tv.ToTensor(), Tv.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
HALF = Tv.Compose([Tv.ToTensor(), Tv.Normalize((0.5,) * 3, (0.5,) * 3)])
from transformers import AutoModel, AutoImageProcessor
def cos(a, b): a, b = a / np.linalg.norm(a, axis=1, keepdims=True), b / np.linalg.norm(b, axis=1, keepdims=True); return (a * b).sum(1)
for name in ["neurofm", "phikon_v2", "midnight", "dinov2_l", "dinov2_s"]:
    stored = np.load(f"emb/{name}/{bid}.npz")["feats"].astype(np.float32)[:16]
    with torch.no_grad():
        if name == "neurofm":
            m, _ = importlib.import_module("encoders.neurofm").build(); m = m.float()
            ref = m(torch.stack([IMN(i) for i in ims]).cuda()).cpu().numpy()
        elif name == "phikon_v2":
            m = AutoModel.from_pretrained("owkin/phikon-v2").eval().cuda(); pr = AutoImageProcessor.from_pretrained("owkin/phikon-v2")
            ref = m(**{k: v.cuda() for k, v in pr(ims, return_tensors="pt").items()}).last_hidden_state[:, 0].cpu().numpy()
        elif name == "midnight":
            m = AutoModel.from_pretrained("kaiko-ai/midnight", dtype=torch.float32).eval().cuda()
            h = m(pixel_values=torch.stack([HALF(i) for i in ims]).cuda()).last_hidden_state
            ref = torch.cat([h[:, 0], h[:, 1:].mean(1)], -1).cpu().numpy()
        else:
            m = AutoModel.from_pretrained(f"facebook/dinov2-{'large' if name=='dinov2_l' else 'small'}").eval().cuda()
            ref = m(pixel_values=torch.stack([IMN(i) for i in ims]).cuda()).last_hidden_state[:, 0].cpu().numpy()
    cs = cos(stored, ref); offd = cos(np.roll(stored, 1, 0), ref)
    print(f"{name:10s} stored-vs-fp32 cos min {cs.min():.5f} mean {cs.mean():.5f} | mismatched-row cos mean {offd.mean():.3f} | rel L2 err max {np.max(np.linalg.norm(stored-ref,axis=1)/np.linalg.norm(ref,axis=1)):.4f}", flush=True)
    del m; torch.cuda.empty_cache()
