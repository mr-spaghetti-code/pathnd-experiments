"""Grey-matter segmentation on SEA-AD, and whether it generalises across brain regions and stains.

Answers research question 3 of the "AI-Ready Path-ND" doc (does one segmentation model work across
regions?) and a stand-in for question 4 (does it transfer across stains? here AT8 vs 6E10 IHC).

Data: segment/data/<bid>.npz from build_gm.py (16 um/px RGB, grey-matter label, `valid` region).
Model: U-Net with an ImageNet ResNet-50 encoder (timm resnet50.a1_in1k, cached locally), trained on
random 6 mm crops; loss and metrics only inside `valid`.
Splits always keep donors apart: test slides come from one donor fold (bench/slides.csv cv_fold),
training slides from the other folds.

Experiments (--exp):
  cv     all regions, both stains; test fold k                       (in-distribution reference)
  loro   train on 3 regions, test the held-out region, fold k        (cross-region)
  stain  train on one stain, test the other, fold k                  (cross-stain)
  final  train on every slide, save segment/gm_unet.pt (for the copilot / new slides; no test)
Per test slide: Dice of grey matter inside `valid`, and predicted vs true grey-matter fraction.
Also a no-learning baseline: Otsu threshold of blurred darkness inside `valid`, with the polarity
chosen per slide using the label (an optimistic, oracle-assisted baseline).
Results: segment/results/<exp>.jsonl (one line per test slide), predictions for cv in segment/pred/.
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parent
P = ROOT.parents[1]
DEV = "cuda"
REGIONS = ["DLPFC", "MTG", "HIP-MEC", "V1-V2"]


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = timm.create_model("resnet50.a1_in1k", pretrained=True, features_only=True)
        ch = self.enc.feature_info.channels()          # [64, 256, 512, 1024, 2048]
        self.up = nn.ModuleList()
        c = ch[-1]
        for skip in reversed(ch[:-1]):
            self.up.append(nn.Sequential(nn.Conv2d(c + skip, skip, 3, padding=1), nn.BatchNorm2d(skip), nn.ReLU(inplace=True),
                                         nn.Conv2d(skip, skip, 3, padding=1), nn.BatchNorm2d(skip), nn.ReLU(inplace=True)))
            c = skip
        self.head = nn.Conv2d(c, 1, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        H, W = x.shape[-2:]
        f = self.enc((x - self.mean) / self.std)
        y = f[-1]
        for blk, skip in zip(self.up, reversed(f[:-1])):
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = blk(torch.cat([y, skip], 1))
        return F.interpolate(self.head(y), size=(H, W), mode="bilinear", align_corners=False)


def load(bids):
    D = {}
    for b in bids:
        z = np.load(ROOT / "data" / f"{b}.npz")
        D[b] = dict(rgb=z["rgb"], gm=z["gm"], valid=z["valid"])
    return D


def augment(x, rng):
    """x: (B,3,h,w) float 0..1 on GPU. Geometric + strong colour jitter so the model can't key on stain colour."""
    if rng.random() < .5: x = x.flip(-1)
    if rng.random() < .5: x = x.flip(-2)
    B = x.shape[0]
    g = torch.empty(B, 3, 1, 1, device=x.device)
    x = x ** g.uniform_(0.7, 1.4)                                  # per-channel gamma: hue/stain shift
    x = x * torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.8, 1.15)
    gray = torch.rand(B, 1, 1, 1, device=x.device) < 0.25
    x = torch.where(gray, x.mean(1, keepdim=True).expand_as(x), x)
    return x.clamp(0, 1)


def crops(D, keys, rng, n, size):
    X, Y, M = [], [], []
    for _ in range(n):
        d = D[keys[rng.integers(len(keys))]]
        vy, vx = d["_vyx"]
        i = rng.integers(len(vy))
        H, W = d["gm"].shape
        y0 = int(np.clip(vy[i] - size // 2, 0, max(0, H - size))); x0 = int(np.clip(vx[i] - size // 2, 0, max(0, W - size)))
        sl = (slice(y0, y0 + size), slice(x0, x0 + size))
        pad = lambda a, v: np.pad(a, [(0, size - a.shape[0]), (0, size - a.shape[1])] + [(0, 0)] * (a.ndim - 2), constant_values=v)
        X.append(pad(d["rgb"][sl], 240)); Y.append(pad(d["gm"][sl], 0)); M.append(pad(d["valid"][sl], 0))
    t = lambda a: torch.from_numpy(np.stack(a)).to(DEV)
    return t(X).permute(0, 3, 1, 2).float() / 255, t(Y).float()[:, None], t(M).float()[:, None]


def train(D, keys, steps, seed, size=384, bs=16):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    for k in keys:
        if "_vyx" not in D[k]:
            D[k]["_vyx"] = np.nonzero(D[k]["valid"][::4, ::4]); D[k]["_vyx"] = (D[k]["_vyx"][0] * 4, D[k]["_vyx"][1] * 4)
    m = UNet().to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps, pct_start=0.1)
    m.train()
    for it in range(steps):
        x, y, msk = crops(D, keys, rng, bs, size)
        x = augment(x, rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = m(x.contiguous(memory_format=torch.channels_last)).float()
        bce = (F.binary_cross_entropy_with_logits(lo, y, reduction="none") * msk).sum() / msk.sum().clamp(min=1)
        p = torch.sigmoid(lo) * msk
        dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + (y * msk).sum() + 1)
        loss = bce + dice
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    m.eval()
    return m


@torch.no_grad()
def predict(m, rgb):
    H, W = rgb.shape[:2]
    Hp, Wp = (H + 31) // 32 * 32, (W + 31) // 32 * 32
    x = np.pad(rgb, [(0, Hp - H), (0, Wp - W), (0, 0)], constant_values=240)
    x = torch.from_numpy(x).to(DEV).permute(2, 0, 1)[None].float() / 255
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p = torch.sigmoid(m(x).float()) + torch.sigmoid(m(x.flip(-1)).float()).flip(-1)
    return (p[0, 0, :H, :W] / 2).cpu().numpy()


def otsu_baseline(rgb, gm, valid):
    v = uniform_filter(255 - rgb.mean(-1).astype(np.float32), 9)[valid]
    if v.size < 100:
        return float("nan")
    h, e = np.histogram(v, 128); c = (e[:-1] + e[1:]) / 2; w = np.cumsum(h); mu = np.cumsum(h * c)
    between = (mu[-1] * w / w[-1] - mu) ** 2 / (w * (w[-1] - w) + 1e-9)
    t = c[np.nanargmax(between)]
    pr = v > t; g = gm[valid]
    dice = lambda a: 2 * (a & g).sum() / max(1, a.sum() + g.sum())
    return float(max(dice(pr), dice(~pr)))


def evaluate(m, D, keys, meta, tag, save_pred=False):
    rows = []
    for k in keys:
        d = D[k]; p = predict(m, d["rgb"]); v = d["valid"]; g = d["gm"][v]; pr = p[v] > 0.5
        rows.append(dict(bid=k, region=meta.loc[k, "region_short"], stain=meta.loc[k, "stain"], fold=int(meta.loc[k, "cv_fold"]),
                         tag=tag, dice=round(float(2 * (pr & g).sum() / max(1, pr.sum() + g.sum())), 4),
                         gm_frac_true=round(float(g.mean()), 4), gm_frac_pred=round(float(pr.mean()), 4),
                         otsu_dice=round(otsu_baseline(d["rgb"], d["gm"], v), 4)))
        if save_pred:
            (ROOT / "pred").mkdir(exist_ok=True)
            np.save(ROOT / "pred" / f"{k}.npy", (p * 255).astype(np.uint8))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["cv", "loro", "stain", "final"], required=True)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()
    meta = pd.read_csv(P / "bench/slides.csv").set_index("blind_id")
    bids = sorted(p.stem for p in (ROOT / "data").glob("*.npz"))
    meta = meta.loc[bids]
    D = load(bids)
    if a.exp == "final":
        m = train(D, list(meta.index), a.steps, seed=0)
        torch.save(m.state_dict(), ROOT / "gm_unet.pt")
        print("saved", ROOT / "gm_unet.pt")
        return
    (ROOT / "results").mkdir(exist_ok=True)
    out = open(ROOT / "results" / f"{a.exp}.jsonl", "a")
    for k in map(int, a.folds.split(",")):
        tr_f, te_f = meta.cv_fold != k, meta.cv_fold == k
        if a.exp == "cv":
            jobs = [("all", tr_f, te_f)]
        elif a.exp == "loro":
            jobs = [(f"holdout:{R}", tr_f & (meta.region_short != R), te_f & (meta.region_short == R)) for R in REGIONS]
        else:
            jobs = [(f"{s}->{t}", tr_f & (meta.stain == s), te_f & (meta.stain == t)) for s, t in [("AT", "I6"), ("I6", "AT")]]
        for tag, tr, te in jobs:
            t0 = time.time()
            m = train(D, list(meta.index[tr]), a.steps, seed=k)
            rows = evaluate(m, D, list(meta.index[te]), meta, tag, save_pred=(a.exp == "cv"))
            for r in rows:
                out.write(json.dumps(r) + "\n")
            out.flush()
            d = pd.DataFrame(rows)
            print(f"fold {k} {tag}: train {tr.sum()} test {te.sum()} slides, median Dice {d.dice.median():.3f} "
                  f"(otsu {d.otsu_dice.median():.3f}), {time.time() - t0:.0f}s", flush=True)
            del m; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
