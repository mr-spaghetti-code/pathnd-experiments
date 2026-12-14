"""Job 1: label-free continued pretraining of DINOv2-S (facebook/dinov2-small) on brain IHC tiles.

DINO self-distillation (Caron et al. 2021) with a fresh projection head, starting from the
pretrained backbone. Student = teacher init; teacher = EMA of student. 2 global crops (224) and
6 local crops (98) per 256x256 level-0 region from upgrade/ssl/pool.npz. Colour augmentation is mild
on purpose (stain colour carries the signal in IHC). Backbone frozen for the first FREEZE steps so
the random head does not wreck it. Fixed settings (pre-specified in NOTES.md), not tuned.

  flock /tmp/bench_gpu.lock .venv/bin/python upgrade/ssl/train_dino.py --hours 6.0
  --smoke : 60 steps, no checkpoint, prints throughput
Outputs: models/dinov2_s_brain/ (teacher backbone, HF format), upgrade/ssl/ckpt/, logs/ssl_train.log
"""
import argparse, json, math, os, sys, time, random
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import openslide
from PIL import Image, ImageFilter
from torchvision import transforms as T
from transformers import AutoModel

B = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
HP = dict(bs=128, n_local=6, global_px=224, local_px=98, global_scale=(0.32, 1.0), local_scale=(0.05, 0.32),
          out_dim=16384, hidden=2048, bottleneck=256, lr_backbone=5e-5, lr_head=5e-4, warmup=1000, freeze=1500,
          wd=(0.04, 0.2), ema=(0.994, 1.0), t_student=0.1, t_teacher=(0.04, 0.06), t_teacher_warm_frac=0.2,
          center_m=0.9, clip=3.0, workers=24, seed=0)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Pool(torch.utils.data.Dataset):
    def __init__(s, n_items):
        z = np.load(HERE / "pool.npz"); s.svs, s.slide, s.coords = z["svs"], z["slide"], z["coords"]
        s.n = n_items; s.h = {}
        cj = T.RandomApply([T.ColorJitter(0.2, 0.2, 0.1, 0.02)], p=0.8)
        flip = [T.RandomHorizontalFlip(), T.RandomVerticalFlip()]
        norm = [T.ToTensor(), T.Normalize(MEAN, STD)]
        blur = lambda p: T.RandomApply([T.GaussianBlur(9, (0.1, 2.0))], p=p)
        s.g1 = T.Compose([T.RandomResizedCrop(HP["global_px"], HP["global_scale"], interpolation=T.InterpolationMode.BICUBIC), *flip, cj, blur(1.0), *norm])
        s.g2 = T.Compose([T.RandomResizedCrop(HP["global_px"], HP["global_scale"], interpolation=T.InterpolationMode.BICUBIC), *flip, cj, blur(0.1), *norm])
        s.lc = T.Compose([T.RandomResizedCrop(HP["local_px"], HP["local_scale"], interpolation=T.InterpolationMode.BICUBIC), *flip, cj, blur(0.5), *norm])

    def __len__(s):
        return s.n

    def __getitem__(s, _):
        i = random.randrange(len(s.coords))
        p = s.svs[s.slide[i]]
        if p not in s.h:
            if len(s.h) > 64:
                s.h.clear()
            s.h[p] = openslide.OpenSlide(p)
        x, y = s.coords[i]
        im = s.h[p].read_region((int(x), int(y)), 0, (256, 256)).convert("RGB")
        im = im.rotate(90 * random.randrange(4))
        return [s.g1(im), s.g2(im)] + [s.lc(im) for _ in range(HP["n_local"])]


class Head(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.mlp = nn.Sequential(nn.Linear(d, HP["hidden"]), nn.GELU(), nn.Linear(HP["hidden"], HP["hidden"]), nn.GELU(),
                              nn.Linear(HP["hidden"], HP["bottleneck"]))
        s.last = nn.utils.parametrizations.weight_norm(nn.Linear(HP["bottleneck"], HP["out_dim"], bias=False))
        s.last.parametrizations.weight.original0.data.fill_(1.0)
        s.last.parametrizations.weight.original0.requires_grad = False

    def forward(s, x):
        return s.last(F.normalize(s.mlp(x), dim=-1))


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.bb = AutoModel.from_pretrained("facebook/dinov2-small")
        s.head = Head(s.bb.config.hidden_size)

    def forward(s, crops):  # list of tensors; group by resolution
        out = []
        for grp in (crops[:2], crops[2:]):
            if not grp:
                continue
            x = torch.cat(grp)
            out.append(s.head(s.bb(pixel_values=x).last_hidden_state[:, 0]))
        return torch.cat(out)


def cos(a, b, t):
    return b + (a - b) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--hours", type=float, default=6.0); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(HP["seed"]); random.seed(HP["seed"]); np.random.seed(HP["seed"])
    log_f = open(B / "logs" / ("ssl_smoke.log" if a.smoke else "ssl_train.log"), "a")

    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"; print(line, flush=True); log_f.write(line + "\n"); log_f.flush()

    # throughput-based plan: total steps fitted to the time budget after measuring the first 100 steps
    stu, tea = Net().cuda(), Net().cuda()
    tea.load_state_dict(stu.state_dict())
    for p in tea.parameters():
        p.requires_grad = False
    center = torch.zeros(1, HP["out_dim"], device="cuda")
    bb_p = [p for p in stu.bb.parameters()]; hd_p = [p for p in stu.head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": bb_p, "lr": 0.0, "base": HP["lr_backbone"]},
                             {"params": hd_p, "lr": 0.0, "base": HP["lr_head"]}], weight_decay=HP["wd"][0])
    dl = torch.utils.data.DataLoader(Pool(10 ** 9), batch_size=HP["bs"], num_workers=HP["workers"], pin_memory=True,
                                     persistent_workers=True, prefetch_factor=4)
    it = iter(dl)
    total = 60 if a.smoke else None
    t0 = time.time(); step = 0; budget = a.hours * 3600
    (HERE / "ckpt").mkdir(exist_ok=True)
    log(f"start HP={json.dumps(HP)} hours={a.hours} smoke={a.smoke}")
    while True:
        if total is None and step == 100:
            t100 = time.time()
        if total is None and step == 400:  # steady-state rate, excluding loader start-up
            rate = 300 / (time.time() - t100)
            total = 400 + int(rate * (budget - (time.time() - t0)) * 0.97)
            log(f"measured {rate:.2f} steps/s (steps 100-400) -> total steps {total}")
        T_ = total or 10 ** 6
        frac = step / T_
        if total is not None and step >= total:
            break
        crops = [c.cuda(non_blocking=True) for c in next(it)]
        lr_s = min(1.0, step / HP["warmup"]) * cos(1.0, 0.1, frac)
        for g in opt.param_groups:
            g["lr"] = g["base"] * lr_s * (0.0 if (g["base"] == HP["lr_backbone"] and step < HP["freeze"]) else 1.0)
            g["weight_decay"] = cos(HP["wd"][0], HP["wd"][1], 1 - frac) if False else HP["wd"][0] + (HP["wd"][1] - HP["wd"][0]) * frac
        tt = HP["t_teacher"][0] + (HP["t_teacher"][1] - HP["t_teacher"][0]) * min(1.0, frac / HP["t_teacher_warm_frac"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                to = tea(crops[:2]).float()
            so = stu(crops).float()
        bs = crops[0].shape[0]
        tp = F.softmax((to - center) / tt, dim=-1).chunk(2)
        sl = F.log_softmax(so / HP["t_student"], dim=-1).chunk(2 + HP["n_local"])
        loss, n = 0.0, 0
        for iq, q in enumerate(tp):
            for v, s_ in enumerate(sl):
                if v == iq:
                    continue
                loss = loss + torch.sum(-q * s_, dim=-1).mean(); n += 1
        loss = loss / n
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(stu.parameters(), HP["clip"])
        opt.step()
        with torch.no_grad():
            m = cos(HP["ema"][0], HP["ema"][1], 1 - frac) if False else HP["ema"][1] - (HP["ema"][1] - HP["ema"][0]) * 0.5 * (1 + math.cos(math.pi * frac))
            for ps, pt in zip(stu.parameters(), tea.parameters()):
                pt.mul_(m).add_(ps.detach(), alpha=1 - m)
            center.mul_(HP["center_m"]).add_(to.mean(0, keepdim=True), alpha=1 - HP["center_m"])
        if step % 50 == 0:
            with torch.no_grad():
                pt_all = torch.cat(tp)
                ent = float(-(pt_all * torch.log(pt_all + 1e-12)).sum(-1).mean())
                used = int((pt_all.argmax(-1)).unique().numel())
            el = time.time() - t0
            log(f"step {step}/{total} loss {loss.item():.4f} teacher_ent {ent:.3f} (max {math.log(HP['out_dim']):.2f}) "
                f"protos_used/batch {used} gnorm {gn:.2f} lr {lr_s:.3f} tt {tt:.3f} ema {m:.4f} "
                f"{step * bs / max(el, 1):.0f} img/s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G")
            if not math.isfinite(loss.item()):
                log("NON-FINITE LOSS, abort"); sys.exit(2)
        if not a.smoke and step > 0 and step % 3000 == 0:
            torch.save(tea.bb.state_dict(), HERE / "ckpt" / f"teacher_bb_{step}.pt")
        step += 1
    if not a.smoke:
        out = B / "models" / "dinov2_s_brain"; out.mkdir(parents=True, exist_ok=True)
        tea.bb.save_pretrained(out); json.dump(dict(HP=HP, steps=step, hours=(time.time() - t0) / 3600), open(out / "train_info.json", "w"))
        log(f"saved teacher backbone to {out} after {step} steps")
    log("done")


if __name__ == "__main__":
    main()
