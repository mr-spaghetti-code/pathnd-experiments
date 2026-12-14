"""Step 3: gated-attention MIL over tiles vs mean pooling, donor-level targets. Hyperparameters are
pre-specified in NOTES.md ("Upgrade v3") and must not be tuned on these results.
Run under the GPU lock:  flock /tmp/bench_gpu.lock .venv/bin/python upgrade/mil.py
"""
import json, sys
import numpy as np, torch, torch.nn as nn

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *  # noqa
from donor_probes import ridge_oof

HP = dict(hid=128, att=64, drop=0.25, lr=2e-4, wd=1e-2, epochs=60, bs=8, train_tiles=128, seeds=5)
dev = "cuda"


class ABMIL(nn.Module):
    def __init__(s, D):
        super().__init__()
        s.enc = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, HP["hid"]), nn.GELU(), nn.Dropout(HP["drop"]))
        s.reg = nn.Parameter(torch.zeros(4, HP["hid"]))
        s.a = nn.Linear(HP["hid"], HP["att"]); s.b = nn.Linear(HP["hid"], HP["att"]); s.w = nn.Linear(HP["att"], 1)
        s.head = nn.Sequential(nn.Dropout(HP["drop"]), nn.Linear(4 * HP["hid"], 1))

    def forward(s, x):  # x: (B, 4, N, D)
        h = s.enc(x) + s.reg[None, :, None, :]
        a = s.w(torch.tanh(s.a(h)) * torch.sigmoid(s.b(h))).softmax(dim=2)  # (B,4,N,1)
        z = (a * h).sum(2).flatten(1)
        return s.head(z).squeeze(-1)


def train_predict(Xtr, ytr, Xte, seed):
    torch.manual_seed(seed); g = torch.Generator(device="cpu").manual_seed(seed)
    m = ABMIL(Xtr.shape[-1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    n = len(ytr)
    for ep in range(HP["epochs"]):
        m.train(); perm = torch.randperm(n, generator=g)
        for i in range(0, n, HP["bs"]):
            idx = perm[i:i + HP["bs"]]
            t = torch.stack([torch.randperm(Xtr.shape[2], generator=g)[:HP["train_tiles"]] for _ in range(4)])
            xb = torch.stack([Xtr[j][torch.arange(4)[:, None], t] for j in idx]).float()
            loss = ((m(xb) - ytr[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        return torch.cat([m(Xte[i:i + 8].float()) for i in range(0, len(Xte), 8)]).cpu().numpy()


def main():
    res, oofs = {}, {}
    old = json.load(open(OUT / "donor_probes_oof.json"))
    for tname, (stain, lab, ymax) in TARGETS.items():
        T = donor_table(stain); dn = T.index.values
        y = lab.loc[dn].values.astype(float); folds = FOLD.loc[dn].values
        assert list(dn) == old[tname]["donors"]
        B = boot_idx(len(dn)); seal = np.array([d in SEALED for d in dn]); Bs = boot_idx(seal.sum())
        out, pr = {}, {}
        for enc in ENCODERS + BASELINES:
            X = torch.tensor(np.stack([np.stack([tiles(enc, T.loc[d, r]) for r in REGIONS]) for d in dn]),
                             dtype=torch.float16, device=dev)
            # deterministic comparator: per-region [mean, q90]
            Xq = np.stack([np.concatenate([np.concatenate([tiles(enc, T.loc[d, r]).mean(0),
                                                           np.quantile(tiles(enc, T.loc[d, r]), 0.9, axis=0)])
                                           for r in REGIONS]) for d in dn])
            clear_cache()
            pq, _, _ = ridge_oof(Xq, y, folds, ymax)
            raw = np.zeros((HP["seeds"], len(dn)))
            for f in np.unique(folds):
                tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
                ytr = torch.tensor(y[tr] / ymax, dtype=torch.float32, device=dev)
                for s in range(HP["seeds"]):
                    raw[s, te] = train_predict(X[tr], ytr, X[te], seed=1000 * s + int(f))
            pm = np.clip(np.rint(raw.mean(0) * ymax), 0, ymax)
            per_seed = [metrics(y, np.clip(np.rint(raw[s] * ymax), 0, ymax))["mae"] for s in range(HP["seeds"])]
            mean_pool = np.array(old[tname]["preds"][f"{enc}@256"])
            pr[f"{enc}:mil"], pr[f"{enc}:meanq90"] = pm, pq
            for name, p in [("mil", pm), ("meanq90", pq)]:
                out[f"{enc}:{name}"] = dict(all=summarise(y, p, B), sealed=summarise(y[seal], p[seal], Bs),
                                            vs_meanpool=paired_mae(y, p, mean_pool, B))
            out[f"{enc}:mil"]["per_seed_mae"] = per_seed
            del X; torch.cuda.empty_cache()
            print(tname, enc, f"mil {out[f'{enc}:mil']['all']['mae']:.3f} meanq90 {out[f'{enc}:meanq90']['all']['mae']:.3f} "
                  f"meanpool {metrics(y, mean_pool)['mae']:.3f}", flush=True)
        for enc in ENCODERS + ["colorhist"]:
            for name in ["mil", "meanq90"]:
                out[f"{enc}:{name}"]["vs_randproj_same_method"] = paired_mae(y, pr[f"{enc}:{name}"], pr[f"randproj:{name}"], B)
        res[tname] = dict(n=len(dn), methods=out, hp=HP)
        oofs[tname] = {k: v.tolist() for k, v in pr.items()}
    json.dump(res, open(OUT / "mil.json", "w"), indent=1)
    json.dump(oofs, open(OUT / "mil_oof.json", "w"))
    L = ["# Bench upgrade, step 3: attention MIL and mean+q90 pooling vs mean pooling (development data)\n",
         "Paired MAE differences, negative = row better. Hyperparameters pre-specified (NOTES.md), not tuned.\n"]
    for t, r in res.items():
        L.append(f"\n## {t} (n = {r['n']})\n")
        L.append("| method | MAE [CI] | exact | Spearman | sealed MAE | vs mean-pool | vs randproj (same method) | per-seed MAE |")
        L.append("|---|---|---|---|---|---|---|---|")
        for m, x in r["methods"].items():
            a = x["all"]; v = x["vs_meanpool"]; rp = x.get("vs_randproj_same_method")
            L.append(f"| {m} | {a['mae']:.2f} [{a['mae_ci'][0]:.2f}, {a['mae_ci'][1]:.2f}] | {a['exact']:.2f} | {a['spearman']:.2f} | "
                     f"{x['sealed']['mae']:.2f} | {v[0]:+.2f} [{v[1][0]:+.2f}, {v[1][1]:+.2f}] | "
                     + (f"{rp[0]:+.2f} [{rp[1][0]:+.2f}, {rp[1][1]:+.2f}]" if rp else "") + " | "
                     + ("/".join(f"{s:.2f}" for s in x.get("per_seed_mae", [])) ) + " |")
    open(OUT / "mil.md", "w").write("\n".join(L))


if __name__ == "__main__":
    main()
