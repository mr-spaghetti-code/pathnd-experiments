"""Retrieval-quality benchmark for tile similarity search. Re-runnable as encoders are added.

Usage (CPU only; memory cap is mandatory on this machine):
    CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=300M \
        nice -n 19 ../../bench/.venv/bin/python -u benchmark.py [encoder ...]
Default encoders: every bench/emb/<name>/ that covers all slides in slides.csv, plus a `random` ranking.
Writes benchmark.json and benchmark.md next to this file.

Metric: precision@10 (fraction of the 10 nearest tiles, by cosine similarity, sharing the query's label).
Exact search: float32 dot products over row blocks, with a running top-10 (no approximation).
Pools (the query's own donor -- all 8 of its slides -- is always excluded):
  region_any   region label; pool = all other-donor tiles, any stain           (region queries)
  region_same  region label; pool = other-donor tiles of the query's stain     (region queries; = search.query default)
  stain        stain label;  pool = all other-donor tiles                      (region queries, same top-10 as region_any)
  layer        cortical layer; queries AND pool restricted to layer-labelled tiles (DLPFC/MTG, aligned slides),
               other donors, any stain                                          (layer queries)
Queries: fixed seeded samples (N_QUERIES from all tiles; N_QUERIES from labelled tiles), identical for every encoder.
CI: 95% percentile bootstrap over query donors (resample donors with replacement, pool their queries).
`random` = uniform random scores through the same masks/top-10 path (empirical chance level).
"""
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent.parent / "bench"
sys.path.insert(0, str(HERE))
import search  # noqa: E402  (also used for the smoke test)
from index import donor_hash  # noqa: E402

SEED, N_QUERIES, K, N_BOOT, BLOCK = 0, 3000, 10, 1000, 4096
torch.set_num_threads(8)
NEG = torch.tensor(-1e9)


# ---------------------------------------------------------------- data
def metadata():
    """Row-aligned labels for all tiles (same row order as index.py: slides.csv order x tile order)."""
    df = pd.read_csv(BENCH / "slides.csv")
    region, stain, donor, layer = [], [], [], []
    for row in df.itertuples():
        n = len(np.load(BENCH / "tiles" / f"{row.blind_id}.npz")["coords"])
        L = np.load(BENCH / "tiles" / f"{row.blind_id}_layers.npz")
        names = L["layer_names"].astype(str)
        layer += [names[k] if k >= 0 else "" for k in L["layer_label"]]
        region += [row.region_short] * n; stain += [row.stain] * n; donor += [donor_hash(row.donor)] * n
    codes = lambda a: np.unique(np.asarray(a), return_inverse=True)[1].astype(np.int32)
    layer = np.asarray(layer)
    lay_c = codes(layer); lay_c[layer == ""] = -1
    return df, dict(region=codes(region), stain=codes(stain), donor=codes(donor), layer=lay_c)


def encoders_available(df):
    out = []
    for d in sorted((BENCH / "emb").iterdir()):
        n = sum((d / f"{b}.npz").exists() for b in df.blind_id)
        (out.append(d.name) if n == len(df) else print(f"skip {d.name}: {n}/{len(df)} slides"))
    return out


def matrix(enc, df):
    """(N,D) float16 L2-normalised matrix: memory-mapped from index_<enc>.npz if built, else assembled from emb/."""
    p = HERE / f"index_{enc}.npz"
    if p.exists():
        return search._mmap_npz_member(p, "feats")
    parts = []
    for b in df.blind_id:
        z = np.load(BENCH / "emb" / enc / f"{b}.npz")
        # row alignment with metadata(): same tiles, same order (a short slide would shift every later label)
        assert (z["coords"] == np.load(BENCH / "tiles" / f"{b}.npz")["coords"]).all(), f"{enc}/{b}: coords mismatch"
        f = z["feats"].astype(np.float32)
        f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
        parts.append(f.astype(np.float16))
    return np.concatenate(parts)


# ---------------------------------------------------------------- exact masked top-k
def topk_masked(F, qrows, pool_rows, masks, rng=None):
    """For each mask fn -> (Q,K) top-K pool rows by cosine. F None => random scores (chance baseline).

    masks: {name: fn(q_idx_tensor_cols, block_rows) -> bool (Q,B) allowed}. Blocks of BLOCK pool rows.
    """
    Q = len(qrows)
    best = {m: (torch.full((Q, K), -2e9), torch.full((Q, K), -1, dtype=torch.long)) for m in masks}
    q = None if F is None else torch.from_numpy(np.asarray(F[qrows], np.float32))
    for s in range(0, len(pool_rows), BLOCK):
        br = pool_rows[s:s + BLOCK]
        if F is None:
            sc = torch.from_numpy(rng.random((Q, len(br)), dtype=np.float32))
        else:
            sc = q @ torch.from_numpy(np.asarray(F[br], np.float32)).T     # (Q,B) cosine
        brt = torch.from_numpy(br)
        for m, fn in masks.items():
            v = torch.where(fn(br), sc, NEG)
            bv, bi = best[m]
            cv = torch.cat([bv, v], 1)
            ci = torch.cat([bi, brt.expand(Q, -1)], 1)
            tv, ti = cv.topk(K, dim=1)
            best[m] = (tv, ci.gather(1, ti))
    return {m: bi.numpy() for m, (bv, bi) in best.items()}


def boot_ci(hits, qdonor, rng):
    """Mean precision and 95% bootstrap CI, resampling query donors."""
    u, inv = np.unique(qdonor, return_inverse=True)
    s, n = np.bincount(inv, hits), np.bincount(inv) * K
    idx = rng.integers(0, len(u), (N_BOOT, len(u)))
    b = s[idx].sum(1) / n[idx].sum(1)
    return float(s.sum() / n.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ---------------------------------------------------------------- main
def main(argv):
    t_all = time.time()
    df, M = metadata()
    N = len(M["region"])
    encs = argv or encoders_available(df)
    encs = [e for e in encs if e != "random"] + ["random"]
    rng = np.random.default_rng(SEED)
    q_reg = np.sort(rng.choice(N, N_QUERIES, replace=False))
    labelled = np.flatnonzero(M["layer"] >= 0)
    q_lay = np.sort(rng.choice(labelled, min(N_QUERIES, len(labelled)), replace=False))
    all_rows = np.arange(N)

    t = {k: torch.from_numpy(v) for k, v in M.items()}
    qd, qs = t["donor"][q_reg][:, None], t["stain"][q_reg][:, None]
    reg_masks = {"any": lambda br: t["donor"][br][None, :] != qd,
                 "same": lambda br: (t["donor"][br][None, :] != qd) & (t["stain"][br][None, :] == qs)}
    qdl = t["donor"][q_lay][:, None]
    lay_masks = {"layer": lambda br: t["donor"][br][None, :] != qdl}

    results = {}
    for enc in encs:
        t0 = time.time()
        F = None if enc == "random" else matrix(enc, df)
        rr = np.random.default_rng(SEED + 1)
        top = topk_masked(F, q_reg, all_rows, reg_masks, rr)
        topl = topk_masked(F, q_lay, labelled, lay_masks, rr)
        assert (top["any"] >= 0).all() and (topl["layer"] >= 0).all()
        hits = {
            "region_any": (M["region"][top["any"]] == M["region"][q_reg][:, None]).sum(1),
            "region_same": (M["region"][top["same"]] == M["region"][q_reg][:, None]).sum(1),
            "stain": (M["stain"][top["any"]] == M["stain"][q_reg][:, None]).sum(1),
            "layer": (M["layer"][topl["layer"]] == M["layer"][q_lay][:, None]).sum(1),
        }
        res = {}
        for name, h in hits.items():
            qdon = M["donor"][q_lay] if name == "layer" else M["donor"][q_reg]
            p, lo, hi = boot_ci(h, qdon, np.random.default_rng(SEED + 2))  # same draws for every encoder
            res[name] = dict(p10=p, lo=lo, hi=hi, n_queries=int(len(h)), n_donors=int(len(np.unique(qdon))))
        res["dim"] = None if F is None else int(F.shape[1])
        res["seconds"] = round(time.time() - t0, 1)
        results[enc] = res
        print(enc, {k: round(v["p10"], 3) for k, v in res.items() if isinstance(v, dict)}, f"{res['seconds']}s", flush=True)
        del F, top, topl

    # Smoke test via the importable module (also exercises search.py end to end).
    smoke = smoke_test()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    meta = dict(seed=SEED, k=K, n_queries_region=len(q_reg), n_queries_layer=len(q_lay), n_boot=N_BOOT,
                n_tiles=N, n_labelled=int(len(labelled)), peak_rss_mib=round(peak), seconds=round(time.time() - t_all))
    (HERE / "benchmark.json").write_text(json.dumps(dict(meta=meta, results=results, smoke=smoke), indent=1))
    write_md(meta, results, smoke)
    print(f"done in {meta['seconds']}s, peak RSS {peak:.0f} MiB")


def smoke_test(enc="midnight", seed=7):
    """One example query through search.query (defaults: same stain, other donors), top-10 hit regions."""
    ix = search.load(enc)
    rows = np.flatnonzero(ix.layer != "")              # pick a layer-labelled cortical tile for a richer example
    row = int(np.random.default_rng(seed).choice(rows))
    search.query(int(rows[0]), k=10, encoder=enc)     # warm-up (page in the memory-mapped matrix)
    t0 = time.perf_counter(); hits = search.query(row, k=10, encoder=enc); ms = (time.perf_counter() - t0) * 1e3
    return dict(encoder=enc, row=row, bid=str(ix.bid[row]), region=str(ix.region[row]), stain=str(ix.stain[row]),
                layer=str(ix.layer[row]), ms=round(ms, 1),
                hits=[dict(bid=h["bid"], region=h["region"], stain=h["stain"], layer=h["layer"],
                           score=round(h["score"], 4)) for h in hits])


def write_md(meta, results, smoke):
    cols = [("region_any", "region (any stain)"), ("region_same", "region (same stain)"),
            ("stain", "stain"), ("layer", "cortical layer")]
    order = sorted(results, key=lambda e: (e == "random", -results[e]["region_same"]["p10"]))
    L = ["# Tile retrieval benchmark: precision@10", "",
         f"{meta['n_tiles']} tiles (672 slides x 256, 84 donors). Exact cosine search. Query donor always excluded. "
         f"{meta['n_queries_region']} region/stain queries sampled from all tiles; {meta['n_queries_layer']} layer queries "
         f"from the {meta['n_labelled']} layer-labelled tiles (DLPFC/MTG, pool = labelled tiles only). "
         f"Values: P@10 [95% CI, bootstrap over query donors, {meta['n_boot']} draws]. "
         "`random` = random ranking through the same masks (chance level). See benchmark.py docstring for pool definitions.", "",
         "| encoder | dim | " + " | ".join(c for _, c in cols) + " |",
         "|---|---|" + "---|" * len(cols)]
    for e in order:
        r = results[e]
        L.append(f"| {e} | {r['dim'] or '-'} | " + " | ".join(
            f"{r[k]['p10']:.3f} [{r[k]['lo']:.3f}, {r[k]['hi']:.3f}]" for k, _ in cols) + " |")
    L += ["", f"Run: {meta['seconds']} s total, peak RSS {meta['peak_rss_mib']} MiB.", "",
          "## Smoke test (search.query, midnight, same stain, other donors, k=10)", "", "```",
          f"query {smoke['bid']} row {smoke['row']}: region={smoke['region']} stain={smoke['stain']} "
          f"layer={smoke['layer'] or '-'}  ({smoke['ms']} ms)",
          *[f"{i + 1:2d}. {h['bid']}  {h['region']:7s} {h['stain']}  layer={h['layer'] or '-':8s} "
            f"score={h['score']:.3f}" for i, h in enumerate(smoke["hits"])],
          f"region matches: {sum(h['region'] == smoke['region'] for h in smoke['hits'])}/10; "
          f"scores {smoke['hits'][0]['score']:.3f} .. {smoke['hits'][-1]['score']:.3f}", "```", ""]
    (HERE / "benchmark.md").write_text("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
