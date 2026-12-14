"""Plan NeuroStage main-study navigator runs.

Creates sealed/run_plan.csv: one row per run with an opaque tag (no donor info), stain, group
(dev_reserve | sealed | repeat), the 4 slide IDs + regions, and the output path. Also prints, for a
given tag, the assignment block to paste into the navigator prompt.

  python plan_runs.py make            # (re)create the plan (keeps existing tags)
  python plan_runs.py ready           # list runs whose 4 slides are downloaded and that have no result yet
  python plan_runs.py prompt <tag>    # print the assignment text for one run
"""
import sys, secrets, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
PLAN = ROOT / "sealed/run_plan.csv"
ORDER = ["HIP-MEC", "MTG", "DLPFC", "V1-V2"]
N_REPEAT_DONORS = 20


def make():
    man = pd.read_csv(ROOT / "sealed/main_manifest.csv")
    old = pd.read_csv(PLAN) if PLAN.exists() else None
    if old is not None:
        print("plan exists; not regenerating:", len(old), "runs"); return
    rows, used = [], set()
    rng = np.random.default_rng(20261205)
    sealed_donors = sorted(man[man.group == "sealed"].donor.unique())
    repeat = set(rng.choice(sealed_donors, N_REPEAT_DONORS, replace=False))
    for (donor, stain), g in man.groupby(["donor", "stain"]):
        grp = g.group.iloc[0]
        g = g.set_index("region_short").loc[ORDER]
        for kind in [grp] + (["repeat"] if donor in repeat else []):
            while (t := f"m{stain}_{secrets.token_hex(3)}") in used:
                pass
            used.add(t)
            rows.append(dict(tag=t, donor=donor, stain=stain, group=kind,
                             **{f"id_{r}": g.loc[r, "blind_id"] for r in ORDER},
                             out=f"results/main_v1/{t}.json"))
    plan = pd.DataFrame(rows).sample(frac=1, random_state=1)  # shuffle so run order != donor order
    # reserve runs first, then sealed, then repeats
    plan["prio"] = plan.group.map({"dev_reserve": 0, "sealed": 1, "repeat": 2})
    plan.sort_values("prio", kind="stable").drop(columns="prio").to_csv(PLAN, index=False)
    print(plan.group.value_counts().to_dict())


def ready():
    plan = pd.read_csv(PLAN)
    lf = ROOT / "sealed/launched.txt"
    launched = set(lf.read_text().split()) if lf.exists() else set()
    plan = plan[~plan.tag.isin(launched)]
    for r in plan.itertuples():
        ids = [getattr(r, f"id_{x.replace('-', '_')}") for x in ORDER] if False else [r[plan.columns.get_loc(f"id_{x}") + 1] for x in ORDER]
        have = all((ROOT / "data/slides" / f"{i}.svs").exists() for i in ids)
        done = (ROOT / r.out).exists()
        if have and not done:
            print(r.tag, r.group)


def prompt(tag):
    r = pd.read_csv(PLAN).set_index("tag").loc[tag]
    stain = {"AT": "AT (AT8 phospho-tau + pTDP-43 duplex IHC)", "I6": "I6 (Iba1 microglia + 6E10 amyloid-beta duplex IHC)"}[r.stain]
    lines = "\n".join(f"  - {r[f'id_{x}']} : {x}" for x in ORDER)
    print(f"""Agent tag: {tag}
Stain: {stain}
One donor, four slides:
{lines}
Output: /path/to/pathnd/neurostage/{r.out}""")


if __name__ == "__main__":
    {"make": make, "ready": ready, "prompt": lambda: prompt(sys.argv[2])}[sys.argv[1]]()
