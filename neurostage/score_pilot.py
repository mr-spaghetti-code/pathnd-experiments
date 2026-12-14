"""Score NeuroStage pilot navigator outputs against sealed donor labels.

Reads results/pilot_v0/*.json, the sealed manifest and donor labels, and the viewer request log.
Prints a per-donor table and summary stats: stage error, probability on the true stage,
refusals and views per slide.
"""
import json, glob, collections
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
ROMAN = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}


def stage_int(k):
    """Parse a stage key/value: 3, '3', 'III', 'Braak III', '>=2', '≥2'."""
    if k is None:
        return None
    if isinstance(k, (int, float)):
        return int(k)
    t = str(k).strip().replace("≥", "").replace(">=", "").replace("Braak", "").replace("stage", "").strip()
    return ROMAN[t.upper()] if t.upper() in ROMAN else int(t)
man = pd.read_csv(ROOT / "sealed/pilot_manifest.csv")
don = pd.read_csv(ROOT / "sealed/donors.csv").set_index("donor")
id2donor = dict(zip(man.blind_id, man.donor))

logs = [json.loads(l) for l in open(ROOT / "logs/viewer_requests.jsonl")]
views_by_agent = collections.Counter(r["agent"] for r in logs if r["path"] in ("/view", "/overview"))

rows = []
for f in sorted(glob.glob(str(ROOT / "results/pilot_v0/*.json"))):
    o = json.load(open(f))
    ids = list(o.get("slides", {}))
    donors = {id2donor.get(i) for i in ids}
    assert len(donors) == 1, f"{f}: slides from {donors}"
    d = donors.pop()
    lab = don.loc[d]
    st = o.get("stage", {})
    r = {"agent": o.get("agent_tag"), "stain": o.get("stain"), "refused": o.get("refused", False),
         "views_logged": views_by_agent.get(o.get("agent_tag"), 0),
         "views_self": sum(s.get("views_used", 0) for s in o["slides"].values())}
    if o.get("stain") == "AT":
        true = int(lab.path_braak_neurofibrillary_tangle_stage)
        probs = {stage_int(k): float(v) for k, v in st.get("probs", {}).items()}
        r.update(target="Braak", true=true, pred=stage_int(st.get("best")), p_true=probs.get(true, 0.0),
                 exp=sum(k * v for k, v in probs.items()))
    else:
        true = int(lab.path_cerad)
        probs = {stage_int(k): float(v) for k, v in st.get("probs", {}).items()}
        thal = int(lab.path_thal)
        tl = 0 if thal == 0 else (1 if thal == 1 else 2)
        tlp = {str(stage_int(k)): float(v) for k, v in st.get("thal_lite_probs", {}).items()}
        r.update(target="CERAD", true=true, pred=stage_int(st.get("best")), p_true=probs.get(true, 0.0),
                 exp=sum(k * v for k, v in probs.items()), thal_true=thal, thal_lite_true=tl,
                 p_thal_lite_true=tlp.get(str(tl), None))
    r["abs_err"] = None if r["pred"] is None else abs(int(r["pred"]) - r["true"])
    rows.append(r)

df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.to_string(index=False))
for t, g in df.groupby("target"):
    print(f"\n{t}: n={len(g)}  exact={int((g.abs_err == 0).sum())}  within1={int((g.abs_err <= 1).sum())}  "
          f"mean|err|={g.abs_err.mean():.2f}  mean p(true)={g.p_true.mean():.2f}  "
          f"spearman(pred,true)={g[['pred', 'true']].astype(float).corr('spearman').iloc[0, 1]:.2f}")
print("\nviews per agent (logged):", dict(views_by_agent))
