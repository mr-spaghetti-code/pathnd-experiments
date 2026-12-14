"""Map the SEA-AD donor table (neurostage/sealed/donors.csv, local) to the CDE template, then validate.
The mapped CSV holds donor data: it stays in this folder (local only). Only cde_report.md is aggregate."""
import sys
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent; P = H.parents[2]
d = pd.read_csv(P / "neurostage/sealed/donors.csv")
s = pd.read_csv(P / "bench/slides.csv")
STAIN = {"AT": "pTau;pTDP-43", "I6": "aBeta;IBA1"}
REG = {"DLPFC": "FL;MFG", "MTG": "TL;MTG", "HIP-MEC": "HIP;PHG", "V1-V2": "OL;StrC;PStrC"}
per = s.groupby("donor").agg(stains=("stain", lambda x: ";".join(sorted({t for v in x for t in STAIN[v].split(";")}))),
                             regions=("region_short", lambda x: ";".join(sorted({t for v in x for t in REG[v].split(";")}))))
out = pd.DataFrame({
    "Brain bank identifier": d.donor,
    "Sex assigned at birth": d.sex,                                   # 'Female'/'Male' -> fixable case
    "Age at death": d.age_at_death,
    "Whole brain weight (grams)": d.brain_weight_grams,
    "NIA-AA Alzheimer's disease neuropathologic change (ABC score)": d.nia_aa_adnc_score,
    "Thal phase: Amyloid beta": d.path_thal,
    "Braak Tangle stage": d.path_braak_neurofibrillary_tangle_stage,
    "NIA-AA C criteria (pathological)": d.path_cerad,                 # CERAD 0-3 = C0-C3
    "LATE TDP-43 Score": d.late_tdp43_score,
    "Arteriolosclerosis severity": d.arteriolosclerosis_severity,
    "McKeith": d.path_mckeith,
    "APOE genotype from NACC neuropathology data": d.apoe_status,
    "Number of years of education": d.education_years,
    "Highest level of educational attainment completed by participant": d.highest_level_of_education,
    "Dementia at death?": d.cog_status.map({1: "Yes", 0: "No"}),
    "The name of the institution where the data was collected": d.institution,
    "Primary neurodegenerative diagnosis (autopsy)": d.primary_dx,
    "List of histological stains applied to tissue section": d.donor.map(per.stains),
    "Brain Region Identifiers": d.donor.map(per.regions),
    "Whole slide scanner manufacturer": "Leica Aperio",
    "Scanning objective magnification": "20",
})
out.to_csv(H / "seaad_as_cde.csv", index=False)
sys.argv = ["validate.py", str(H / "seaad_as_cde.csv"), "--out", str(H)]
sys.path.insert(0, str(H.parent)); import validate; validate.main()
