"""Validate a brain bank's case metadata against the MJFF / 10,000 Brains CDE template (Stage 1 of the
AI-Ready Path-ND doc: "validate slide metadata against required Path-ND CDEs ... remediate or flag").

    python foundation/cde/validate.py <metadata.csv> [--out DIR] [--map aliases.json]

What it checks, per field in spec.py:
  * column present (exact name, or a normalised / aliased header; the mapping used is reported);
  * required fields are filled;
  * type and allowed values: enums (case/spacing differences are reported as auto-fixable),
    numeric ranges, ISO 8601 dates, stain vocabulary, anatomy codes, diagnosis codes;
  * cross-field consistency, using only rules that follow directly from NIA-AA 2012:
      Thal phase -> A score (0->A0, 1-2->A1, 3->A2, 4-5->A3), Braak tangle stage -> B (0->B0, I-II->B1,
      III-IV->B2, V-VI->B3), A0 -> ABC "none", A>=1 -> not "none", "high" needs A3+B3+C>=2,
      B0/B1 with A>=1 -> "low"; age at onset <= age at death; birth <= death <= tissue received
      <= blocks processed <= staining completed.
Outputs in --out (default: next to the input):
  cde_report.md   aggregate only (completeness and error counts per field, readiness score) - safe to share
  cde_issues.csv  one row per problem, with row numbers and offending values - KEEP LOCAL (may contain donor data)
  cde_fixed.csv   the input with auto-fixable values normalised (case, separators) - KEEP LOCAL
"""
import argparse, json, re, sys
from datetime import date
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spec import FIELDS, DIAGNOSIS, ANATOMY, STAINS  # noqa: E402

ALIASES = {  # common bank column names -> CDE field
    "subject_id": "Subject/Participant ID", "participant_id": "Subject/Participant ID", "pathnd_id": "Subject/Participant ID",
    "donor": "Brain bank identifier", "donor_id": "Brain bank identifier", "case_id": "Brain bank identifier",
    "sex": "Sex assigned at birth", "age_at_death": "Age at death", "age": "Age at death",
    "pmi": "Postmortem interval (hours)", "pmi_hours": "Postmortem interval (hours)",
    "brain_weight": "Whole brain weight (grams)", "brain_weight_grams": "Whole brain weight (grams)",
    "adnc": "NIA-AA Alzheimer's disease neuropathologic change (ABC score)",
    "nia_aa_adnc_score": "NIA-AA Alzheimer's disease neuropathologic change (ABC score)",
    "braak": "Braak Tangle stage", "path_braak_neurofibrillary_tangle_stage": "Braak Tangle stage",
    "thal": "Thal phase: Amyloid beta", "path_thal": "Thal phase: Amyloid beta",
    "late_tdp43_score": "LATE TDP-43 Score", "arteriolosclerosis_severity": "Arteriolosclerosis severity",
    "apoe": "APOE genotype from NACC neuropathology data", "apoe_status": "APOE genotype from NACC neuropathology data",
    "education_years": "Number of years of education", "mckeith": "McKeith", "path_mckeith": "McKeith",
    "stains": "List of histological stains applied to tissue section", "regions": "Brain Region Identifiers",
    "institution": "The name of the institution where the data was collected", "hemisphere": "Hemisphere",
    "scanner_manufacturer": "Whole slide scanner manufacturer", "scanner_model": "Whole slide scanner model",
    "objective": "Scanning objective magnification", "dementia": "Dementia at death?",
    "highest_level_of_education": "Highest level of educational attainment completed by participant",
}
ROMAN = {"0": 0, "i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6}
DATE_ORDER = ["Date of birth", "Date of death as registered in the assessments database",
              "Date the brain tissue was received by the brain bank", "Date fixed tissue blocks were processed by the brain bank",
              "Date histological staining completed by the brain bank"]
SPEC = {f[0]: dict(type=f[1], req=f[2], allowed=f[3], prio=f[4]) for f in FIELDS}
NUMERICISH = {"numeric", "integer", "float"}


def norm(s):
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def map_columns(cols, extra=None):
    al = {norm(k): v for k, v in {**ALIASES, **(extra or {})}.items()}
    by_norm = {norm(f): f for f in SPEC}
    m = {}
    for c in cols:
        f = c if c in SPEC else by_norm.get(norm(c)) or al.get(norm(c))
        if f and f not in m.values():
            m[c] = f
    return m


def empty(v):
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() in ("", "nan", "NaN", "None", "NA", "N/A")


def as_num(v):
    s = str(v).strip().lower()
    if s in ROMAN:
        return float(ROMAN[s])
    s = s.rstrip("+")                                   # "90+" ages
    return float(s)


def check_value(field, v):
    """-> (ok, fixed_value_or_None, problem_or_None)."""
    sp = SPEC[field]; t, allowed = sp["type"], sp["allowed"]
    s = str(v).strip()
    if allowed == "iso_date":
        try:
            date.fromisoformat(s); return True, None, None
        except ValueError:
            try:
                d = pd.to_datetime(s, errors="raise"); return False, d.date().isoformat(), "date not ISO 8601 (fixable)"
            except Exception:
                return False, None, "not a date"
    if allowed == "diagnosis":
        u = s.upper().replace(" ", "_").replace("-", "_")
        if s in DIAGNOSIS:
            return True, None, None
        return (False, u, "diagnosis code case/spacing (fixable)") if u in DIAGNOSIS else (False, None, "not a diagnosis code")
    if allowed in ("stains", "anatomy"):
        vocab = STAINS if allowed == "stains" else list(ANATOMY)
        items = [x.strip() for x in re.split(r"[;,|]", s.strip("[]")) if x.strip()]
        lower = {x.lower(): x for x in vocab}
        fixed, bad = [], []
        for x in items:
            x2 = x.strip("'\"")
            if x2 in vocab: fixed.append(x2)
            elif x2.lower() in lower: fixed.append(lower[x2.lower()])
            else: bad.append(x2)
        if bad:
            return False, None, f"unknown {allowed} term(s): {', '.join(bad[:5])}"
        out = ";".join(fixed)
        return (True, None, None) if out == s else (False, out, f"{allowed} list formatting/case (fixable)")
    if isinstance(allowed, dict):
        try:
            x = as_num(s)
        except ValueError:
            return False, None, "not a number"
        if not allowed["min"] <= x <= allowed["max"]:
            return False, None, f"out of range [{allowed['min']}, {allowed['max']}]"
        if s.endswith("+"):
            return False, str(x), "top-coded value like 90+ (fixable to number, but flags censoring)"
        return True, None, None
    if isinstance(allowed, list):
        if t in NUMERICISH or all(isinstance(a, (int, float)) for a in allowed):
            try:
                x = as_num(s)
            except ValueError:
                return False, None, f"not one of {allowed}"
            if any(abs(x - a) < 1e-9 for a in allowed):
                if s.lower() in ROMAN and s != "0":
                    return False, str(ROMAN[s.lower()]), "roman numeral (fixable)"
                return True, None, None
            return False, None, f"not one of {allowed}"
        if s in allowed:
            return True, None, None
        lower = {str(a).lower().replace(" ", "_"): a for a in allowed}
        k = s.lower().replace(" ", "_").replace("-", "_")
        if k in lower:
            return False, str(lower[k]), "case/spacing (fixable)"
        return False, None, f"not an allowed value"
    if t in NUMERICISH:
        try:
            as_num(s); return True, None, None
        except ValueError:
            return False, None, "not a number"
    return True, None, None


def a_from_thal(t): return None if t is None else (0 if t == 0 else 1 if t <= 2 else 2 if t <= 3 else 3)
def b_from_braak(b): return None if b is None else (0 if b == 0 else 1 if b <= 2 else 2 if b <= 4 else 3)


def cross_checks(row):
    g = lambda f: None if f not in row or empty(row[f]) else row[f]
    num = lambda f: (lambda v: None if v is None else (lambda: as_num(v))())(g(f))
    probs = []
    try:
        thal, braak = num("Thal phase: Amyloid beta"), num("Braak Tangle stage")
        A, B, C = num("NIA-AA A criteria (pathological)"), num("NIA-AA B criteria (pathological)"), num("NIA-AA C criteria (pathological)")
    except ValueError:
        return probs
    abc = g("NIA-AA Alzheimer's disease neuropathologic change (ABC score)")
    abc = str(abc).strip().lower() if abc is not None else None
    if thal is not None and A is not None and a_from_thal(thal) != A:
        probs.append(("NIA-AA A criteria (pathological)", f"A={A:g} but Thal {thal:g} implies A{a_from_thal(thal)}"))
    if braak is not None and B is not None and b_from_braak(braak) != B:
        probs.append(("NIA-AA B criteria (pathological)", f"B={B:g} but Braak {braak:g} implies B{b_from_braak(braak)}"))
    A = A if A is not None else a_from_thal(thal)
    B = B if B is not None else b_from_braak(braak)
    if abc in ("none", "not ad", "not_ad"):
        abc = "none"
    if abc and A is not None:
        if A == 0 and abc != "none":
            probs.append(("NIA-AA Alzheimer's disease neuropathologic change (ABC score)", f"A0 (no amyloid) but ABC '{abc}'"))
        if A >= 1 and abc == "none":
            probs.append(("NIA-AA Alzheimer's disease neuropathologic change (ABC score)", f"A{A:g} but ABC 'none'"))
        if abc == "high" and not (A == 3 and (B is None or B == 3) and (C is None or C >= 2)):
            probs.append(("NIA-AA Alzheimer's disease neuropathologic change (ABC score)", "ABC 'high' needs A3, B3 and C2-3"))
        if A >= 1 and B is not None and B <= 1 and abc not in ("low",):
            probs.append(("NIA-AA Alzheimer's disease neuropathologic change (ABC score)", f"A{A:g} with B{B:g} should be 'low', got '{abc}'"))
    try:
        on, death = num("Age at onset"), num("Age at death")
        if on is not None and death is not None and on > death:
            probs.append(("Age at onset", f"onset {on:g} after death {death:g}"))
    except ValueError:
        pass
    ds = []
    for f in DATE_ORDER:
        v = g(f)
        try:
            ds.append((f, date.fromisoformat(str(v).strip())) if v is not None else None)
        except ValueError:
            ds.append(None)
    known = [d for d in ds if d]
    for (f1, d1), (f2, d2) in zip(known, known[1:]):
        if d2 < d1:
            probs.append((f2, f"date earlier than '{f1}'"))
    return probs


def validate(df, extra_aliases=None):
    m = map_columns(df.columns, extra_aliases)
    D = df.rename(columns=m)
    issues, fixed = [], D.astype(object).copy()
    for f in SPEC:
        if f not in D:
            continue
        for i, v in D[f].items():
            if empty(v):
                if SPEC[f]["req"] == "required":
                    issues.append((i, f, "required value missing", ""))
                continue
            ok_, fx, prob = check_value(f, v)
            if not ok_:
                issues.append((i, f, prob, str(v)[:80]))
                if fx is not None:
                    fixed.at[i, f] = fx
    for i, row in D.iterrows():
        for f, p in cross_checks(row):
            issues.append((i, f, "inconsistent: " + p, ""))
    return m, D, fixed, pd.DataFrame(issues, columns=["row", "field", "problem", "value"])


def report(m, D, I, n, src):
    present = [f for f in SPEC if f in D]
    rows = []
    for f, sp in SPEC.items():
        filled = int(D[f].map(lambda v: not empty(v)).sum()) if f in D else 0
        bad = I[(I.field == f) & ~I.problem.str.contains("missing")]
        fixable = int(bad.problem.str.contains("fixable").sum())
        rows.append(dict(field=f, prio=sp["prio"], req=sp["req"], present=f in D, filled=filled,
                         invalid=len(bad) - fixable, fixable=fixable))
    R = pd.DataFrame(rows)
    def score(sub):
        if not len(sub): return float("nan")
        return 100 * ((sub.filled - sub.invalid).clip(lower=0) / max(1, n)).mean()
    req = R[R.req == "required"]; p1 = R[R.prio == 1]
    req_ok = int(((req.filled == n) & (req.invalid == 0)).sum())
    md = [f"# CDE validation: {Path(src).name}", "",
          f"{n} cases, {len(D.columns)} columns; {len(present)} of {len(SPEC)} CDE fields found "
          f"({len(m) - sum(1 for c, f in m.items() if c == f)} via header aliases).", "",
          f"- **Required fields complete and valid:** {req_ok} of {len(req)}",
          f"- **Readiness (required fields):** {score(req):.0f}%   **(priority-1 fields):** {score(p1):.0f}%   **(all fields):** {score(R):.0f}%",
          f"- **Problems:** {len(I)} ({int(I.problem.str.contains('fixable').sum())} auto-fixable, "
          f"{int(I.problem.str.startswith('inconsistent').sum())} cross-field inconsistencies)", "",
          "Readiness = mean over fields of the share of cases with a valid value. Row-level problems are in "
          "cde_issues.csv (keep local).", "",
          "| field | priority | required | in file | filled | invalid | auto-fixable |", "|---|---|---|---|---|---|---|"]
    for r in R.sort_values(["req", "prio"], key=lambda s: s.map({"required": 0, "nullable": 1, "conditional": 2}) if s.name == "req" else s.fillna(9)).itertuples():
        md.append(f"| {r.field} | {int(r.prio) if r.prio == r.prio and r.prio else '-'} | {r.req} | {'yes' if r.present else '**no**'} | {r.filled}/{n} | {r.invalid} | {r.fixable} |")
    kinds = I.assign(kind=I.problem.str.replace(r":.*", "", regex=True)).groupby(["field", "kind"]).size().reset_index(name="n")
    if len(kinds):
        md += ["", "## Problem types", "", "| field | problem | cases |", "|---|---|---|"]
        md += [f"| {k.field} | {k.kind} | {k.n} |" for k in kinds.sort_values("n", ascending=False).head(40).itertuples()]
    unmapped = [c for c in D.columns if c not in SPEC]
    if unmapped:
        md += ["", f"Columns not matched to any CDE field ({len(unmapped)}): " + ", ".join(f"`{c}`" for c in unmapped[:30])]
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file"); ap.add_argument("--out"); ap.add_argument("--map", help="JSON {column: CDE field}")
    a = ap.parse_args()
    src = Path(a.file)
    df = pd.read_excel(src) if src.suffix in (".xlsx", ".xls") else pd.read_csv(src)
    extra = json.load(open(a.map)) if a.map else None
    m, D, fixed, I = validate(df, extra)
    out = Path(a.out) if a.out else src.parent
    out.mkdir(parents=True, exist_ok=True)
    (out / "cde_report.md").write_text(report(m, D, I, len(df), src))
    I.to_csv(out / "cde_issues.csv", index=False); fixed.to_csv(out / "cde_fixed.csv", index=False)
    print((out / "cde_report.md").read_text()[:1500])


if __name__ == "__main__":
    main()
