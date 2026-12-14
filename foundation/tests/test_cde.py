"""CDE validator on a synthetic, deliberately messy metadata file (no real donor data)."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cde"))
import validate as V  # noqa: E402


def run(rows):
    m, D, fixed, I = V.validate(pd.DataFrame(rows))
    return m, D, fixed, I


def probs(I, field):
    return " | ".join(I[I.field == field].problem)


def test_aliases_and_fixable_case():
    m, D, fixed, I = run([{"sex": "Female", "age_at_death": 88, "pmi": 6.5, "braak": "IV", "thal": 3}])
    assert m["sex"] == "Sex assigned at birth" and m["pmi"] == "Postmortem interval (hours)"
    assert "fixable" in probs(I, "Sex assigned at birth")
    assert fixed.loc[0, "Sex assigned at birth"] == "female"
    assert "roman numeral (fixable)" in probs(I, "Braak Tangle stage")   # IV -> 4
    assert fixed.loc[0, "Braak Tangle stage"] == "4"


def test_ranges_dates_and_vocab():
    m, D, fixed, I = run([{"Age at death": 130, "Postmortem interval (hours)": 120, "Date of birth": "03/04/1930",
                           "List of histological stains applied to tissue section": "HE; pTau; Bielschowsky",
                           "Brain Region Identifiers": "fl,mfg", "Hemisphere": "Left"}])
    assert "out of range" in probs(I, "Age at death")
    assert "out of range" in probs(I, "Postmortem interval (hours)")
    assert "fixable" in probs(I, "Date of birth")
    assert "Bielschowsky" in probs(I, "List of histological stains applied to tissue section")
    assert "fixable" in probs(I, "Brain Region Identifiers") and fixed.loc[0, "Brain Region Identifiers"] == "FL;MFG"
    assert "fixable" in probs(I, "Hemisphere")


def test_required_missing():
    m, D, fixed, I = run([{"Subject/Participant ID": "", "Age at death": 80}])
    assert "required value missing" in probs(I, "Subject/Participant ID")


def test_nia_aa_consistency():
    F = "NIA-AA Alzheimer's disease neuropathologic change (ABC score)"
    rows = [
        {F: "high", "Thal phase: Amyloid beta": 5, "Braak Tangle stage": 6, "NIA-AA C criteria (pathological)": 3},  # fine
        {F: "high", "Thal phase: Amyloid beta": 2, "Braak Tangle stage": 6, "NIA-AA C criteria (pathological)": 3},  # A1 -> not high
        {F: "low", "Thal phase: Amyloid beta": 0},                                                                   # A0 -> none
        {F: "none", "Thal phase: Amyloid beta": 4},                                                                  # A3 -> not none
        {F: "intermediate", "Thal phase: Amyloid beta": 4, "Braak Tangle stage": 2},                                 # B1 -> low
        {"Thal phase: Amyloid beta": 3, "NIA-AA A criteria (pathological)": 3},                                      # Thal 3 -> A2
    ]
    m, D, fixed, I = run(rows)
    by_row = I[I.problem.str.startswith("inconsistent")].groupby("row").problem.apply(" | ".join)
    assert 0 not in by_row.index
    assert "needs A3" in by_row[1] and "A0" in by_row[2] and "but ABC 'none'" in by_row[3]
    assert "should be 'low'" in by_row[4] and "implies A2" in by_row[5]


def test_date_order_and_onset():
    m, D, fixed, I = run([{"Date of birth": "1930-01-01", "Date of death as registered in the assessments database": "2020-05-01",
                           "Date the brain tissue was received by the brain bank": "2020-04-01",
                           "Age at onset": 90, "Age at death": 85}])
    assert "earlier than" in probs(I, "Date the brain tissue was received by the brain bank")
    assert "after death" in probs(I, "Age at onset")


def test_report_has_no_row_values(tmp_path):
    rows = [{"Brain bank identifier": "SECRET-CASE-1", "sex": "Male", "Age at death": 70}]
    m, D, fixed, I = run(rows)
    md = V.report(m, D, I, 1, "x.csv")
    assert "SECRET-CASE-1" not in md and "Readiness" in md
