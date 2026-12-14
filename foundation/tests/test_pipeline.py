"""Regression and smoke tests for the foundation pipeline (Stage 5 of the AI-Ready Path-ND doc).

Run:  bench/.venv/bin/python -m pytest foundation/tests -q
Needs the local SEA-AD slides and foundation/out/ (the frozen reference run). Tests that need data
that isn't on this machine are skipped, not failed.

What is pinned:
  * intake gives exactly the stored out/intake.csv rows for a sample of slides;
  * scan 0.5 reproduces the stored QC numbers and masks (0.4.1 run) on slides that exercise the
    pen-border fix, so a refactor can't silently move the board-brief numbers;
  * run_bank works end to end on the demo bank and fails cleanly on bad manifests;
  * level picking follows um/px, not level numbers.
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest

F = Path(__file__).resolve().parents[1]
P = F.parent
PY = sys.executable
sys.path.insert(0, str(F))
import intake, scan  # noqa: E402

SLIDES = pd.read_csv(P / "bench/slides.csv")
REF = F / "out"
have = lambda p: Path(p).exists()
PEN = ["S60c57e", "S35bf8f"]             # stored pen before/after fix: 17.4 -> 0, 14.2 -> 0
PLAIN = ["S001348", "S016b8b"]


def rows(bids):
    s = SLIDES[SLIDES.blind_id.isin(bids)]
    if not all(have(p) for p in s.svs):
        pytest.skip("SEA-AD slides not on this machine")
    return s


def test_intake_matches_reference(tmp_path):
    s = rows(PEN + PLAIN)
    T = intake.run_intake(s, intake.POLICY, tmp_path, id_col="blind_id", path_col="svs", region_col="region_short")
    ref = pd.read_csv(REF / "intake.csv").set_index("bid").loc[T.bid]
    got = pd.read_csv(tmp_path / "intake.csv").set_index("bid")
    pd.testing.assert_frame_equal(got, ref)


@pytest.mark.parametrize("bid", PEN + PLAIN[:1])
def test_scan_matches_reference(tmp_path, bid):
    r = rows([bid]).iloc[0]
    scan.configure(tmp_path)
    q = scan.scan(r.blind_id, r.svs, r.stain)
    o = json.load(open(REF / "qc" / f"{bid}.json"))
    for k in ["tissue_mm2", "hole_frac", "fold_frac", "pen_mm2", "focus_n", "focus_median", "focus_p10", "mean_od", "family_frac"]:
        assert q[k] == o[k], k
    a, b = np.load(REF / "maps" / f"{bid}.npz"), np.load(tmp_path / "maps" / f"{bid}.npz")
    for k in ["tissue", "holes", "fold", "pen", "pos_frac", "focus"]:
        assert np.array_equal(a[k], b[k]), k


def test_pick_level_by_um():
    class S:                                   # fake slide with 1x/4x/16x pyramid
        level_downsamples = (1.0, 4.0, 16.0)
    assert scan.pick_level(S, 0.5, 8.0) == 2
    assert scan.pick_level(S, 0.25, 8.0) == 2      # 4 um/px is closer to 8 than 1 um/px
    assert scan.pick_level(S, 0.25, 1.0) == 1      # 40x scan: 1 um/px is level 1
    assert scan.pick_level(S, 0.5, 2.0) == 1


def test_missing_file_is_quarantined(tmp_path):
    m = pd.DataFrame([dict(slide_id="X", stain="HE", region="r", path=str(tmp_path / "nope.svs"))])
    T = intake.run_intake(m, intake.POLICY, tmp_path)
    assert T.status.tolist() == ["quarantine"] and "file not found" in T.reasons[0]
    assert "scan_date" in T.columns


def test_run_bank_rejects_bad_manifest(tmp_path):
    (tmp_path / "manifest.csv").write_text("slide_id,path\nX,a.svs\n")
    (tmp_path / "policy.json").write_text((F / "banks/demo_part/policy.json").read_text())
    r = subprocess.run([PY, str(F / "run_bank.py"), str(tmp_path)], capture_output=True, text=True)
    assert r.returncode != 0 and "missing columns" in (r.stderr + r.stdout)


def test_run_bank_demo(tmp_path):
    demo = F / "banks/demo_part"
    if not have(demo / "slides/42053.svs"):
        pytest.skip("demo slide not downloaded")
    bank = tmp_path / "bank"; bank.mkdir()
    m = pd.read_csv(demo / "manifest.csv"); m["path"] = [str(demo / p) for p in m.path]
    m.to_csv(bank / "manifest.csv", index=False)
    (bank / "policy.json").write_text((demo / "policy.json").read_text())
    r = subprocess.run([PY, str(F / "run_bank.py"), str(bank), "--no-overlays"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    q = json.load(open(bank / "out/qc/PART42053.json"))
    assert q["mask_level"] == 2 and abs(q["tissue_mm2"] - 358.56) < 0.5
    assert "Not reported for LFB-HE" in (bank / "out/qc_summary.md").read_text()
