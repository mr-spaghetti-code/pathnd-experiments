import asyncio, json, os, re, sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "foundation/segment"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from agent import core  # noqa: E402
from agent.tools import segment_tools as sg  # noqa: E402
import make_results  # noqa: E402

BID = "S001348"  # AT, DLPFC, has segment/data
FORBIDDEN = re.compile(r"H\d{2}\.\d{2}\.\d{3}|donor|s3://|\.svs|/home/|braak|thal|cerad|adnc|apoe", re.I)


def run(t, args):
    return asyncio.run(t.handler(args))


def texts(res):
    return " ".join(b["text"] for b in res["content"] if b["type"] == "text")


@pytest.fixture
def no_model(tmp_path, monkeypatch):
    monkeypatch.setattr(sg, "PRED_DIR", tmp_path / "pred")
    monkeypatch.setattr(sg, "MODEL_PATH", tmp_path / "gm_unet.pt")
    monkeypatch.setattr(sg, "RESULTS_DIR", tmp_path / "results")
    sg._cache.clear()
    yield tmp_path
    sg._cache.clear()


@pytest.fixture
def fake_pred(no_model):
    """Out-of-fold prediction faked from the slide's own HALO label, plus a tiny cv.jsonl."""
    (no_model / "pred").mkdir()
    z = np.load(core.SEG / "data" / f"{BID}.npz")
    np.save(no_model / "pred" / f"{BID}.npy", (z["gm"] * 255).astype(np.uint8))
    (no_model / "results").mkdir()
    rows = [dict(bid=BID, region="DLPFC", stain="AT", fold=0, tag="all", dice=0.91, gm_frac_true=.5, gm_frac_pred=.52, otsu_dice=.6),
            dict(bid="S016b8b", region="MTG", stain="I6", fold=0, tag="all", dice=0.85, gm_frac_true=.4, gm_frac_pred=.41, otsu_dice=.5)]
    (no_model / "results" / "cv.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n{partial")
    return z


def test_tools_exported():
    assert {t.name for t in sg.TOOLS} == {"grey_matter", "burden_by_compartment"}


def test_unknown_bid():
    for t in sg.TOOLS:
        r = run(t, {"bid": "S_NOPE"})
        assert r.get("is_error") and "list_slides" in texts(r)


def test_clean_error_when_not_trained(no_model):
    for t in sg.TOOLS:
        r = run(t, {"bid": BID})
        assert r.get("is_error"), r
        msg = texts(r)
        assert "still training" in msg and not FORBIDDEN.search(msg)


def test_grey_matter_from_oof(fake_pred):
    r = run(sg.grey_matter, {"bid": BID})
    assert not r.get("is_error"), texts(r)
    kinds = [b["type"] for b in r["content"]]
    assert kinds == ["text", "image"]
    d = json.loads(r["content"][0]["text"])
    assert "out-of-fold" in d["source"]
    assert 0 < d["grey_matter_fraction_of_tissue"] < 1
    # grey + white == tissue, and close to the cohort tissue area
    assert abs(d["grey_matter_mm2"] + d["white_matter_mm2"] - d["tissue_mm2"]) < 1.0
    assert abs(d["tissue_mm2"] - core.cohort_row(BID)["tissue_mm2"]) / core.cohort_row(BID)["tissue_mm2"] < 0.1
    assert d["accuracy"]["this_slide_dice_oof"] == 0.91 and d["accuracy"]["cv_n_slides"] == 2
    assert not FORBIDDEN.search(r["content"][0]["text"])
    assert core.BUS.last["overlay"] == "gm" and core.BUS.last["bid"] == BID


def test_burden_by_compartment(fake_pred):
    r = run(sg.burden_by_compartment, {"bid": BID})
    assert not r.get("is_error"), texts(r)
    d = json.loads(r["content"][0]["text"])
    m1, m2 = d["markers"]["m1"], d["markers"]["m2"]
    assert m1["marker"] == "AT8" and m1["validation"].startswith("validated")
    assert m2["marker"] == "pTDP-43" and "UNVALIDATED" in m2["validation"]
    assert not FORBIDDEN.search(r["content"][0]["text"])


def test_burden_mixture_reproduces_cohort(fake_pred):
    """Tissue-weighted mix of grey and white burden == cohort whole-tissue burden."""
    s = sg._gm_summary(BID)
    b = sg.compartment_burden(BID, s["gm"], s["tissue"])
    f = b["_gm_share_of_grid_tissue"]
    assert 0.05 < f < 0.95
    row = core.cohort_row(BID)
    for k in ("m1", "m2"):
        g = b[k]["pct_grey_matter_tissue_positive"] / 100
        w = b[k]["pct_white_matter_tissue_positive"] / 100
        assert abs(f * g + (1 - f) * w - row[k]) <= 0.02 * row[k] + 1e-6


def test_make_results_missing_files(tmp_path):
    out = tmp_path / "R.md"
    make_results.main(["--results-dir", str(tmp_path / "nothing"), "--out", str(out)])
    assert "No results yet" in out.read_text()


def test_make_results_synthetic(tmp_path):
    rd = tmp_path / "res"; rd.mkdir()
    rng = np.random.default_rng(0)
    cv, lo, st = [], [], []
    for i in range(24):
        R = make_results.REGIONS[i % 4]; S = "AT" if i % 2 else "I6"; t = float(rng.uniform(.2, .8))
        base = dict(bid=f"S{i:06d}", region=R, stain=S, fold=i % 5, gm_frac_true=round(t, 3), otsu_dice=.6)
        cv.append({**base, "tag": "all", "dice": .9, "gm_frac_pred": round(t + .02, 3)})
        lo.append({**base, "tag": f"holdout:{R}", "dice": .8, "gm_frac_pred": round(t - .05, 3)})
        st.append({**base, "tag": "AT->I6" if S == "I6" else "I6->AT", "dice": .7, "gm_frac_pred": t})
    cv.append({**cv[0], "dice": .95})  # duplicate (re-run): last one wins
    for n, rows in [("cv", cv), ("loro", lo), ("stain", st)]:
        (rd / f"{n}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n{trunc")
    out = tmp_path / "R.md"
    make_results.main(["--results-dir", str(rd), "--out", str(out)])
    md = out.read_text()
    for s in ["In-distribution", "Cross-region", "Cross-stain", "Pearson", "convex", "AT->I6", "I6->AT", "HIP-MEC"]:
        assert s in md
    assert "| all | 24 |" in md                     # deduped
    assert "-0.100" in md                           # loro 0.8 vs cv 0.9 (matched)
    assert "No results yet" not in md


def test_predict_tiled_matches_whole_image():
    """Tiling must reassemble exactly for a local (pointwise) model."""
    import torch
    m = torch.nn.Conv2d(3, 1, 1)
    rgb = np.random.default_rng(0).integers(0, 255, (1000, 1700, 3), dtype=np.uint8)
    p = sg.predict_tiled(m, rgb, "cpu")
    with torch.no_grad():
        ref = torch.sigmoid(m(torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255))[0, 0].numpy()
    assert p.shape == rgb.shape[:2] and np.allclose(p, ref, atol=1e-5)
