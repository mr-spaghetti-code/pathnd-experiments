import asyncio, base64, io, re, sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent.tools import cohort as C  # noqa: E402
from agent import core  # noqa: E402

CASE = re.compile(r"H\d{2}\.\d{2}\.\d{3}")
BAD = ["donor", "s3://", ".svs", "braak", "thal", "cerad", "apoe", "age_at_death", "cog_status"]


def run(t, args):
    return asyncio.run(t.handler(args))


def txt(res):
    return "\n".join(b["text"] for b in res["content"] if b["type"] == "text")


def imgs(res):
    return [Image.open(io.BytesIO(base64.b64decode(b["data"]))) for b in res["content"] if b["type"] == "image"]


def clean(res, allow_word_donor=False):
    s = txt(res).lower()
    if allow_word_donor:
        s = s.replace("donor", "")
    assert not CASE.search(txt(res))
    for w in BAD:
        assert w not in s, w
    hashes = {r["donor_hash"] for r in core.cohort()["slides"]}
    assert not any(h in txt(res) for h in hashes)


def a_bid(**kw):
    for r in core.cohort()["slides"]:
        if all(r[k] == v for k, v in kw.items()):
            return r["bid"]


def test_exports():
    assert [t.name for t in C.TOOLS] == ["list_slides", "slide_summary", "cohort_stats", "read_report", "compare_slides"]


def test_list_slides_filter_sort():
    res = run(C.list_slides, {"region": "MTG", "stain": "AT", "sort_by": "m1", "limit": 5})
    assert not res.get("is_error"); clean(res)
    s = txt(res)
    assert "84 slides match" in s and "AT8" in s and "UNVALIDATED" in s
    rows = [l for l in s.splitlines() if l.startswith("| S")]
    assert len(rows) == 5 and all("| MTG | AT |" in l for l in rows)
    vals = [float(re.search(r"AT8 ([\d.e+-]+)%", l).group(1)) for l in rows]
    assert vals == sorted(vals, reverse=True)


def test_list_slides_flagged_default():
    res = run(C.list_slides, {"flagged_only": True, "limit": 200})
    rows = [l for l in txt(res).splitlines() if l.startswith("| S")]
    assert rows and all(not l.rstrip().endswith("| - |") for l in rows)
    assert len([l for l in txt(run(C.list_slides, {})).splitlines() if l.startswith("| S")]) == 20


def test_list_slides_bad_region():
    res = run(C.list_slides, {"region": "cerebellum"})
    assert res.get("is_error") and "valid" in txt(res)


def test_slide_summary():
    bid = core.cohort()["slides"][0]["bid"]
    res = run(C.slide_summary, {"bid": bid})
    assert not res.get("is_error"); clean(res)
    s = txt(res)
    for w in ["tissue area", "focus", "folds", "pen ink", "percentile", "validated", "Regions of interest", "scan_date"]:
        assert w in s, w


def test_slide_summary_flagged_and_unknown():
    bid = next(r["bid"] for r in core.cohort()["slides"] if any(f["level"] == "bad" for f in r["flags"]))
    s = txt(run(C.slide_summary, {"bid": bid}))
    assert "FAIL" in s
    res = run(C.slide_summary, {"bid": "S999999"})
    assert res.get("is_error") and "list_slides" in txt(res)


@pytest.mark.parametrize("metric,gb", [("m1", "region_stain"), ("focus_median", "stain"), ("fold_frac", "region"),
                                       ("m2", "region"), ("pen_mm2", "region_stain")])
def test_cohort_stats(metric, gb):
    res = run(C.cohort_stats, {"metric": metric, "group_by": gb})
    assert not res.get("is_error"); clean(res)
    assert "median" in txt(res)
    im = imgs(res); assert len(im) == 1 and im[0].width > 300
    if metric in ("m1", "m2"):
        assert "validat" in txt(res).lower() and "HIP-MEC AT" in txt(res)
        if metric == "m2":
            assert "UNVALIDATED" in txt(res)


def test_cohort_stats_bad():
    assert run(C.cohort_stats, {"metric": "braak"}).get("is_error")


def test_read_report():
    res = run(C.read_report, {"name": "validation"})
    assert not res.get("is_error") and "HALO" in txt(res); clean(res, allow_word_donor=True)
    assert run(C.read_report, {"name": "nope"}).get("is_error")
    seg = run(C.read_report, {"name": "segmentation"})
    if not C.REPORTS["segmentation"].exists():
        assert seg.get("is_error") and "not ready" in txt(seg)


def test_compare_slides():
    b1, b2, b3 = a_bid(stain="AT", region="MTG"), a_bid(stain="I6", region="DLPFC"), a_bid(stain="AT", region="V1-V2")
    res = run(C.compare_slides, {"bids": [b1, b2, b3]})
    assert not res.get("is_error"); clean(res)
    assert all(b in txt(res) for b in (b1, b2, b3)) and "different stains" in txt(res)
    assert len(imgs(res)) == 1


def test_compare_slides_errors():
    assert run(C.compare_slides, {"bids": ["S001348"]}).get("is_error")
    r = run(C.compare_slides, {"bids": ["S001348", "SXXXX"]})
    assert r.get("is_error") and "list_slides" in txt(r)


def test_missing_focus_handled():
    bid = next(r["bid"] for r in core.cohort()["slides"] if r["focus_median"] is None)
    s = txt(run(C.slide_summary, {"bid": bid}))
    assert "not measured" in s
    res = run(C.list_slides, {"sort_by": "focus_median", "descending": False, "limit": 200})
    assert not res.get("is_error")


@pytest.mark.parametrize("name", [n for n, p in C.REPORTS.items() if p.exists()])
def test_reports_are_clean(name):
    res = run(C.read_report, {"name": name})
    assert not res.get("is_error")
    if name == "ad_vs_control":   # cohort-level AUCs vs ADNC/Braak/Thal: allowed words, but no per-slide rows
        s = txt(res)
        assert not re.search(r"S[0-9a-f]{6}", s) and not CASE.search(s) and "s3://" not in s
    else:
        clean(res, allow_word_donor=True)
    assert "/home/" not in txt(res)


def test_redact():
    assert C._redact("see s3://bucket/x.svs and /home/u/a.svs") == "see [redacted] and [redacted]"


def test_qc_checks_agree_with_pipeline_bad_flags():
    names = {"tissue area": "little tissue", "focus": "blurry", "folds": "folds", "tears/holes": "tears", "pen ink": "pen ink"}
    for r in core.cohort()["slides"]:
        failed = {names[c["check"]] for c in C._qc_checks(r) if c["passes"] is False}
        bad = {f["name"] for f in r["flags"] if f["level"] == "bad"}
        assert failed == bad, (r["bid"], failed, bad)
