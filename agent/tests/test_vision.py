import asyncio, base64, io, os, re, sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from PIL import Image  # noqa: E402
from agent import core  # noqa: E402
from agent.tools import vision as v  # noqa: E402

AT = "S001348"                                      # AT stain, DLPFC
I6 = next(r["bid"] for r in core.cohort()["slides"] if r["stain"] == "I6")
ART = max(core.cohort()["slides"], key=lambda r: r["pen_mm2"])["bid"]   # pen + fold flagged
FORBIDDEN = re.compile(r"H\d{2}\.\d{2}\.\d{3}|donor|s3://|\.svs|/home|braak|thal|cerad|adnc|apoe|age_at|sex", re.I)


def run(t, args):
    return asyncio.run(t.handler(args))


def texts(res):
    return [b["text"] for b in res["content"] if b["type"] == "text"]


def images(res):
    return [Image.open(io.BytesIO(base64.b64decode(b["data"]))) for b in res["content"] if b["type"] == "image"]


def assert_clean(res, bid=None):
    t = "\n".join(texts(res))
    assert not FORBIDDEN.search(t), FORBIDDEN.search(t)
    if bid:
        dh = core.cohort_row(bid).get("donor_hash")
        if dh:
            assert dh not in t


def assert_good(res, bid):
    assert not res.get("is_error"), texts(res)
    ims = images(res)
    assert len(ims) == 1 and max(ims[0].size) <= 1024
    assert_clean(res, bid)
    return texts(res)[0], ims[0]


def test_exports():
    assert [t.name for t in v.TOOLS] == ["view_slide", "zoom", "hotspots", "artifact_check"]
    for t in v.TOOLS:
        assert "fraction" in t.description


def test_grid_geometry_matches_scan():
    px, py = v._cells_by_frac(AT)
    _, gh, gw = v._maps(AT)["pos_frac"].shape
    assert int(px) == gw and int(py) == gh


@pytest.mark.parametrize("overlay", v.OVERLAYS)
def test_view_slide_overlays(overlay):
    res = run(v.view_slide, {"bid": AT, "overlay": overlay, "max_px": 512})
    txt, im = assert_good(res, AT)
    assert max(im.size) == 512
    for s in [AT, "DLPFC", "AT", "um/px", "field of view", "fraction", "legend"]:
        assert s in txt
    assert core.BUS.last == {"type": "view", "bid": AT, "box": None, "overlay": overlay, "note": None}


def test_view_slide_box_and_unvalidated_label():
    res = run(v.view_slide, {"bid": I6, "box": [0.2, 0.2, 0.6, 0.6], "overlay": "m2"})
    txt, im = assert_good(res, I6)
    assert "UNVALIDATED" in txt and "Iba1" in txt
    assert core.BUS.last["box"] == [0.2, 0.2, 0.6, 0.6] and core.BUS.last["overlay"] == "m2"
    res = run(v.view_slide, {"bid": I6, "overlay": "m1"})
    txt, _ = assert_good(res, I6)
    legend = txt.split("overlay legend:", 1)[1]   # header names both markers with labels; check the m1 legend
    assert "6E10" in legend and "validated" in legend and "UNVALIDATED" not in legend
    res = run(v.view_slide, {"bid": AT, "box": "[0.6, 0.9, 0.2, 0.1]"})   # JSON string, reversed corners
    txt, _ = assert_good(res, AT)
    assert "[0.2, 0.1, 0.6, 0.9]" in txt


def test_zoom_native_resolution():
    res = run(v.zoom, {"bid": AT, "cx": 0.8, "cy": 0.68, "fov_um": 500})
    txt, im = assert_good(res, AT)
    assert "0.50 um/px" in txt and "0.500 x 0.500 mm" in txt
    b = core.BUS.last["box"]
    assert abs((b[0] + b[2]) / 2 - 0.8) < 1e-3


def test_zoom_clamps_fov_and_edges():
    res = run(v.zoom, {"bid": AT, "cx": 1.0, "cy": 0.0, "fov_um": 10})
    txt, im = assert_good(res, AT)
    assert "clamped" in txt and "0.100 x 0.100 mm" in txt
    b = core.BUS.last["box"]
    assert b[0] >= 0 and b[1] >= 0 and b[2] <= 1 and b[3] <= 1
    res = run(v.zoom, {"bid": AT, "cx": 0.5, "cy": 0.5, "fov_um": 20000})
    txt, im = assert_good(res, AT)
    assert max(im.size) <= 1024


def test_hotspots():
    res = run(v.hotspots, {"bid": AT, "marker": "m1", "n": 4})
    txt, im = assert_good(res, AT)
    assert "AT8" in txt and "zoom(" in txt
    pts = re.findall(r"cx=([\d.]+), cy=([\d.]+) -> ([\d.]+)%", txt)
    assert 1 <= len(pts) <= 4
    t = v._maps(AT)["tissue"]
    vals = []
    for cx, cy, pct in pts:
        cx, cy = float(cx), float(cy)
        assert 0 <= cx <= 1 and 0 <= cy <= 1
        assert t[int(cy * t.shape[0]), int(cx * t.shape[1])]          # peak lies on tissue
        vals.append(float(pct))
    assert vals == sorted(vals, reverse=True)
    assert core.BUS.last["overlay"] == "m1"
    res = run(v.hotspots, {"bid": AT, "marker": "m2"})
    txt, _ = assert_good(res, AT)
    assert "UNVALIDATED" in txt and "pTDP-43" in txt


def test_artifact_check():
    res = run(v.artifact_check, {"bid": ART})
    txt, im = assert_good(res, ART)
    for s in ["pen:", "fold:", "holes:", "P1: box", "mm^2", "QC flags"]:
        assert s in txt
    assert core.BUS.last["bid"] == ART and core.BUS.last["overlay"] in ("fold", "pen", "holes")
    res = run(v.artifact_check, {"bid": AT})
    assert_good(res, AT)


@pytest.mark.parametrize("tool,args", [
    (v.view_slide, {"bid": "S999999"}),
    (v.view_slide, {"bid": AT, "box": [0.1, 0.2]}),
    (v.view_slide, {"bid": AT, "box": [0.5, 0.5, 0.5, 0.9]}),
    (v.view_slide, {"bid": AT, "box": "not a box"}),
    (v.view_slide, {"bid": AT, "overlay": "rainbow"}),
    (v.zoom, {"bid": AT, "cx": 1.5, "cy": 0.5}),
    (v.zoom, {"bid": AT, "cy": 0.5}),
    (v.zoom, {"bid": "../../etc", "cx": 0.5, "cy": 0.5}),
    (v.hotspots, {"bid": AT, "marker": "m3"}),
    (v.artifact_check, {"bid": ""}),
])
def test_errors_are_clean_and_do_not_move_viewer(tool, args):
    before = dict(core.BUS.last) if core.BUS.last else None
    res = run(tool, args)
    assert res.get("is_error") is True
    assert texts(res) and texts(res)[0]
    assert_clean(res)
    assert core.BUS.last == before


def test_unknown_bid_message_is_actionable():
    res = run(v.view_slide, {"bid": "S999999"})
    assert "list_slides" in texts(res)[0]
