import asyncio, base64, io, json, os, re, sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402
from agent.tools import search_tools as st  # noqa: E402

BID = "S001348"
FORBIDDEN = re.compile(r"H\d{2}\.\d{2}\.\d{3}|donor|s3://|\.svs|braak|thal|cerad|adnc|apoe", re.I)


def run(t, args):
    return asyncio.run(t.handler(args))


def _texts(res):
    return [b["text"] for b in res["content"] if b["type"] == "text"]


def test_exports():
    assert [t.name for t in st.TOOLS] == ["find_similar", "similar_tissue_summary"]


def test_find_similar_real_slide():
    res = run(st.find_similar, {"bid": BID, "fx": 0.5, "fy": 0.5, "k": 6})
    assert not res.get("is_error"), res
    txt = _texts(res)[0]
    d = json.loads(txt)
    assert d["query_tile"]["bid"] == BID
    assert len(d["hits"]) == 6
    assert all(h["bid"] != BID for h in d["hits"])
    assert all(h["stain"] == d["query_tile"]["stain"] for h in d["hits"])
    assert [h["rank"] for h in d["hits"]] == list(range(1, 7))
    assert d["hits"][0]["score"] >= d["hits"][-1]["score"]
    assert "0.551" in d["benchmark"]
    assert not FORBIDDEN.search(txt.replace("other_donors_only", "").replace("query donor", "")), txt
    imgs = [b for b in res["content"] if b["type"] == "image"]
    assert len(imgs) == 1
    im = Image.open(io.BytesIO(base64.b64decode(imgs[0]["data"])))
    assert max(im.size) <= 1024 and im.width >= 160 * 5


def test_find_similar_region_filter_and_snap_warning():
    res = run(st.find_similar, {"bid": BID, "fx": 0.0, "fy": 0.0, "k": 3, "region": "MTG"})
    assert not res.get("is_error"), res
    d = json.loads(_texts(res)[0])
    assert all(h["region"] == "MTG" for h in d["hits"])
    assert "snap_distance_um" in d["query_tile"]
    if d["query_tile"]["snap_distance_um"] > 500:
        assert "WARNING" in d["warning"]


def test_summary():
    res = run(st.similar_tissue_summary, {"bid": BID, "fx": 0.5, "fy": 0.5})
    assert not res.get("is_error"), res
    d = json.loads(_texts(res)[0])
    assert d["n_neighbours"] == 24
    assert abs(sum(v["frac"] for v in d["region_distribution"].values()) - 1) < 0.01
    assert "0.551" in d["benchmark"] and "0.253" in d["benchmark"]
    assert 0 < d["score"]["mean"] <= 1
    assert not any(b["type"] == "image" for b in res["content"])


def test_errors():
    r = run(st.find_similar, {"bid": "S_nope", "fx": 0.5, "fy": 0.5})
    assert r["is_error"] and "list_slides" in _texts(r)[0]
    r = run(st.find_similar, {"bid": BID, "fx": 1.5, "fy": 0.5})
    assert r["is_error"]
    r = run(st.similar_tissue_summary, {"bid": BID})
    assert r["is_error"] and "fx" in _texts(r)[0]


def test_donor_exclusion_and_mixed_stain():
    import search
    ix = search.load(st.ENCODER)
    s0, _ = ix.rows_of[BID]
    res = run(st.find_similar, {"bid": BID, "fx": 0.3, "fy": 0.6, "k": 24, "same_stain": False})
    assert not res.get("is_error"), res
    d = json.loads(_texts(res)[0])
    assert d["filters"]["same_stain"] is False and len(d["hits"]) == 24
    for h in d["hits"]:
        assert ix.donor_c[ix.rows_of[h["bid"]][0]] != ix.donor_c[s0]


def test_snap_note():
    assert st._snap_note({"snap_distance_um": 100.0, "fx": 0.5, "fy": 0.5}) is None
    assert "WARNING" in st._snap_note({"snap_distance_um": 900.0, "fx": 0.5, "fy": 0.5})


def test_internal_error_hides_paths(monkeypatch):
    import search

    def boom(*a, **k):
        raise OSError("/data/x/H20.33.037.svs")
    monkeypatch.setattr(search, "tile_jpeg", boom)
    r = run(st.find_similar, {"bid": BID, "fx": 0.5, "fy": 0.5, "k": 2})
    t = _texts(r)[0]
    assert r["is_error"] and ".svs" not in t and "/" not in t and "H20" not in t
