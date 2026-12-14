"""Tile similarity search over a prebuilt index (see index.py). Importable; no server of its own.

    import search
    idx = search.load("midnight")                        # cached; feats memory-mapped, ~1 GiB for midnight
    row, dist_um = search.nearest_tile("S001348", 0.42, 0.61)
    hits = search.query(row, k=24)                       # list of dicts
    jpg = search.tile_jpeg(hits[0]["bid"], hits[0]["x"], hits[0]["y"])

Geometry: (x, y) are level-0 TOP-LEFT pixels of a 224x224 tile (~112 um). fx, fy in results are the
tile CENTRE as a fraction of slide width/height, the same convention nearest_tile() takes for clicks.
Scores are cosine similarities (fp16 matvec for the full scan, exact float32 re-rank of a shortlist).
"""
import io
import threading
import warnings
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEFAULT_ENCODER = "midnight"
_RERANK_MIN = 256          # shortlist size for the float32 re-rank (fp16 resolution near 1.0 is ~5e-4)
_lock = threading.Lock()
_cache: dict = {}


def _mmap_npz_member(path: Path, name: str) -> np.ndarray:
    """Memory-map an array stored UNCOMPRESSED inside an .npz (no copy, shared page cache)."""
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(name + ".npy")
        assert info.compress_type == zipfile.ZIP_STORED, f"{name} is compressed, cannot mmap"
    with open(path, "rb") as fh:
        fh.seek(info.header_offset)
        local = fh.read(30)                       # zip local file header
        assert local[:4] == b"PK\x03\x04"
        fname_len = int.from_bytes(local[26:28], "little")
        extra_len = int.from_bytes(local[28:30], "little")
        fh.seek(info.header_offset + 30 + fname_len + extra_len)
        version = np.lib.format.read_magic(fh)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = reader(fh)
        offset = fh.tell()
    return np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=offset,
                     order="F" if fortran else "C")


class Index:
    """One encoder's tile matrix plus metadata (row-aligned)."""

    def __init__(self, encoder: str):
        path = HERE / f"index_{encoder}.npz"
        self.encoder = encoder
        self.feats = _mmap_npz_member(path, "feats")                   # (N,D) float16, L2-normalised
        with warnings.catch_warnings():                                  # memmap is read-only; we only read
            warnings.simplefilter("ignore", UserWarning)
            self._t = torch.from_numpy(self.feats)
        z = np.load(path)
        for k in ("bid", "tile", "x", "y", "region", "stain", "donor_hash", "layer",
                  "slide_bid", "slide_w", "slide_h", "slide_mpp", "slide_svs"):
            setattr(self, k, z[k])
        self.tile_px = int(z["tile_px"])
        self.N = len(self.bid)
        # Integer codes for fast masking.
        _, self.stain_c = np.unique(self.stain, return_inverse=True)
        _, self.donor_c = np.unique(self.donor_hash, return_inverse=True)
        # Per-slide row ranges (rows of one slide are contiguous) and sizes.
        self.slide_of = {b: i for i, b in enumerate(self.slide_bid)}
        starts = np.flatnonzero(np.r_[True, self.bid[1:] != self.bid[:-1]])
        ends = np.r_[starts[1:], self.N]
        self.rows_of = {self.bid[s]: (s, e) for s, e in zip(starts, ends)}
        si = np.array([self.slide_of[b] for b in self.bid[starts]])
        self.row_slide = np.repeat(si, ends - starts)                    # row -> slide index
        half = self.tile_px / 2
        self.fx = (self.x + half) / self.slide_w[self.row_slide]         # tile centre fractions
        self.fy = (self.y + half) / self.slide_h[self.row_slide]


def load(encoder: str = DEFAULT_ENCODER) -> Index:
    """Load (once) and return the index for `encoder`. Thread-safe."""
    with _lock:
        if encoder not in _cache:
            _cache[encoder] = Index(encoder)
        return _cache[encoder]


def nearest_tile(bid: str, fx: float, fy: float, encoder: str = DEFAULT_ENCODER):
    """Snap a click (fractions of slide width/height) to the closest sampled tile CENTRE of that slide.

    Returns (row, distance_um). Only 256 tiles per slide are sampled, so the snap can be far from the click.
    """
    ix = load(encoder)
    s, e = ix.rows_of[bid]
    si = ix.slide_of[bid]
    px, py = fx * ix.slide_w[si], fy * ix.slide_h[si]
    half = ix.tile_px / 2
    d2 = (ix.x[s:e] + half - px) ** 2 + (ix.y[s:e] + half - py) ** 2
    j = int(np.argmin(d2))
    return s + j, float(np.sqrt(d2[j]) * ix.slide_mpp[si])


def query(row: int, k: int = 24, same_stain: bool = True, exclude_same_donor: bool = True,
          region: str | None = None, encoder: str = DEFAULT_ENCODER) -> list[dict]:
    """Top-k most similar tiles to index row `row` (cosine). The query tile itself is always excluded.

    same_stain: restrict to the query's stain. exclude_same_donor: drop all tiles of the query donor
    (all 8 of its slides). region: restrict to one region_short (e.g. "MTG").
    """
    ix = load(encoder)
    q = ix._t[row]
    scores = (ix._t @ q).float().numpy()                     # (N,) fp16 matvec, ~25 ms for midnight
    ok = np.ones(ix.N, bool)
    if same_stain:
        ok &= ix.stain_c == ix.stain_c[row]
    if exclude_same_donor:
        ok &= ix.donor_c != ix.donor_c[row]
    if region is not None:
        ok &= ix.region == region
    ok[row] = False
    cand = np.flatnonzero(ok)
    if len(cand) == 0:
        return []
    m = min(len(cand), max(_RERANK_MIN, 4 * k))
    short = cand[np.argpartition(-scores[cand], m - 1)[:m]]
    # Exact float32 re-rank of the shortlist.
    exact = ix.feats[short].astype(np.float32) @ ix.feats[row].astype(np.float32)
    order = np.argsort(-exact)[:k]
    return [dict(bid=str(ix.bid[r]), region=str(ix.region[r]), stain=str(ix.stain[r]),
                 x=int(ix.x[r]), y=int(ix.y[r]), fx=float(ix.fx[r]), fy=float(ix.fy[r]),
                 score=float(exact[o]), layer=str(ix.layer[r]) or None, row=int(r), tile=int(ix.tile[r]))
            for o, r in ((o, short[o]) for o in order)]


# ---------------------------------------------------------------- thumbnails
class _Handle:
    """An open slide plus a lock; `closed` lets readers detect an LRU eviction and reopen."""

    def __init__(self, path):
        import openslide
        self.slide, self.lock, self.closed = openslide.OpenSlide(path), threading.Lock(), False

    def close(self):
        with self.lock:                     # never close while another thread is reading
            self.closed = True
            self.slide.close()


_slides: OrderedDict = OrderedDict()       # bid -> _Handle, small LRU
_slides_lock = threading.Lock()
_MAX_OPEN = 64
_svs_of: dict = {}


def _svs_path(bid: str) -> str:
    with _slides_lock:
        if not _svs_of:
            import pandas as pd
            df = pd.read_csv(HERE.parent.parent / "bench" / "slides.csv", usecols=["blind_id", "svs"])
            _svs_of.update(zip(df.blind_id.tolist(), df.svs.tolist()))
    return _svs_of[bid]


def _slide(bid: str) -> _Handle:
    path = _svs_path(bid)
    with _slides_lock:
        if bid in _slides:
            _slides.move_to_end(bid)
            return _slides[bid]
        h = _slides[bid] = _Handle(path)
        evicted = []
        while len(_slides) > _MAX_OPEN:
            evicted.append(_slides.popitem(last=False)[1])
    for e in evicted:                       # close outside the cache lock
        e.close()
    return h


def tile_jpeg(bid: str, x: int, y: int, px: int = 160, tile_px: int = 224, quality: int = 85) -> bytes:
    """JPEG thumbnail of the tile whose level-0 TOP-LEFT is (x, y), read from the SVS at level 0.

    The first read of a slide opens the SVS (~2 s cold); later reads take ~20 ms. Thread-safe.
    """
    from PIL import Image
    for _ in range(3):                      # retry if the handle was evicted between lookup and read
        h = _slide(bid)
        with h.lock:
            if h.closed:
                continue
            im = h.slide.read_region((int(x), int(y)), 0, (tile_px, tile_px)).convert("RGB")
        break
    else:
        raise RuntimeError(f"could not read {bid}: slide handle kept being evicted")
    if px != tile_px:
        im = im.resize((px, px), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()
