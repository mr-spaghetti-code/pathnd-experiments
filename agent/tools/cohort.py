"""Cohort-level tools for the Path-ND copilot: browse, summarise, compare slides and read the pipeline reports.

All numbers come from foundation/out (cohort.json, qc/<bid>.json, intake.csv) via agent.core.
Nothing donor-level is ever returned: rows are built from an explicit whitelist of fields.
"""
from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent import core  # noqa: E402
from claude_agent_sdk import tool, ToolAnnotations  # noqa: E402

RO = ToolAnnotations(readOnlyHint=True)
REGIONS = ["DLPFC", "MTG", "HIP-MEC", "V1-V2"]
STAINS = ["AT", "I6"]
QC_METRICS = ["tissue_mm2", "focus_median", "fold_frac", "hole_frac", "pen_mm2"]
STAT_METRICS = ["m1", "m2"] + QC_METRICS

# Within-region Spearman vs the lab's HALO quantification (foundation/out/validation.md).
VALIDATION = {
    ("AT", 0): ("validated", 0.90), ("AT", 1): ("UNVALIDATED", 0.31),
    ("I6", 0): ("validated", 0.70), ("I6", 1): ("UNVALIDATED", 0.42),
}
UNITS = {
    "m1": "% of tissue area in marker-1 chromogen colour family",
    "m2": "% of tissue area in marker-2 chromogen colour family",
    "tissue_mm2": "mm2 of tissue", "focus_median": "median Laplacian variance (higher = sharper)",
    "fold_frac": "% of tissue covered by folds", "hole_frac": "% of tissue that is tears/holes",
    "pen_mm2": "mm2 of pen ink",
}
PCT = {"m1", "m2", "fold_frac", "hole_frac"}          # stored as fractions, shown as %
LOG = {"m1", "m2", "focus_median"}                    # skewed: chart on a log axis

REPORTS = {
    "validation": core.OUT / "validation.md", "calibration": core.OUT / "calibration.md",
    "intake": core.OUT / "intake.md", "normalisation": core.OUT / "normalisation.md",
    # ad_vs_control.md is deliberately NOT exposed: it relates marker burden to ADNC / Braak / Thal (clinical
    # staging), which would let the model guess a slide's diagnosis from its burden.
    "retrieval": core.F / "search" / "benchmark.md",
    "about": core.F / "README.md", "segmentation": core.SEG / "RESULTS.md",
}
MAX_REPORT = 12000
INTAKE_KEEP = ["vendor", "objective", "mpp", "width", "height", "levels", "scan_date", "file_gb", "status", "reasons"]


# ---------- helpers ----------
def _rows() -> list[dict]:
    return core.cohort()["slides"]


def _pct(x, nd=2) -> str:
    return "n/a" if x is None else f"{100 * float(x):.{nd}f}%"


def _mpct(x) -> str:
    """Marker burden as % with 3 significant figures (values span 0.0001% .. 20%)."""
    return "n/a" if x is None else f"{100 * float(x):.3g}%"


def _val_label(stain: str, i: int) -> str:
    status, rho = VALIDATION[(stain, i)]
    return f"{status} (rho {rho:.2f} vs lab HALO)"


def _marker(stain: str, i: int) -> str:
    return core.marker_names(stain)[i]


def _num(x, nd=0) -> str:
    return "n/a" if x is None else f"{float(x):.{nd}f}"


def _flag_str(r: dict) -> str:
    return "; ".join(f"{f['name']} ({f['level']})" for f in r.get("flags", [])) or "-"


def _fmt(metric: str, v: float) -> str:
    if metric in PCT:
        return f"{100 * v:.3g}%"
    return f"{v:.4g}"


@lru_cache(maxsize=1)
def _focus_ref() -> dict:
    """Per-stain median and MAD of log focus (same rule as foundation/cohort.py: MAD floor 0.05)."""
    out = {}
    for st in STAINS:
        lf = np.log(np.clip([r["focus_median"] for r in _rows() if r["stain"] == st and r["focus_median"] is not None], 1, None))
        med = float(np.median(lf))
        out[st] = (med, max(float(np.median(np.abs(lf - med))) * 1.4826, 0.05))
    return out


@lru_cache(maxsize=1)
def _intake() -> pd.DataFrame:
    p = core.OUT / "intake.csv"
    return pd.read_csv(p, dtype=str).set_index("bid") if p.exists() else pd.DataFrame()


def _qc_checks(r: dict) -> list[dict]:
    t = core.cohort()["thresholds"]
    med, mad = _focus_ref()[r["stain"]]
    focus_thr = float(np.exp(med - t["focus_mad"] * mad))
    frule = f">= {focus_thr:.0f} (stain median - {t['focus_mad']} MAD, log scale)"
    if r["focus_median"] is None:
        focus = dict(check="focus", value="not measured (no usable focus patches)", rule=frule, passes=None)
    else:
        fz = (np.log(max(r["focus_median"], 1)) - med) / mad
        focus = dict(check="focus", value=f"{r['focus_median']:.0f} ({fz:+.1f} MAD vs {r['stain']} median)",
                     rule=frule, passes=bool(fz >= -t["focus_mad"]))
    return [
        dict(check="tissue area", value=f"{r['tissue_mm2']:.1f} mm2", rule=f">= {t['tissue_mm2_min']} mm2",
             passes=r["tissue_mm2"] >= t["tissue_mm2_min"]),
        focus,
        dict(check="folds", value=_pct(r["fold_frac"]), rule=f"<= {_pct(t['fold_frac_max'], 0)} of tissue",
             passes=r["fold_frac"] <= t["fold_frac_max"]),
        dict(check="tears/holes", value=_pct(r["hole_frac"]), rule=f"<= {_pct(t['hole_frac_max'], 0)} of tissue",
             passes=r["hole_frac"] <= t["hole_frac_max"]),
        dict(check="pen ink", value=f"{r['pen_mm2']:.2f} mm2", rule=f"<= {t['pen_mm2_max']} mm2",
             passes=r["pen_mm2"] <= t["pen_mm2_max"]),
    ]


def _table_row(r: dict) -> str:
    st = r["stain"]
    return (f"| {r['bid']} | {r['region']} | {st} | {r['tissue_mm2']:.0f} | {_num(r['focus_median'])} | "
            f"{_pct(r['fold_frac'])} | {_pct(r['hole_frac'])} | {r['pen_mm2']:.2f} | "
            f"{_marker(st, 0)} {_mpct(r['m1'])} | {_marker(st, 1)} {_mpct(r['m2'])} | {_flag_str(r)} |")


TABLE_HEAD = ("| bid | region | stain | tissue mm2 | focus | folds | holes | pen mm2 | marker 1 | marker 2 | flags |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|")
MARKER_NOTE = ("Marker % = fraction of tissue area in that chromogen colour family at 8 um/px (not cell counts; use to rank, "
               "not as absolute area). AT8 (validated, rho 0.90) and 6E10 (validated, rho 0.70) track the lab's HALO numbers; "
               "pTDP-43 (rho 0.31) and Iba1 (rho 0.42) are UNVALIDATED.")


def _match(val: str | None, options: list[str]) -> str | None:
    if val in (None, "", "any", "all"):
        return None
    for o in options:
        if o.lower() == str(val).strip().lower():
            return o
    raise ValueError(f"unknown value {val!r}; valid: {', '.join(options)}")


def _why(e: Exception) -> str:
    """Error text safe to show Claude: our own ValueError/KeyError messages (redacted), else only the type name,
    because library exceptions (openslide, file I/O) can carry local file paths."""
    if isinstance(e, (ValueError, KeyError)) and not isinstance(e, (OSError, UnicodeError)):
        return _redact(str(e.args[0] if isinstance(e, KeyError) and e.args else e))
    return f"internal error ({type(e).__name__}); try again or with different arguments"


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                   # very old Pillow
        return ImageFont.load_default()


# ---------- tools ----------
@tool("list_slides",
      "List slides in the 672-slide SEA-AD cohort with key QC numbers, marker burdens and QC flags. Use it to find "
      "slide ids (blind ids like S001348), to filter by region/stain, to find flagged slides, or to rank slides by a "
      "marker or QC metric (e.g. 'highest AT8 in MTG' = stain AT, region MTG, sort_by m1). Units: tissue in mm2; focus "
      "is median Laplacian variance (higher = sharper); folds/holes are % of tissue; m1/m2 are % of tissue area in the "
      "marker's chromogen colour family (NOT cell counts). m1/m2 mean different markers per stain (AT: AT8 tau, "
      "pTDP-43; I6: 6E10 amyloid, Iba1 microglia), so filter by stain when sorting by m1/m2. Validation vs lab HALO: AT8 (rho 0.90) and 6E10 (0.70) validated; pTDP-43 (0.31) and Iba1 (0.42) UNVALIDATED.",
      {"type": "object", "properties": {
          "region": {"type": "string", "enum": REGIONS, "description": "brain region filter"},
          "stain": {"type": "string", "enum": STAINS, "description": "AT (AT8 + pTDP-43) or I6 (6E10 + Iba1)"},
          "flagged_only": {"type": "boolean", "description": "only slides with at least one QC flag", "default": False},
          "sort_by": {"type": "string", "enum": ["m1", "m2", "tissue_mm2", "focus_median", "fold_frac"]},
          "descending": {"type": "boolean", "default": True},
          "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 20}},
       "required": []}, annotations=RO)
async def list_slides(args: dict) -> dict:
    try:
        region = _match(args.get("region"), REGIONS)
        stain = _match(args.get("stain"), STAINS)
        rows = [r for r in _rows() if (region is None or r["region"] == region) and (stain is None or r["stain"] == stain)]
        if args.get("flagged_only"):
            rows = [r for r in rows if r.get("flags")]
        sort_by = args.get("sort_by")
        if sort_by:
            if sort_by not in ["m1", "m2", "tissue_mm2", "focus_median", "fold_frac"]:
                return core.err(f"unknown sort_by {sort_by!r}; use one of m1, m2, tissue_mm2, focus_median, fold_frac")
            desc = args.get("descending", True) is not False
            have = sorted([r for r in rows if r[sort_by] is not None], key=lambda r: r[sort_by], reverse=desc)
            rows = have + [r for r in rows if r[sort_by] is None]            # unmeasured always last
        limit = max(1, min(int(args.get("limit") or 20), 200))
        n = len(rows)
        head = (f"{n} slides match (region={region or 'any'}, stain={stain or 'any'}, flagged_only={bool(args.get('flagged_only'))}"
                f"{', sorted by ' + sort_by + (' desc' if args.get('descending', True) is not False else ' asc') if sort_by else ''}); "
                f"showing {min(n, limit)}.")
        warn = ("\nNote: sorting by m1/m2 across both stains mixes different markers; pass stain to compare like with like."
                if sort_by in ("m1", "m2") and stain is None else "")
        body = "\n".join([TABLE_HEAD] + [_table_row(r) for r in rows[:limit]]) if rows else "(no slides)"
        return core.ok(core.text(f"{head}{warn}\n\n{body}\n\n{MARKER_NOTE}"))
    except Exception as e:
        return core.err(f"list_slides failed: {_why(e)}")


@tool("slide_summary",
      "Everything known about ONE slide in plain terms: region, stain, each QC metric against the proposed QC thresholds "
      "(pass/fail), QC flags with reasons, marker burdens with marker names and validation status, the top regions of "
      "interest (ROI boxes as fractions x0,y0,x1,y1 of slide width/height, each with a 'why'), and scan/intake info. "
      "Use it before discussing or viewing a specific slide, or to explain why a slide was flagged. Marker burdens are "
      "% of tissue area in the chromogen colour family (not cell counts). Validation vs lab HALO: AT8 (rho 0.90) and 6E10 (0.70) validated; pTDP-43 (0.31) and Iba1 (0.42) UNVALIDATED.",
      {"type": "object", "properties": {"bid": {"type": "string", "description": "blind slide id, e.g. S001348"}},
       "required": ["bid"]}, annotations=RO)
async def slide_summary(args: dict) -> dict:
    try:
        bid = core.check_bid(args.get("bid", ""))
        r = core.cohort_row(bid)
    except KeyError as e:
        return core.err(f"{e.args[0] if e.args else e}; call list_slides to find valid ids")
    try:
        st = r["stain"]
        lines = [f"# Slide {bid}: {r['region']}, stain {st} ({' + '.join(core.marker_names(st))})", ""]
        lines += ["## QC vs proposed thresholds (proposals, not yet calibrated by a neuropathologist)", "",
                  "| check | value | rule | result |", "|---|---|---|---|"]
        checks = _qc_checks(r)
        res = {True: "pass", False: "FAIL", None: "n/a"}
        lines += [f"| {c['check']} | {c['value']} | {c['rule']} | {res[c['passes']]} |" for c in checks]
        nfail = sum(c["passes"] is False for c in checks)
        nna = sum(c["passes"] is None for c in checks)
        lines += ["", f"Overall: {'passes all measured proposed thresholds' if not nfail else f'fails {nfail} proposed threshold(s)'}"
                  f"{f' ({nna} not measured)' if nna else ''}."]
        lines += ["", "## Flags", ""]
        lines += [f"- {f['name']} [{f['level']}]: {f['why']}" for f in r.get("flags", [])] or ["- none"]
        lines += ["", "## Marker burden (% of tissue area in the chromogen colour family, 8 um/px; rank, don't read as absolute)", ""]
        for i, key in enumerate(["m1", "m2"]):
            same = sorted(x[key] for x in _rows() if x["stain"] == st and x["region"] == r["region"])
            pr = 100 * np.searchsorted(same, r[key], side="right") / len(same)
            lines.append(f"- {key} = {_marker(st, i)}: {_mpct(r[key])}; percentile {pr:.0f} among {len(same)} "
                         f"{st} {r['region']} slides; {_val_label(st, i)}")
        lines += ["", "## Regions of interest (box = fractions x0, y0, x1, y1 of slide width/height)", ""]
        for j, roi in enumerate(r.get("rois", [])[:5], 1):
            lines.append(f"{j}. box {[round(v, 3) for v in roi['box']]}, {roi.get('size_mm', '?')} mm: {roi.get('why', '')}")
        if not r.get("rois"):
            lines.append("- none")
        info = {}
        try:
            q = core.qc(bid)
            info.update({k: q[k] for k in ["scan_date", "objective", "mpp", "width", "height", "levels", "tissue_frac",
                                            "focus_n", "focus_p10", "mean_od", "version"] if k in q})
        except Exception:
            pass
        it = _intake()
        if bid in it.index:
            for k in INTAKE_KEEP:
                v = it.loc[bid].get(k)
                if isinstance(v, str) and v and k not in info:
                    info[k] = _redact(v)
        if info:
            lines += ["", "## Scan / intake", ""] + [f"- {k}: {v}" for k, v in info.items()]
        if r.get("verdicts"):
            lines += ["", f"QC sign-offs recorded by reviewers: {r['verdicts']}"]
        return core.ok(core.text("\n".join(lines)))
    except Exception as e:
        return core.err(f"slide_summary failed for {bid}: {_why(e)}")


def _box_chart(groups: list[tuple[str, np.ndarray]], metric: str) -> Image.Image:
    W, L, R, top, rh = 960, 250, 30, 50, 44
    H = top + rh * len(groups) + 50
    img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
    f, fs = _font(15), _font(12)
    allv = np.concatenate([v for _, v in groups]) if groups else np.array([0.0])
    scale = (lambda v: v * 100) if metric in PCT else (lambda v: v)
    vals = [(g, scale(v.astype(float))) for g, v in groups]
    allv = scale(allv.astype(float))
    log = metric in LOG
    if log:
        pos = allv[allv > 0]
        lo = float(np.floor(np.log10(pos.min()))) if pos.size else -3.0
        hi = float(np.ceil(np.log10(pos.max()))) if pos.size else 0.0
        hi = hi if hi > lo else lo + 1
        tr = lambda v: np.log10(np.clip(v, 10 ** lo, None))
        ticks = [10 ** k for k in range(int(lo), int(hi) + 1)]
        a, b = lo, hi
    else:
        a, b = float(min(0.0, allv.min())), float(allv.max()) or 1.0
        tr = lambda v: np.asarray(v, float)
        step = 10 ** np.floor(np.log10((b - a) / 4)) if b > a else 1
        ticks = list(np.arange(a, b + step * 0.5, step))
        if len(ticks) > 8:
            ticks = ticks[::2]
    X = lambda v: L + (np.asarray(tr(v), float) - a) / (b - a) * (W - L - R)
    unit = UNITS[metric]
    d.text((10, 12), f"{metric}: {unit}{' (log axis; zeros drawn at left edge)' if log else ''}", fill="black", font=f)
    axis_y = top + rh * len(groups) + 6
    for t in ticks:
        x = float(X(t)); d.line([(x, top - 6), (x, axis_y)], fill=(230, 230, 230))
        d.text((x, axis_y + 4), f"{t:.3g}", fill=(90, 90, 90), font=fs, anchor="ma")
    rng = np.random.default_rng(0)
    for i, (g, v) in enumerate(vals):
        cy = top + rh * i + rh // 2
        d.text((L - 10, cy), f"{g} (n={len(v)})", fill="black", font=fs, anchor="rm")
        if not len(v):
            continue
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        xs = X(v)
        for x in xs:
            y = cy + rng.uniform(-12, 12)
            d.ellipse([x - 1.6, y - 1.6, x + 1.6, y + 1.6], fill=(150, 180, 215))
        d.line([(float(X(v.min())), cy), (float(X(v.max())), cy)], fill=(80, 80, 80), width=1)
        d.rectangle([float(X(q1)), cy - 10, float(X(q3)), cy + 10], outline=(30, 60, 120), width=2)
        d.line([(float(X(med)), cy - 13), (float(X(med)), cy + 13)], fill=(200, 60, 30), width=3)
    d.line([(L, axis_y), (W - R, axis_y)], fill="black")
    return img


@tool("cohort_stats",
      "Summary statistics of one metric across the cohort, grouped by region, stain, or region x stain: n, median, IQR, "
      "min, max per group, plus a box/strip chart image. Use it for cohort-level questions ('how does AT8 burden vary "
      "by region?', 'which region has the most folds?') and to put a single slide's number in context. Units: m1/m2 = % "
      "of tissue area in the marker's chromogen colour family (not cell counts; m1/m2 are different markers per stain, "
      "so m1/m2 grouped by region alone is automatically split by stain too); fold/hole = % of tissue; tissue/pen in mm2; "
      "focus = median Laplacian variance.",
      {"type": "object", "properties": {
          "metric": {"type": "string", "enum": STAT_METRICS},
          "group_by": {"type": "string", "enum": ["region", "stain", "region_stain"], "default": "region_stain"}},
       "required": ["metric"]}, annotations=RO)
async def cohort_stats(args: dict) -> dict:
    try:
        metric = args.get("metric")
        if metric not in STAT_METRICS:
            return core.err(f"unknown metric {metric!r}; use one of {', '.join(STAT_METRICS)}")
        gb = args.get("group_by") or "region_stain"
        if gb not in ("region", "stain", "region_stain"):
            return core.err(f"unknown group_by {gb!r}; use region, stain or region_stain")
        note = ""
        if metric in ("m1", "m2") and gb == "region":
            gb = "region_stain"
            note = "Note: m1/m2 are different markers per stain, so grouping was split to region x stain.\n"
        df = pd.DataFrame([{k: r[k] for k in ("region", "stain", metric)} for r in _rows()])
        if gb == "region":
            df["g"] = df.region; order = REGIONS
        elif gb == "stain":
            df["g"] = df.stain; order = STAINS
        else:
            df["g"] = df.region + " " + df.stain; order = [f"{r} {s}" for s in STAINS for r in REGIONS]

        def label(g: str) -> str:
            if metric in ("m1", "m2"):
                st = g.split()[-1]
                return f"{g} {_marker(st, 0 if metric == 'm1' else 1).split(' (')[0]}"
            return g
        groups, lines = [], []
        lines.append(f"{note}{metric} ({UNITS[metric]}), grouped by {gb}:\n")
        lines.append("| group | n | median | IQR (25-75%) | min | max |\n|---|---|---|---|---|---|")
        for g in order:
            v = df.loc[df.g == g, metric].astype(float).values
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            lines.append(f"| {label(g)} | {len(v)} | {_fmt(metric, med)} | {_fmt(metric, q1)} - {_fmt(metric, q3)} | "
                         f"{_fmt(metric, v.min())} | {_fmt(metric, v.max())} |")
            groups.append((label(g), v))
        if metric in ("m1", "m2"):
            i = 0 if metric == "m1" else 1
            lines.append("\nValidation: " + "; ".join(f"{_marker(s, i)} {_val_label(s, i)}" for s in STAINS)
                         + ". Marker % is at 8 um/px: use to rank/compare, not as absolute area.")
        if metric == "focus_median":
            lines.append("\nFocus is only comparable within a stain (the blur rule is per stain).")
        return core.ok(core.text("\n".join(lines)), core.image(_box_chart(groups, metric)))
    except Exception as e:
        return core.err(f"cohort_stats failed: {_why(e)}")


@tool("read_report",
      "Read one of the pipeline's markdown reports. Use it to answer 'how was this validated / how good is it' questions "
      "with the real numbers instead of guessing. validation = colour-family burdens vs lab HALO (which markers are "
      "trustworthy); calibration = proposed QC thresholds and how many slides each flags; intake = slide file integrity "
      "checks; normalisation = stain-normalisation results; retrieval = embedding search benchmark; about = overview of the whole pipeline; "
      "segmentation = grey-matter segmentation model results (may not be ready yet).",
      {"type": "object", "properties": {"name": {"type": "string", "enum": list(REPORTS)}}, "required": ["name"]},
      annotations=RO)
async def read_report(args: dict) -> dict:
    name = args.get("name")
    if name not in REPORTS:
        return core.err(f"unknown report {name!r}; use one of {', '.join(REPORTS)}")
    p = REPORTS[name]
    if not p.exists():
        if name == "segmentation":
            return core.err("segmentation report not ready yet: the grey-matter model is still training "
                            "(foundation/segment/RESULTS.md has not been written). Try again later.")
        return core.err(f"report {name!r} not found")
    try:
        s = _redact(p.read_text())
        if len(s) > MAX_REPORT:
            s = s[:MAX_REPORT] + f"\n\n[... truncated: showing {MAX_REPORT} of {len(s)} characters]"
        return core.ok(core.text(s))
    except Exception as e:
        return core.err(f"read_report failed: {_why(e)}")


_REDACT = [re.compile(r"s3://\S+"), re.compile(r"gs://\S+"), re.compile(r"(?:/home|/mnt|/media|/data)/\S+"),
           re.compile(r"\S+\.svs\b")]


def _redact(s: str) -> str:
    """Defence in depth for free-text reports: drop bucket URIs, absolute paths and slide filenames."""
    for rx in _REDACT:
        s = rx.sub("[redacted]", s)
    # methods text says "donor(s)" (e.g. "84 donors", "donor bootstrap"); reword so no output uses the word
    s = _DONOR.sub(lambda m: ("C" if m.group(1) == "D" else "c") + "ase" + (m.group(2) or ""), s)
    return s


_DONOR = re.compile(r"\b([Dd])onor(s)?\b")


def _thumb(bid: str, px: int = 400) -> Image.Image:
    try:
        return core.read_box(bid, None, px)[0]
    except Exception:
        t = core.OUT / "thumbs" / f"{bid}.jpg"
        im = Image.open(t).convert("RGB"); im.thumbnail((px, px)); return im


@tool("compare_slides",
      "Compare 2-6 slides side by side: a table of QC metrics, marker burdens (with marker names) and flags, plus a "
      "contact sheet of their whole-slide thumbnails. Use it when the user asks how slides differ, e.g. the highest vs "
      "lowest AT8 slide, or a flagged slide vs a clean one. Marker % = % of tissue area in the chromogen colour family, "
      "not cell counts; m1/m2 only compare like with like within the same stain. Validation vs lab HALO: AT8 (rho 0.90) and 6E10 (0.70) validated; pTDP-43 (0.31) and Iba1 (0.42) UNVALIDATED.",
      {"type": "object", "properties": {
          "bids": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 6,
                   "description": "2-6 blind slide ids"}},
       "required": ["bids"]}, annotations=RO)
async def compare_slides(args: dict) -> dict:
    bids = args.get("bids") or []
    if isinstance(bids, str):
        bids = [b for b in bids.replace(",", " ").split() if b]
    seen = []
    for b in bids:
        b = str(b).strip()
        if b and b not in seen:
            seen.append(b)
    if not 2 <= len(seen) <= 6:
        return core.err(f"compare_slides needs 2-6 distinct slide ids, got {len(seen)}")
    try:
        rows = []
        for b in seen:
            core.check_bid(b); rows.append(core.cohort_row(b))
    except KeyError as e:
        return core.err(f"{e.args[0] if e.args else e}; call list_slides to find valid ids")
    try:
        lines = [TABLE_HEAD] + [_table_row(r) for r in rows]
        qc_res = []
        for r in rows:
            fails = [c["check"] for c in _qc_checks(r) if c["passes"] is False]
            qc_res.append(f"- {r['bid']}: {'passes all proposed QC thresholds' if not fails else 'fails ' + ', '.join(fails)}")
        if len({r['stain'] for r in rows}) > 1:
            lines.append("\nNote: these slides have different stains, so marker 1/2 columns are different markers.")
        text_out = "\n".join(lines) + "\n\nQC:\n" + "\n".join(qc_res) + "\n\n" + MARKER_NOTE
        # contact sheet
        cols = 3 if len(rows) > 4 else min(len(rows), 3) if len(rows) != 4 else 2
        tw, th, lab = 400, 400, 22
        nrow = (len(rows) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tw, nrow * (th + lab)), "white")
        d = ImageDraw.Draw(sheet); f = _font(15)
        for i, r in enumerate(rows):
            im = _thumb(r["bid"])
            x0, y0 = (i % cols) * tw, (i // cols) * (th + lab)
            sheet.paste(im, (x0 + (tw - im.width) // 2, y0 + lab + (th - im.height) // 2))
            d.text((x0 + 6, y0 + 3), f"{r['bid']}  {r['region']} {r['stain']}", fill="black", font=f)
        return core.ok(core.text(text_out), core.image(sheet))
    except Exception as e:
        return core.err(f"compare_slides failed: {_why(e)}")


TOOLS = [list_slides, slide_summary, cohort_stats, read_report, compare_slides]
