"""Smoke test: call every registered tool once on S001348 (AT, DLPFC) and S016b8b (I6, V1-V2).

    CUDA_VISIBLE_DEVICES= bench/.venv/bin/python agent/tests/smoke_all_tools.py

Prints one line per call (text length, number of images, is_error, seconds) and fails (exit 1) if any
call errors unexpectedly, if a tool is not covered, or if any text contains forbidden content.
"""
from __future__ import annotations

import asyncio, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agent import core  # noqa: E402
sys.modules.setdefault("core", core)
from agent.tools import ALL_TOOLS, SKIPPED  # noqa: E402

FORBIDDEN = re.compile(r"H\d\d\.\d\d\.\d{3}|\bdonors?\b|\bADNC\b|\bBraak\b|\bThal\b|\bCERAD\b|s3://|\.svs\b",
                       re.IGNORECASE)
# ad_vs_control is a cohort-level report (AUCs and correlations against ADNC / Braak / Thal, no per-slide
# or per-case rows) that the task lists as an allowed report. It is the ONE named exception: those
# staging words are allowed there only, and the smoke prints an ALLOWED line saying so.
REPORT_ALLOWED = {"ad_vs_control": re.compile(r"\bADNC\b|\bBraak\b|\bThal\b", re.IGNORECASE)}
REPORTS = ["validation", "calibration", "intake", "normalisation", "retrieval", "about",
           "segmentation"]
UNVALIDATED_MARKERS = re.compile(r"pTDP-43|Iba1")
# grey_matter / burden_by_compartment legitimately return a "still training" error until the
# segmentation model has a prediction for the slide; that is reported, not counted as a failure.
EXPECTED_ERR = {"grey_matter": "still training", "burden_by_compartment": "still training"}
SLIDES = ["S001348", "S016b8b"]


def calls(bid: str) -> list[tuple[str, dict]]:
    return [
        ("list_slides", {"stain": core.cohort_row(bid)["stain"], "sort_by": "m1", "limit": 5}),
        ("slide_summary", {"bid": bid}),
        ("cohort_stats", {"metric": "m1"}),
        ("compare_slides", {"bids": SLIDES}),
        ("view_slide", {"bid": bid, "overlay": "m1", "max_px": 512}),
        ("zoom", {"bid": bid, "cx": 0.5, "cy": 0.5, "fov_um": 1000}),
        ("hotspots", {"bid": bid, "marker": "m1", "n": 3}),
        ("hotspots", {"bid": bid, "marker": "m2", "n": 3}),
        ("view_slide", {"bid": bid, "box": [0.25, 0.25, 0.75, 0.75], "overlay": "m2", "max_px": 512}),
        ("artifact_check", {"bid": bid}),
        ("find_similar", {"bid": bid, "fx": 0.5, "fy": 0.5, "k": 6}),
        ("similar_tissue_summary", {"bid": bid, "fx": 0.5, "fy": 0.5}),
        ("grey_matter", {"bid": bid}),
        ("burden_by_compartment", {"bid": bid}),
    ]


async def main() -> int:
    tools = {t.name: t for t in ALL_TOOLS}
    bad, covered = [], set()
    if SKIPPED:
        bad.append(f"skipped modules: {SKIPPED}")
    print(f"{'slide':8} {'tool':24} {'text':>6} {'img':>3} {'err':>5} {'sec':>5}")
    for bid in SLIDES:
        for name, args in calls(bid):
            covered.add(name)
            t = tools.get(name)
            if t is None:
                bad.append(f"{name}: not registered"); continue
            t0 = time.time()
            try:
                res = await t.handler(args)
            except Exception as e:  # handlers must never raise
                bad.append(f"{bid} {name}: raised {type(e).__name__}"); continue
            dt = time.time() - t0
            blocks = res.get("content", [])
            texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
            n_img = sum(b.get("type") == "image" for b in blocks)
            is_err = bool(res.get("is_error"))
            first = texts[0].splitlines()[0][:70] if is_err and texts and texts[0] else ""
            print(f"{bid:8} {name:24} {sum(map(len, texts)):6d} {n_img:3d} {str(is_err):>5} {dt:5.1f} {first}")
            if is_err and not (name in EXPECTED_ERR and EXPECTED_ERR[name] in " ".join(texts)):
                bad.append(f"{bid} {name}: is_error: {first}")
            for tx in texts:
                m = FORBIDDEN.search(tx)
                if m:
                    bad.append(f"{bid} {name}: forbidden content {m.group(0)!r}")
                if UNVALIDATED_MARKERS.search(tx) and "UNVALIDATED" not in tx:
                    bad.append(f"{bid} {name}: mentions pTDP-43/Iba1 without an UNVALIDATED label")
    # every report, strict check except the one named allowance
    for rep in REPORTS:
        covered.add("read_report")
        res = await tools["read_report"].handler({"name": rep})
        tx = " ".join(b.get("text", "") for b in res.get("content", []) if b.get("type") == "text")
        print(f"{'-':8} {'read_report:' + rep:24} {len(tx):6d} {0:3d} {str(bool(res.get('is_error'))):>5}")
        if res.get("is_error"):
            bad.append(f"read_report {rep}: is_error")
        allow = REPORT_ALLOWED.get(rep)
        hits = sorted({m.group(0) for m in FORBIDDEN.finditer(tx)})
        allowed = [h for h in hits if allow and allow.fullmatch(h)]
        if allowed:
            print(f"ALLOWED: read_report:{rep} contains {allowed} (cohort-level only, named exception)")
        for h in hits:
            if h not in allowed:
                bad.append(f"read_report {rep}: forbidden content {h!r}")
    # segmentation success path: first slide (sorted) that already has an out-of-fold prediction
    pred = sorted((ROOT / "foundation/segment/pred").glob("S*.npy"))
    if pred:
        bid = pred[0].stem
        for name in ("grey_matter", "burden_by_compartment"):
            res = await tools[name].handler({"bid": bid})
            texts = [b.get("text", "") for b in res.get("content", []) if b.get("type") == "text"]
            n_img = sum(b.get("type") == "image" for b in res.get("content", []))
            print(f"{bid:8} {name:24} {sum(map(len, texts)):6d} {n_img:3d} {str(bool(res.get('is_error'))):>5}")
            if res.get("is_error"):
                bad.append(f"{bid} {name}: is_error with a prediction present")
            for tx in texts:
                if FORBIDDEN.search(tx):
                    bad.append(f"{bid} {name}: forbidden content")
    missing = set(tools) - covered
    if missing:
        bad.append(f"tools not covered: {sorted(missing)}")
    print(f"\n{len(tools)} tools registered")
    for b in bad:
        print("PROBLEM:", b)
    print("SMOKE OK" if not bad else f"SMOKE FAILED ({len(bad)} problems)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
