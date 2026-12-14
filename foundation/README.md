# Path-ND foundation layer: a weekend prototype

I built this over one weekend on one desktop (RTX 4090, 64 GB RAM). It runs the steps in the
*AI-Ready Path-ND Neuropathology Pipeline* doc and the *Foundation Layer* / Via SOW on the 672 SEA-AD
slides I have locally (84 donors, 4 brain regions, 2 IHC stains). It's a prototype to make the
pipeline concrete and give the calibration work something to react to. It doesn't compete with the
Via build. Every threshold here is a **proposal** until a neuropathologist signs it off.

## What's in it

| pipeline step (doc / SOW) | what I built | where |
|---|---|---|
| Stage 1 / Module 1: intake and integrity | Opens every slide, checks the resolution policy (0.50 µm/px, 20×), the pyramid levels and 9 probe tiles, and extracts scanner metadata | `intake.py` → *Intake* page |
| Stage 2 / Module 2: slide-level QC | Tissue mask (slide-adaptive, works on very pale slides), tissue area, focus (Laplacian variance on full-resolution patches), staining statistics | `scan.py` → *Cohort & QC* |
| Stage 2 / Module 3: artifact masking | Folds, tears/holes and pen ink as masks you can switch on over the slide; focus sample points (red = slide's blurriest 10%) | `scan.py` → slide page overlays |
| Calibration (SOW Phase 2) | Distribution of every QC metric with proposed thresholds, plus a sign-off box on every slide (pass / borderline / fail + artifact types) that saves to a log and feeds an agreement table | `cohort.py` → *QC calibration* |
| Stage 3 / Module 4: stain normalisation | Reinhard normalisation to a reference slide per stain; measures colour drift across scan batches before and after | `thumbs_norm.py` → *Stain normalisation* |
| Pathology quantification | Colour-family maps of the two chromogens per stain (AT8 / pTDP-43, 6E10 / Iba1) at 4 µm/px; which colour is which marker is decided by matching against the lab's HALO numbers, then validated | `scan.py`, `cohort.py` → *Validation vs HALO* |
| ROI prioritisation for spatial omics | Top 3 non-overlapping Visium-sized (6.5 mm) windows per slide, ranked by marker burden × tissue × (1 − artifact) | `cohort.py` → slide page "ROIs" |
| Module 5: embedding search | Click anywhere on a slide → most similar tissue in *other* donors, using pathology-model embeddings; retrieval benchmark included | `search/` → "Find similar" |
| Module 4 write-back | Per-slide BDSA / HistomicsUI annotation documents (focus points, artifact boxes, burden heatmap, ROIs) | `export_bdsa.py` → `out/bdsa/` |
| Expert review | Blind-first review of the AI-navigator disagreements (from the NeuroStage study) | `neurostage/review/` (port 8780) |

## How to run it

```bash
cd foundation
../bench/.venv/bin/python intake.py        # ~1 min
../bench/.venv/bin/python scan.py           # ~2 s/slide on an idle machine
python3 cohort.py                           # validation, thresholds, flags, ROIs
../bench/.venv/bin/python thumbs_norm.py    # thumbnails + normalisation
python3 export_bdsa.py                      # BDSA annotation documents
cd explorer && ../../bench/.venv/bin/python server.py   # http://127.0.0.1:8790
```

Every output records its pipeline version and parameters (`out/qc/<slide>.json`).

## Adding another brain bank (2026-12-07)

Bucket access to the other banks is still pending, so I made the pipeline ready for them while I wait:

- **`banks/check_access.sh`** checks all five Path-ND buckets and reports which are open. For each open bucket it saves a listing-only inventory (no downloads). **`banks/ACCESS_REQUEST.md`** gives the exact grant to ask the owners for.
- **`run_bank.py banks/<bank>`** runs intake and QC from a `manifest.csv` + `policy.json` into `banks/<bank>/out/`. It leaves the SEA-AD outputs alone, and adds overlays and a `qc_summary.md`.
- **`intake.py` / `scan.py` 0.5** now pick pyramid levels by µm/px instead of level number. They also measure focus at about 0.5 µm/px on 40× scans, read the generic `openslide.objective-power`, and stop when a slide has no resolution recorded instead of assuming 0.50. The 0.4.1 pen-border fix is now part of the scan itself. **The 40× handling hasn't been run on a real 40× slide yet.**
- **Regression check:** rerunning intake on all 672 SEA-AD slides gives an identical `intake.csv`. Rescanning 4 slides gives identical QC numbers and masks, including the two where the pen fix had cut pen from 17 and 14 mm² to 0.

**Smoke test on one slide only:** `banks/demo_part/` holds the single Mount Sinai PART slide in the workspace bucket. It is a frontal section stained with LFB-H&E, scanned in 2016 on Aperio at 0.5066 µm/px. Intake and QC ran with no code changes. What I learned:

- The tissue mask, holes and pen worked; see `banks/demo_part/out/overlays/`. The "holes" it found are the spaces between the folds of the cortex, which is normal anatomy, not tears.
- **Fold detection needs a per-stain look.** On LFB the darkest 5% of tissue is myelinated white matter, so folds are measured against white matter. Real folds in the grey matter could be missed.
- **Focus:** this slide's median (1406) is right next to SEA-AD's (1304), so one slide shows no stain effect. Focus flags are still computed per stain within a bank, as a precaution, because Laplacian variance does depend on stain contrast.
- **Stain burden doesn't transfer.** On this slide the SEA-AD IHC colour families label 47% of tissue "light blue" and 36% "brown". That's just LFB and eosin. `run_bank.py` leaves burden out for any stain not listed in `calibrated_stains`.

One slide is a smoke test, not validation. The real per-bank work is calibrating thresholds and stains once a bank's slides are readable.

## What it doesn't do (yet)

- **No H&E, one brain bank.** SEA-AD here is IHC only, from one site, so cross-bank harmonisation and
  H&E→tau transfer (Modules 1–2 of the doc) are untested.
- **Thresholds aren't calibrated.** They're starting points for the SOW's 50-slide neuropathologist review.
- **No live BDSA.** The annotation export follows the large_image schema but wasn't loaded into a server.
- **Search covers sampled tiles only** (256 per slide). Dense tiling needs a free GPU.
- **Literature discovery** (the third doc) needs CONCH, a gated model, plus a paper corpus. Not started.
