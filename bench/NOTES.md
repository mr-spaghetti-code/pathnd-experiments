# Benchmark infrastructure notes

All fixed choices are in `config.json`. Pipeline (all re-runnable / resumable):

```
.venv/bin/python slides.py      # -> slides.csv (only slides whose .svs exists; *.part ignored)
.venv/bin/python tiles.py       # -> tiles/<blind_id>.npz (256 seeded tissue tiles, 8 processes)
.venv/bin/python layers.py      # -> tiles/<blind_id>_layers.npz + layers_summary.csv (8 processes)
flock /tmp/bench_gpu.lock .venv/bin/python embed.py --encoder <name> [--batch N]   # -> emb/<name>/
```
Re-run all four in that order whenever more slides finish downloading.

## Folds
`cv_fold` comes from `slides_nonpersonal.csv` (joined on `slide`). Across the full pilot+main
manifests it is present for every AT/I6 slide and donor-consistent, so the md5(donor) % 5 fallback
is NOT used. The scheme is decided on the full manifest, so it does not flip as slides arrive.
With the slides downloaded so far, donors per fold are uneven (9/9/4/4/4 on 2026-12-05).

## Layer labels (task `layer`)
Investigated the public bucket `sea-ad-quantitative-neuropathology`:
* Each slide directory has `analysis_masks/` with large `.tif` masks (never downloaded) and small
  HALO `.annotations` XML files (polygons, vertices in level-0 pixels of the same .svs). MTG keeps all
  layers in `<slide>.annotations` next to the .svs. Largest file fetched: ~1.2 MB; cache in `masks/`.
* Content by region: DLPFC and MTG have Layer1, Layer2, Layer3, Layer4, Layer5-6; HIP-MEC has
  subfields (CA1-4, DG, EC, SB, TEC; L/R merged); V1-V2 has only Primary-Visual / Higher-Order-Visual
  areas (no layers).
* Polygons are rasterised at 1/16 scale (NegativeROA subtracted); each tile gets per-class area
  fractions; label = argmax if its fraction >= 0.5, else -1.
* Alignment: some slides' polygons visibly do not match the local scan (shifted or drawn on a
  different section). A QC gate (config `layers.alignment_gate`: >= 96% of annotated area on tissue;
  for layered slides Layer5-6 rarely near glass and Layer1 >= 3x more often near glass) sets
  `aligned=False` and all labels to -1 for failing slides (fractions are kept). Thresholds were set
  by visual inspection of overlays in the previous session; they are heuristic, not ground truth.
* Coverage on 2026-12-05 (236 slides): 96 of 118 DLPFC/MTG slides pass (28 donors; 8,000 labelled
  tiles: L1 865, L2 964, L3 2,589, L4 562, L5-6 3,020); 22 fail the gate. Subfield/area labels:
  91 of 117 HIP-MEC/V1-V2 slides pass.
* Caveat: Layer4 is the smallest class and AT/I6 are IHC stains, not Nissl, so layer cues are mostly
  tissue architecture plus stain distribution.

## Embedding
See `encoder_api.md`. `encoders/resnet50_imagenet.py` is the template and smoke test
(3 slides: ~3,400 tiles/s GPU at batch 128, 0.8 GiB peak). embed.py never takes the GPU lock.

## Adversarial review (2026-12-06)

Scripts and figures in `verify/` (CPU unless noted; the fp32 check ran under `flock /tmp/bench_gpu.lock`).
Headline numbers in `results/probe_results.md` are unchanged: no bug affected any reported metric.

* **Donor leakage: OK.** `verify/check_folds_labels.py`: 0 donors shared between train and test in outer
  folds or inner GroupKFold, for slide tasks (236 slides / 30 donors), layer tiles (4,494 / 28),
  tile_region training tiles (7,552 / 30) and Braak (29 donors, one row each; inner KFold over donors).
* **Labels: OK.** region/stain/donor/cv_fold match both the sealed manifests and slides_nonpersonal (0 mismatches);
  Braak = `path_braak_neurofibrillary_tangle_stage`, and the 4 slides per donor are that donor's AT slides of each region.
  Layer polygons follow the pial surface and grey/white boundary (`verify/polys_*.png`, `verify/layers_*_tiles.png`).
  Caveat: L1 tiles often contain the ragged pial edge and glass, a partial edge shortcut.
* **Preprocessing / numerics: OK.** Normalisation, input size and token choice match each model card (Midnight
  mean = std = 0.5 with CLS+mean-patch; others ImageNet with CLS). An independent fp32 recompute (official
  processor for phikon, torchvision for the others) vs the stored fp16-autocast feats gives cosine >= 0.99998
  for all 5 encoders (`verify/check_fp32.py`). Sampled tiles: median 77% of pixels are tissue, 2.3% of tiles are <25% tissue.
  8/236 slides have MPP 0.5049 rather than 0.5016 (negligible).
* **Statistics: OK, with caveats.** CIs come from donor resamples; the scaler sits inside the Pipeline; the same folds are
  used for every encoder; C/alpha are chosen by inner CV only, and v1 vs current caches are identical (no retuning).
  Many chosen C values sit on the grid edge (C = 10 in ~10/35 region4_AT folds; ridge alpha = 0.1 in 9 Braak folds),
  so the grid is truncated. This can only under-fit, not leak.
* **Plausibility: PROBLEM, region is confounded with scan batch.** `verify/check_batch*.py`, `verify/scan_meta.csv`:
  - Scan date (Aperio header) alone, kNN under the same donor folds, gives region4 balanced accuracy **0.848**,
    the same as dinov2_l (0.852). Most regions were scanned in different periods (MTG mostly 2021-01/02,
    HIP-MEC 2022-02..05, V1-V2 2022-07..2023-07); 183/236 slides are in region-pure scanner+day batches.
  - Errors follow the scan epoch: MTG scanned 2021-08+ (co-scanned with DLPFC) has recall 0.50-0.75, with 10-35%
    called DLPFC. Earlier MTG has recall 0.92-0.97 and is never called DLPFC.
  - Scan epoch is decodable within DLPFC alone (early vs 2023, donor folds): bacc 0.79-0.85 for the
    encoders vs 0.71 for colorhist.
  - Colorhist reaches only 0.53 on region, so this is batch texture or focus, not simple colour. Region accuracy is therefore an
    upper bound that mixes anatomy with batch. The layer task (within-slide, batch-immune) is the cleaner anatomy test.
* **Ranking: misleading for Braak.** Every encoder beats the training-fold majority on MAE (paired CIs exclude 0),
  but so do randproj and colorhist. No encoder-minus-randproj MAE difference is significant (all paired CIs include 0),
  so the Braak column cannot rank encoders ("dinov2_s best" is noise). AT is a phospho-tau stain, so tau load is visible in pixels.
  Region4: neurofm vs phikon_v2 / midnight differences include 0; neurofm > dinov2_l and dinov2_s is significant.
  Layer: neurofm beats every other encoder (paired CIs exclude 0: +0.029 vs midnight, +0.048 vs phikon_v2).
* **Fix:** `layers.py` would KeyError on a slide with only some layer classes (latent: all 118 DLPFC/MTG
  slides have all 5). Missing classes now get fraction 0. No re-run needed (outputs identical).

## Full re-run (2026-12-06, v2)
All 672 AT/I6 slides of 84 donors (folds 17/17/17/17/16 donors). Tiles, layers, baselines and all 5 encoders
re-run with 0 failures; probes cached under a new tag. v1 (236 slides) results kept as
`results/probe_results_v1_236.{md,json}` and `results/slides_v1.csv`. Layer gate: 526 aligned / 146 failing
(all regions); layer task 11,995 tiles / 81 donors. The "donors per fold are uneven" sentence in the
probe_results.md header is a stale hard-coded string; folds are now near-even.

## Upgrade v3 (2026-12-06): pre-specification, written before any attention-pooling run
All 84 donors have already been used (v1/v2 probes and the NeuroStage comparison), so all of v3 is
**development-stage**. Results are pooled out-of-fold over the same 5 cv_fold donor folds. New code is in
`upgrade/` and new outputs in `results/upgrade/`. probe.py and its cache are untouched.
- `upgrade/donor_probes.py`: ridge on 4-region mean embeddings for braak (AT) and cerad/thal/thal_lite (I6).
  Controls: majority, scan date only, true HALO features (same folds). Tile-count curve k=32/64/128/256.
- `upgrade/slide_halo.py`: slide-level HALO regression (higher n), scored by within-region Spearman.
- **Magnification:** tiles are already level 0 at 0.50 µm/px, so higher magnification is not available.
  The only levers are tile count and tile choice.
- `upgrade/mil.py`: gated-attention MIL. **Hyperparameters fixed in advance and not tuned:**
  - Per-tile LayerNorm, then Linear(D→128), GELU, Dropout 0.25, plus a learned region embedding.
  - Gated attention (hidden 64) within each region, then concatenate the 4 region vectors (512), Dropout 0.25, Linear→1.
  - Target y/ymax, MSE loss. AdamW lr 2e-4, wd 1e-2, 60 epochs, 8 donors per batch.
  - 128 random tiles per region per step in training; all 256 at test.
  - 5 seeds per outer fold. The prediction is the seed-mean×ymax, rounded and clipped. Per-seed spread reported.
  - No early stopping and no selection on test folds. Run once for all encoders, randproj and colorhist.
  - Deterministic comparator: ridge on per-region [mean, 90th-percentile] tile pooling.
  - Any change after seeing results is labelled exploratory.

## Upgrade v3 results (2026-12-06)
Summary in `results/upgrade/SUMMARY.md`.
- Pooling: MIL and mean+q90 give no gain over mean pooling, and the tile-count curve is flat.
- Braak: midnight mean-pool remains best (0.43). It now beats randproj significantly.
- Amyloid targets: no encoder beats colorhist (paired). The CERAD scan-date row is a constant prediction, so there is no batch claim.
- Baseline: for MAE use the median, not the mode. For CERAD, median 0.88 vs mode 1.20.
- Navigator vs probes on the sealed 74 (paired): the navigator wins Thal-lite, ties CERAD (beating only midnight and randproj), and loses Braak (`checks.md`).

## Overnight jobs (2026-12-06 → 07): pre-specification
1. **Job 1, `upgrade/ssl/train_dino.py`:** DINO self-distillation continued pretraining of facebook/dinov2-small on brain IHC tiles. Settings are in the script's HP dict and fixed in advance.
   - Data: `upgrade/ssl/pool.npz`, 1,008,000 random tissue regions (1,500 per slide, 256 px at 0.50 µm/px) from all 672 slides.
     **Transductive:** no labels are used, but these are the same slides we evaluate on. A per-fold version is needed for a clean claim.
   - Time budget: 6 h. The primary model is the final EMA teacher backbone, `models/dinov2_s_brain`, embedded as encoder `dinov2_s_brain` and compared with `dinov2_s`.
2. **Job 3, wide field of view:** the same 256 tile centres, each read as a 448 px region at level 0 and resized to 224, so 1.0 µm/px and a 224 µm field. Encoders get a `_wide` suffix.
3. **Job 2, extra ungated encoders,** with no terms to accept (non-commercial licences, like phikon and neurofm):
   - `kaiko_l`: 1aurent/vit_large_patch14_reg4_224.kaiko_ai_towards_large_pathology_fms.
   - `lunit_s8`: 1aurent/vit_small_patch8_224.lunit_dino.
   - Both are third-party timm ports of the official weights.
   - Skipped because their Hugging Face repos require accepting terms: H-optimus-0/1, UNI2-h, Virchow2, Prov-GigaPath.
- **Evaluation for all new encoders:** the same v3 scripts (donor probes, slide HALO) and probe.py's region4/layer tasks, with paired differences against the matching existing encoder.
- **Primary endpoints for the overnight comparisons,** named before any result: cortical-layer balanced accuracy and slide-HALO within-region Spearman, the higher-n tasks.
  - Donor targets (n=84) are secondary, because they cannot resolve encoder differences.
  - The queue reports about 100 paired intervals, so isolated "significant" cells are expected by chance.
- **SSL run restarted at 20:33.** The first launch measured its step rate during loader start-up and would have trained for only about 3.5 h. The restarted run is 57,671 steps, about 6 h.

## 2026-12-07 overnight queue
The queue completed at 03:28 with no errors. Results are in `results/upgrade/overnight/` and summarised in `results/upgrade/SUMMARY.md` §6. In brief: wide FOV improves layer accuracy and amyloid HALO correlation; brain-domain SSL improves anatomy but hurts pathology, and its gains are transductive; kaiko_l and lunit_s8 add nothing.
