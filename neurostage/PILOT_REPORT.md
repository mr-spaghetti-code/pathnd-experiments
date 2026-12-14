# NeuroStage pilot v0: results (2026-12-05)

**Local only.** This report contains per-donor pathology labels, so it stays out of anything published, per CLAUDE.md. Donor IDs never appear: d0–d4 are arbitrary indices.

## What was run

**Data.** 5 SEA-AD dev donors, chosen to span the range: Braak II, III, IV, V, VI; CERAD 0, 0, 0, 2, 3. Each donor has 8 slides: 2 stains × 4 regions (HIP-MEC, MTG, DLPFC, V1-V2).
- Stain AT: AT8 tau + pTDP-43, duplex.
- Stain I6: Iba1 + 6E10 amyloid, duplex.
- That makes 40 whole-slide images at 20× (0.50 µm/px), about 48 GB, downloaded from the public SEA-AD bucket.

**Arm A, Fable 5.2 navigators.** One agent per donor and stain (10 agents). Every transcript records the model ID `claude-fable-5-2`. Each sees only blinded slide IDs plus region and stain, through a pan/zoom viewer: `viewer/server.py` and `viewer/view.sh`.
- Budget: 30 views per slide.
- Outputs:
  - per-slide findings;
  - a Braak probability distribution for AT;
  - CERAD and Thal-lite distributions for I6.
- Protocol: `protocol/navigator_v0.md`.

**Arm C, HALO baseline.** Multinomial logistic regression on the public HALO quantifications, all 84 donors, leave-one-donor-out. Note that this fit uses the labels of the 74 sealed donors. That does not affect the navigators, but it means those labels have been used once. Inputs:
- %AT8 area and AT8 cells/area;
- %6E10 area, dense-core area and object count;
- for each sampled region, plus EC/TEC.

Script: `halo_baseline.py`.

**Arm B, feasibility check.** Frozen NeuroFM (`MountSinaiCompPath/neuroFM_HE20x`, ViT-L, CC-BY-NC-SA) embeds 4,096 tissue tiles per slide, at 224 px and 20×. Scripts: `embed_slides.py`, `armB_pilot.py`.

## Results

### Stage calls on the 5 pilot donors

| donor | true Braak | navigator (p true) | HALO-LOO (p true) | true CERAD | navigator (p true) | HALO-LOO | true Thal → lite | navigator lite (p) | HALO lite |
|---|---|---|---|---|---|---|---|---|---|
| d2 | II | III (0.22) | 0 (0.14) | 0 | 0 (0.87) | 0 | 0 → 0 | 0 (0.78) | 0 |
| d4 | III | II (0.28) | IV (0.11) | 0 | 0 (0.85) | 0 | 1 → 1 | 0 (p true 0.12) | 0 |
| d3 | IV | IV (0.46) | IV (0.87) | 0 | 2 (0.05) | 1 | 2 → ≥2 | ≥2 (0.55) | ≥2 |
| d0 | V | V (0.45) | V (0.95) | 2 | 3 (0.34) | 3 | 4 → ≥2 | ≥2 (0.96) | ≥2 |
| d1 | VI | VI (0.52) | VI (0.97) | 3 | 3 (0.70) | 3 | 5 → ≥2 | ≥2 (0.96) | ≥2 |

### Summary

| target | Fable 5.2 navigator | HALO-LOO, same 5 donors | HALO-LOO, all 84 donors | majority prior, 84 |
|---|---|---|---|---|
| Braak exact / within 1 / mean abs err | 3/5, 5/5, 0.40 | 3/5, 4/5, 0.60 | 0.63, 0.90, 0.51 | 0.40 exact, 0.86 err |
| CERAD exact / within 1 / mean abs err | 3/5, 4/5, 0.60 | 3/5, 5/5, 0.40 | 0.61, 0.94, 0.46 | 0.36 exact, 1.17 err |
| Thal-lite exact | 4/5 | 4/5 | 0.90 | 0.83 |
| mean p(true), Braak | 0.39 | 0.61 | 0.54 | — |

**How to read this:**
- **Sample size.** n = 5 donors per target. A single donor flips any of these numbers, so the pilot shows the method works but does not measure skill.
- **Where the navigator lands.** On these donors it is in the same range as a regression on expert-grade HALO quantification. It ranks donors almost perfectly: Spearman 0.90 for Braak and 0.88 for CERAD.
- **The only Braak errors** are the II/III pair (d2 and d4), which it swapped. That is the hardest distinction on these 4 regions, since stages I–III differ in entorhinal vs hippocampal spread within one slide.
- **Confidence.** The navigator is under-confident when right (p 0.45–0.52 on its correct calls) and not badly wrong when wrong. HALO-LOO is sharper but put 0.11–0.14 on the true stage for the two early donors.
- **CERAD miss on d3.** The navigator called CERAD 2 against a true 0. It reported compact/cored plaques in V1-V2. This donor has Thal 2, so amyloid is present. The error is in treating cored-looking plaques as neuritic, which 6E10 alone can't confirm; the navigator flagged this limitation itself. HALO also over-called this donor (CERAD 1).
- **CERAD miss on d3, HALO check.** HALO for d3's V1 shows amyloid present (0.46% area), but dense-core area is at the 26th cohort percentile. That supports an over-read of plaque type rather than invented plaques.
- **pTDP-43.** No navigator reported pTDP-43 inclusions. The donor table gives a nonzero `late_tdp43_score` for d3 (1) and d1 (2). I have not verified how that field encodes LATE stages or regions.
  - HALO puts d1's hippocampal and MEC pTDP-43 cell density at about the 45th cohort percentile, below the median.
  - So the slides don't show a clear miss. pTDP-43 detection is **untested** by this pilot, not shown to fail.
  - The navigators repeatedly said they could not separate the pTDP-43 chromogen from lipofuscin or background.

### Lesion-level plausibility: navigator density calls vs HALO, per slide

Each navigator call (none / sparse / moderate / frequent → 0–3) is compared with HALO grey-matter burden for the same donor and region. AT uses the higher of the tangle and thread calls against %AT8 area; I6 uses total plaques against %6E10 area. Script: `lesion_plausibility.py`.

| stain | n slides | Spearman(call, HALO) | HALO median by call: 0 / 1 / 2 / 3 |
|---|---|---|---|
| AT | 20 | **+0.88** | 0.009 / 1.54 / 0.84 / 5.65 % |
| I6 | 20 | **+0.92** | 0.000 / 0.003 / 0.55 / 2.50 % |

- **"None" calls are reliable.** All 18 slides called "none" have HALO near zero: ≤0.2% AT8 area and ≤0.002% 6E10 area.
- **The biggest under-call** is d1's V1-V2 on AT, called sparse against 3.0% AT8 area, the highest V1 value in the pilot. The navigator still staged that donor VI.
- **Comparison with Arm B.** At slide level the navigators' semi-quantitative reads track HALO at least as well as frozen NeuroFM + ridge (AT +0.83, I6 +0.59). The NeuroFM numbers come from very little training, so this is a pilot-scale comparison only.

### Arm B: do frozen NeuroFM embeddings carry the burden signal?

Setup:
- Target: the donor's HALO grey-matter %AT8 area (AT slides) or %6E10 area (I6 slides) for that region.
- Folds: leave one donor out.
- Size: 20 slides per stain.

| predictor | AT ρ | I6 ρ |
|---|---|---|
| NeuroFM slide-mean → ridge | +0.83 | +0.59 |
| NeuroFM, mean of the top-5% tiles along PC1 → ridge | +0.82 | +0.79 |
| region identity only | +0.12 | −0.80 |
| NeuroFM, within-region (region means removed) | +0.85 | +0.70 |
| crude colour burden (dark-pixel fraction, no training) | +0.67 | +0.60 |
| crude colour burden, within-region | +0.78 | +0.66 |

- **What it shows.** A model pretrained on H&E, frozen, with 16 training slides per fold, already tracks IHC burden within a region. It is **comparable** to a crude colour measure, not clearly better: I6 slide-mean 0.59 vs colour 0.60, and the within-region gaps are 0.07 and 0.04 on 20 slides. The hot-spot row was the best of several variants I tried, and its PC1 was fit on tiles that include the held-out donor.
- **Caveats:**
  - **Small n.** n=20 slides from 5 donors.
  - **Weak baseline.** The colour baseline is deliberately crude; proper colour deconvolution would be stronger.
  - **Sign chosen after the fact.** The "PC1, no training" row in `armB_pilot.py` uses |ρ|, so its sign was picked post hoc.
  - **Burden is not stage.** This is a proxy target, not staging itself.

### Run-to-run variance (unscored repeats)

The runs on the old viewer (`results/plumbing/`) are repeats on the same donors with an earlier viewer version, so they are not exact replicates. They show how much a single run varies:

- **d0 AT:** IV, then V, then V on v1. The true stage is V.
- **d2 AT:** III on the old viewer, III on v1. The true stage is II.
- **d4 AT:** III on the old viewer, which is correct, then II on v1.
- **d0 I6:** CERAD 3 both times. The true score is 2.

So 3/5 exact is within single-run noise. The full study should average 2–3 runs per donor, or at least report their spread.

## Cost and behaviour of the navigators

- **Refusals:** none, in 10 of 10 runs and on all 40 slides (top-level and per-slide `refused` flags both checked). This contrasts with the 41.5% refusal rate reported for Claude Fable 5 on PathVQA (preprint 2607.10849; different task and framing).
- **Views:** 35–65 per donor and stain, out of 120 allowed; mean about 54, roughly 13 per slide. Logged and self-reported counts match, except one run that logged 41 and self-reported 43.
- **Time and tokens:** about 2.5–8 minutes per run, about 115k–165k subagent tokens. The 10 runs total about 1.4M tokens.
- **Blinding audit** (`audit_blinding.py`, which parses each transcript's tool calls against a whitelist):
  - **Tools:** every run used only Read, Bash and Write. No web, Grep, Glob or subagent calls.
  - **Reads:** every Read was the protocol or a PNG of that run's own 4 slides.
  - **Viewer:** every viewer request under the run's tag was for its own 4 IDs.
  - **Bash:** commands were `view.sh`, or writes and inline `python3` edits of the run's own JSON. The exceptions were two runs that listed their own views folder; one discarded the output, the other used a glob on its own file names.
  - **Limitation:** navigators have Bash, so blinding is enforced by instructions plus audit, not by a sandbox. The shared views folder also holds other runs' blinded IDs, though no labels. v1 of the full study should run navigators with only a viewer tool.
- **Incidental finding, donor d4:** three runs independently reported a focal 1.5–2 mm lesion in the DLPFC: two AT runs (one on the old viewer) and the I6 run. They describe nests of large, crowded, epithelioid cells that neither chromogen labels, rimmed by Iba1+ cells on I6, at matching coordinates. Their interpretations include a non-neural infiltrate, a possible metastatic deposit, or carry-over tissue. **This needs review by a neuropathologist;** it is not a diagnosis.
- **Other recurring observations:**
  - The navigators inferred the chromogen assignment from morphology consistently: navy/blue-black = AT8 or Iba1, brown = pTDP-43 or 6E10.
  - They flagged myelinated fibres as a thread mimic under contrast boost.
  - They flagged that the V1/V2 border and entorhinal layer II are hard to place.

## Engineering issues found and fixed during the pilot

The 4 navigator runs made on the earlier viewer (v0) are kept in `results/plumbing/` and are **not scored**. All scored runs used viewer v1.

1. **Washed-out images.** The slide's embedded ICC colour profile, a very large iCCP chunk, was copied into every PNG. This made overviews render greyscale or quantised for the agent. Fix: strip the profile before saving.
2. **Per-view contrast.** Per-view autocontrast amplified JPEG noise on glass, and darkness wasn't comparable between views. Fix: one fixed stretch per slide (glass = white, black point from tissue).
3. **Debris in the stretch.** Black debris or ink anchored the black point, making one MTG slide pale. Fix: exclude near-black pixels. One navigator still found that slide pale after the fix; this is an open limitation.
4. **Tissue mask, first rule.** Otsu on saturation selected chromogen, not tissue, which biased tile sampling toward pathology.
5. **Tissue mask, second rule.** Grey-level Otsu collapsed on slides with small, very dark objects. Fix for both: tissue = darker than glass by 8 grey levels, and not near-black.
6. **Unreadable labels and silent argument errors.** Fixes: tick labels on white backgrounds; `view.sh` checks its arguments.

## What I'd change before scaling to the full study (74 sealed donors)

0. **Cross-slide contrast.** Several v1 navigators said the per-slide stretch makes slides look non-comparable: an almost unstained V1 rendered darker, and counterstain colour shifted. Braak staging is a comparison between slides, so this is an open limitation. Fix: one fixed stretch per stain (or per batch), not per slide, and possibly an unboosted view on demand.

1. **Tool-only navigators.** Give navigators a viewer tool only, with no Bash. That makes blinding structural, and the shared views folder (which shows other runs' IDs) goes away.
2. **Protocol fixes:**
   - Make `best` unambiguous for I6 by adding `thal_lite_best` to the schema.
   - Use integer stage keys.
   - Ask explicitly for the chromogen assignment and the reason for it.
3. **Controls from the research plan:**
   - a no-image control (same prompt, region and stain only);
   - repeat runs on the same donor to measure run-to-run variance;
   - option-order checks.
4. **Arm B at scale.** It needs slides for all 84 donors. Estimate: 84 × 8 slides × 1.2 GB ≈ 800 GB, or about 400 GB for AT only. That is about 10–20 hours of download at the observed 11–13 MB/s, and about 25 s per slide to embed on the 4090. Option: stream tiles instead of storing whole slides.
5. **Head to head, Arm C.** The HALO model is the natural ceiling to beat: 0.63 Braak exact over 84 donors. The navigator needs about 30+ donors before its comparison with HALO has useful confidence intervals.

## Files

| what | where |
|---|---|
| Scored outputs | `results/pilot_v0/v1*.json` |
| Old-viewer runs (not scored) | `results/plumbing/` |
| Scorer | `score_pilot.py` |
| HALO baseline | `halo_baseline.py` |
| Slide-level plausibility vs HALO | `lesion_plausibility.py` |
| Blinding audit | `audit_blinding.py <task transcript dir>` |
| Arm B | `armB_pilot.py` |
| Features | `features/neurofm/*.npz` (40 slides × 4,096 tiles × 1024-d, fp16) |
| Viewer log | `logs/viewer_requests.jsonl` |
| Labels, manifest, split and HALO tables | `sealed/` (chmod 700) |
