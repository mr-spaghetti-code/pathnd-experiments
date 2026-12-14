# NeuroStage main study: results (2026-12-06)

**Keep local.** This report summarises donor pathology labels in aggregate. It names no donor IDs, but don't publish it without review.

## Question

Can a frontier model (Fable 5.2), working as a blinded "navigator" through a pan/zoom slide viewer, stage Alzheimer's neuropathology zero-shot from IHC whole-slide images? It gets no training and no labels. It reads four slides per donor (hippocampus/entorhinal, MTG, DLPFC, V1-V2).

- **AT stain** (AT8 tau + pTDP-43): gives the Braak neurofibrillary stage (0–6).
- **I6 stain** (Iba1 + 6E10 amyloid-β): gives the CERAD neuritic plaque score (0–3) and a Thal-lite amyloid-spread call (0 none, 1 neocortex only, 2 also entorhinal/hippocampal).

## What was run

- **Protocol:** `protocol/navigator_v1.md` v1.1, unchanged from the pilot fixes.
  - Budget: ≤30 views per slide and ≤120 in total.
  - The contrast boost is fixed per stain.
  - The model must state its chromogen assignment and give probabilities over stages.
- **Navigators:** `neurostage-navigator` subagents (Fable 5.2), one per donor × stain.
- **Blinding:** a PreToolUse gate (`viewer/gate.py`) allowed only three things: `viewer/view.sh`, reading the protocol and the run's own PNGs, and writing the run's own result JSON. Slide IDs are opaque, and the run plan holds no donor information.
- **Runs:** 198 in total, all completed, with no refusals.
  - 148 sealed first-pass runs: 74 donors × 2 stains. **This is the primary analysis.**
  - 10 dev-reserve runs: 5 donors.
  - 40 repeat runs: 20 donors × 2 stains, read blind a second time.
- **Comparators,** scored on the same donors:
  - **HALO-LOO:** multinomial logistic regression on the SEA-AD HALO quantitative features, leave-one-donor-out over all 84 donors. This is a supervised model on expert quantification.
  - **Majority prior:** the most common stage in the 84-donor cohort. The cohort includes each test donor, which makes the prior slightly optimistic.
  - **No-image control:** Fable answering the same protocol with no slides. Its most likely call equals the majority prior on all three targets.
  - **Frozen-embedding probes (Project 3, `bench/`):** a ridge regression on mean tile embeddings from the 4 AT slides. Trained with donor-held-out 5-fold CV over 84 donors.
- **Uncertainty:** 95% CIs from 2000 donor-bootstrap resamples. Paired differences are computed on the same donors.

## Results: sealed donors (n = 74 per target)

| Target | Navigator | HALO-LOO (supervised) | Majority prior |
|---|---|---|---|
| **Braak** exact / within-1 | 0.49 [0.38, 0.59] / 0.89 | 0.65 [0.54, 0.76] / 0.93 | 0.43 / 0.89 |
| Braak MAE (stages) | 0.62 [0.47, 0.77] | 0.46 [0.30, 0.64] | 0.72 [0.55, 0.91] |
| Braak Spearman ρ | 0.77 | 0.72 | n/a |
| **CERAD** exact / within-1 | 0.54 [0.43, 0.65] / 0.88 | 0.61 [0.50, 0.72] / 0.93 | 0.36 / 0.69 |
| CERAD MAE | 0.58 [0.43, 0.74] | 0.47 [0.32, 0.64] | 1.11 [0.86, 1.36] |
| CERAD Spearman ρ | 0.64 | 0.68 | n/a |
| **Thal-lite** exact | 0.95 [0.89, 0.99] | 0.92 [0.85, 0.97] | 0.86 |
| Thal-lite MAE | 0.05 [0.01, 0.11] | 0.11 [0.03, 0.20] | 0.23 |

Paired MAE differences on the same donors (negative = navigator better):

| Target | navigator − HALO | navigator − majority prior |
|---|---|---|
| Braak | +0.16 [−0.04, +0.35] | **−0.09 [−0.31, +0.11]** (not significant) |
| CERAD | +0.11 [−0.08, +0.31] | **−0.53 [−0.80, −0.30]** vs the mode (3); **−0.26 [−0.50, +0.00] vs the median (2)**, borderline |
| Thal-lite | −0.05 [−0.15, +0.03] | **−0.18 [−0.31, −0.07]** |

The navigator's calibration is poorer than HALO's. The mean probability it gave the true stage was 0.39 vs 0.55 for Braak and 0.47 vs 0.56 for CERAD.

The numbers with dev-reserve donors included (n = 79) are essentially the same (`results/main_v1_scoring/score_all.txt`).

### What this means

1. **Thal-lite (does amyloid reach the medial temporal lobe?):** the navigator is as good as HALO, possibly better, and clearly better than the prior. This is the easiest task: it asks "is amyloid present here?"
2. **CERAD:** the navigator beats the majority prior, but **the majority (3) is a weak MAE baseline**. Against always guessing the median (2), the gain is borderline: −0.26 [−0.50, +0.00] (see `bench/results/upgrade/checks.md`, added 2026-12-06). It is not significantly worse than HALO. But it mainly separates **none from some**: true-0 donors were called 0 in 10 of 12 cases. It **cannot separate 1, 2 and 3**:
   - none of the 11 true-1 donors was called 1 (7 were called 3);
   - 19 of 24 true-2 donors were called 3;
   - the mean signed error is **+0.50 [+0.34, +0.68]**.

   Navigators said why in almost every run. 6E10 stains amyloid, not the dystrophic neurites that define a *neuritic* plaque, so they used cored/compact plaque density as a proxy. That proxy saturates.
3. **Braak:**
   - **Not established.** On the sealed donors the navigator is not significantly better than the majority prior on MAE, and exact accuracy is only +0.05 [−0.09, +0.20] higher. *This corrects my earlier interim statement that it "clearly beats guessing" on Braak. That holds for Thal-lite; for CERAD it is borderline against a median guess, and it does not hold for Braak.*
   - **The ordering is good, though:** ρ = 0.77, comparable with HALO's 0.72.
   - **The calls run systematically low.** The mean signed error is **−0.49 [−0.68, −0.31]**:
     - 11 of 21 true-IV donors were called II–III;
     - 13 of 32 true-V donors were called III–IV;
     - 7 of 13 true-VI donors were called V.
   - **Two failure modes:**
     - **Under-calling sparse neocortical tau:** MTG and DLPFC involvement is called "patchy/sparse" and discounted, so IV becomes III and V becomes IV.
     - **V vs VI:** this hinges on striate cortex. Navigators almost never found the stripe of Gennari on these IHC slides, and many V/VI calls were close to 50/50.

     The stripe of Gennari affects only V vs VI. Most of the deficit comes from the first mode.
4. **Exploratory only (post hoc, fitted on the sealed labels):** a leave-one-out linear recalibration of the navigator's *expected* Braak stage gives MAE 0.42 [0.30, 0.55]. That is in the range of HALO and the embedding probes. The navigator's probability distributions therefore carry most of the ranking information, offset by a consistent bias.

   **This makes it a supervised method and is not a zero-shot result.** A pre-registered calibration on held-out donors would be needed to claim it. For CERAD the same recalibration does not help (MAE 0.58). Script: `recal_exploratory.py`.

### Navigator vs frozen-embedding probes (Braak, same 74 donors)

The probes are supervised (trained on donor-held-out folds); the navigator is zero-shot. On these donors:

| Probe (ridge, 4 AT region means) | Probe MAE | Navigator − probe MAE |
|---|---|---|
| Midnight (kaiko, pathology) | 0.39 | +0.23 [+0.09, +0.36] |
| DINOv2-L (natural images) | 0.38 | +0.24 [+0.09, +0.39] |
| NeuroFM (neuropathology) | 0.47 | +0.15 [0.00, +0.31] |
| random projection of pixels | 0.49 | +0.14 [−0.01, +0.28] |

A cheap supervised model on frozen features beats the zero-shot navigator on Braak. Even random pixel projections come close, because Braak in this cohort is largely "how much brown tau is there, and where". The navigator's value is not raw accuracy. It lies elsewhere:
- it needs no labels;
- it produces a readable, region-by-region rationale;
- it can be audited.

## Reliability

- **Repeat agreement:** 40 blind re-reads of the same donor and stain.
  - Same best stage in 88% (AT 90%, I6 85%), and within one stage in 100%.
  - Thal-lite was identical on every repeat.
- **Chromogen assignment:** every run stated how it decided which colour was which.
  - On I6 this was consistently consistent with the morphology.
  - On AT the pTDP-43 chromogen was often assigned "by exclusion" because inclusions were rarely seen, so the pTDP-43 calls are low-confidence.

## Blinding and protocol audit

From `audit_main.py` (gate log plus viewer server log; see `results/main_v1_scoring/audit.txt`).

**Blinding:**
- **Requests:** 10,186 image views under the 198 run tags; **0** requested a slide not assigned to that run.
- **Isolation:** no navigator agent touched another run's view folder.
- **Gate decisions:** 19.4k by navigators, of which **8 were denials**, all of the same kind. A navigator tried to patch its own result JSON with an inline Python script; it was denied and rewrote the file with Write. None was an attempt to reach data.

**Deviations from protocol:**
- **View budget:**
  - Two runs exceeded 120 total views in the server log (max 132). Both were restarted after an API failure, so the count pools two attempts.
  - 13 (run, slide) pairs exceeded 30 views (max 53). Eight of them are in restarted runs; five are genuine overruns. The server count also includes re-requests of the same box.
  - Navigator self-reported view counts were mostly 30–65 per run.
- **Interruptions:** usage-limit (HTTP 429) failures interrupted runs three times.
  - 16 run tags were read by more than one agent: they failed and restarted from scratch.
  - 13 runs were *resumed* mid-read after a limit reset, with one extra message ("continue from where you stopped, keeping your view count"). Those carry their earlier transcript, so they are not fresh reads.
- **Schema departures:** a few JSONs used values outside the schema ("not assessable", an extra `ptdp43_note` key). These do not affect scoring.
- **Interim looks:** I scored sealed results at about 40, 108 and 120 runs to monitor progress. The protocol was **not** changed after any look.

**Advisor confound (important):**
- Navigators had the server-side `advisor` tool (a reviewer model that sees the navigator's own transcript). The user setting `advisorModel` is `fable`, so the reviewer was a second Fable instance, not a stronger model.
- 216 of 223 navigator transcripts (including failed attempts) called it, 459 calls in all (about 2 per run).
- The gate does not see these calls. Blinding is unaffected, because the advisor sees only what the navigator saw.
- **But the results are Fable 5.2 plus a Fable self-review, not a single unaided pass.** A no-advisor arm is needed to isolate Fable.

## Cost and behaviour

| | AT (Braak) | I6 (CERAD/Thal) |
|---|---|---|
| Time per run | ~6–8 min | ~3 min |
| Tool calls per run | ~100–130 | ~70–90 |
| Subagent tokens per run | ~90–120k | ~65–90k |
| Self-reported views per run | ~45–65, with V1-V2 using the most in the hunt for striate cortex | ~35–45 |

## Conclusions

1. **Promising for amyloid, not yet for tau staging.** Zero-shot Fable navigators match a supervised HALO model on amyloid spread (Thal-lite) and on detecting any amyloid. On CERAD they beat the most-common-stage prior, but only borderline beat a median guess (−0.26 [−0.50, +0.00]), and they saturate at the top two grades. On Braak they order donors well but call stages systematically about half a stage low, and are not better than always guessing the common stage.
2. **The errors are systematic, which is good news.** Both main failures are specific and fixable in the protocol:
   - **CERAD:** CERAD needs neuritic morphology that a 6E10 stain cannot show. Score "compact-plaque density" as its own field and map it with a fixed rule, or add an AT8 neuritic-plaque read from the AT slide.
   - **Braak:** add explicit guidance and examples on what counts as neocortical involvement (density thresholds for MTG/DLPFC). Supply or derive an annotation of striate cortex (the V1-V2 HALO area polygons, *Primary-Visual*, exist and could be given as a landmark overlay without labels).
3. **On raw Braak accuracy, a supervised probe on frozen pathology-model embeddings is better and far cheaper.** The case for navigators is label-free use, readable rationale and audit, not beating a trained model.

## Next steps I'd suggest

1. **No-advisor arm:** re-run about 20 donors × 2 stains with the advisor disabled, to measure Fable alone.
2. **Protocol v1.2:** add the CERAD mapping rule, the neocortical-involvement guidance and the striate landmark overlay. Pre-register a calibration step fitted on dev donors only, then test on a fresh sealed split.
3. **Hybrid:** feed navigator region-level density calls alongside frozen embeddings into the probe, and ask whether the readable features add anything.

## Files

- **Protocol and navigator definition:** `protocol/navigator_v1.md`, `.claude/agents/neurostage-navigator.md`
- **Raw results:** `results/main_v1/*.json` (198)
- **Scoring:**
  - `score_main.py`, giving `results/main_v1_scoring/score_sealed.txt` and `score_all.txt`
  - `analysis_main.py` (confusions, bias, probe comparison, repeats), giving `results/main_v1_scoring/analysis.txt`
  - `recal_exploratory.py` (exploratory recalibration)
- **Audit:** `audit_main.py`, giving `results/main_v1_scoring/audit.txt`; raw logs are `logs/gate.jsonl` and `logs/viewer_requests.jsonl`
- **Run plan (sealed, contains donor mapping):** `sealed/run_plan.csv`
- **Embedding benchmark:** `../bench/results/probe_results.md`
