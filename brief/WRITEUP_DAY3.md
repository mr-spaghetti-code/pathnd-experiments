# Part 2: does giving the AI our own tools make it a better pathologist?

*7 December 2026. A follow-up to "I spent a weekend poking at our brain slides with AI".*

Hey all,

Round two. After the first write-up I wanted to take the ideas in our *AI-Ready Path-ND Pipeline* doc
further, and to answer one question I kept coming back to:

> **If I give a frontier AI (Fable 5.2) the specialised neuropathology tools we built, does it do better
> than when it just looks at the slides?**

Same data as before: SEA-AD (Allen Institute), 84 donors, 4 brain regions, tau (AT8) and amyloid (6E10)
stains, 672 slides. Same honesty rules: the 74 test donors were sealed from the start, the AI never sees
the answers, and every model that learns from labels is tested on donors it never saw.

## 1. The main experiment: Fable alone vs Fable + our tools vs a designed hybrid

**The setup.**
- **Task:** for each of 74 sealed donors, the AI gets four slides (hippocampus, temporal, frontal and
  visual cortex) of one stain. It navigates them through a slide viewer and gives the standard
  Alzheimer's scores:
  - **Braak** for tau (0–6);
  - **CERAD** for plaques (0–3);
  - **Thal-lite** for amyloid spread (none / neocortex only / reaches the hippocampus).
- **Arms:** I ran three versions of the same model (Fable 5.2) in the same harness, on the same donors:
  1. **plain:** the slide viewer only;
  2. **tools:** the viewer plus our specialist tools: stain burden with cohort percentiles, hotspots,
     heat-map overlays, grey/white matter maps, QC;
  3. **hybrid:** the viewer plus a *calibrated proposal*. A small statistical model trained on the
     *other* donors gives a stage distribution, and Fable has to confirm it or overturn it with visual
     evidence.
- **Comparisons:** I also scored the earlier Fable run (as a Claude Code subagent with a Fable
  "advisor") and two numbers-only models with no AI: one on our stain measurements, one on the lab's
  HALO numbers.
- **Rules:** I wrote the plan down before running anything. The AI never saw a label.

**Results** (mean error in stages; lower is better; 74 donors per score):

| | Braak (tau) | CERAD (plaques) | Thal-lite (amyloid spread) |
|---|---|---|---|
| Fable, viewer only | 0.55 | 0.59 | **0.05** |
| Fable + our tools | 0.81 | 0.58 | 0.07 |
| Fable checking a calibrated proposal (hybrid) | 0.51 | 0.61 | 0.07 |
| Earlier Fable subagent + advisor | 0.62 | 0.58 | **0.05** |
| Calibrated proposal alone (no AI) | **0.39** | 0.74 | 0.26 |
| Our stain numbers, simple model (no AI) | 0.41 | 0.69 | 0.24 |
| Lab HALO numbers, simple model | 0.46 | **0.47** | 0.11 |
| Always guess the most common stage | 0.72 | 1.11 | 0.23 |

**What I learned:**

1. **Bolting tools onto a frontier AI made it worse at tau staging.**
   - **Size:** +0.26 stages vs the viewer-only arm (95% CI +0.14 to +0.38).
   - **The pattern:** with tools it called stages *lower*. It read raw numbers like "AT8 1.3% of tissue"
     as "not much tau" and looked less (24 vs 28 views). Braak is about *where* tau has spread, not
     how much tissue is stained.
   - **No effect elsewhere:** the tools didn't change CERAD or Thal-lite.
2. **A designed hybrid repairs that damage, but Fable is the wrong judge for tau.**
   - Given a calibrated stage proposal, Fable is back to its viewer-only level on Braak (0.51).
   - But the proposal alone was better (0.39). Fable overrode it in 32 of 74 donors, almost always
     downward, and was wrong more often than right (12 helped, 20 hurt).
3. **For amyloid, Fable's eyes add real value on top of the numbers.**
   - **Thal-lite:** Fable corrected all 7 proposals it overrode (0.26 → 0.07).
   - **CERAD:** its overrides helped 16 times and hurt 9 (0.74 → 0.61).
   - **Why:** judging whether amyloid reaches the hippocampus is an anatomical call, and the numbers
     can't make it.
4. **So the best setup is routing, not one model:**
   - *tau* goes to the calibrated numbers (error ~0.4, as good as the lab's HALO-based model);
   - *amyloid spread* goes to Fable looking at the slides (95% exact);
   - *plaque density* goes to Fable reviewing the numbers.

   A neuropathologist sees the cases where they disagree. Caveat: I picked this routing after seeing
   the results, so it needs confirming on fresh donors.
5. **Plain Fable through the API matched or beat the earlier Claude Code + advisor setup** (Braak 0.55
   vs 0.62). The "advisor" wasn't helping.
6. **CERAD has a ceiling for every method,** about 0.5–0.6 error. The amyloid stain (6E10) doesn't show
   the neurites that define "neuritic" plaques, so this is a stain problem, not an AI problem.

**Practicalities:**
- **Volume and failures:** 450 AI runs; no run failed to submit.
- **Infrastructure:** 23 runs were killed by my own memory limit and rerun.
- **Cost per run:** about $0.75, about a minute each.
- **Behaviour:** the AI never peeked at anything outside its four slides. The tools only accept those slides.


---

## 2. A neuropathology copilot: chat + slide viewer + our tools

I used the Claude Agent SDK to build a copilot that sits next to the Path-ND Explorer. You ask a
question in plain English. It calls our tools, looks at the slide images itself, and **drives the
viewer** to the spot it's talking about, so you see what it sees.

It has 13 read-only tools:
- cohort tables and stats;
- slide QC;
- marker burden with cohort percentiles;
- hotspot finding;
- zoom down to cellular resolution;
- heat-map and QC overlays;
- "find similar tissue in other brains";
- the new grey/white matter model.

![The copilot](shots/copilot.jpg)
*Asked "is amyloid mostly in grey or white matter on this slide? Show me the densest spot", it measured
grey vs white matter burden (13× higher in grey), found the hotspot, zoomed in, described what it saw,
flagged two spots at the slide edge as possible artefact, and moved the viewer there.*

- **Cost:** about $0.05–0.10 per question with Opus 5.5.
- **Privacy:** no donor or clinical data ever reaches the model. An automated review found and fixed a
  few leaks before I used it, including one report that would have let it guess diagnoses.
- **Security:** a check stops other websites from triggering it. Everything runs on 127.0.0.1.
- **Tests:** 92 automated tests.

The benchmark above showed something useful for its design: a chat tool should present numbers
*with their meaning attached*, not as raw percentages.

## 3. Grey vs white matter, automatically

Pathologists (and the lab's HALO analysis) score tau and amyloid in **grey matter**, the cortex. I
trained a small segmentation model (a U-Net) to colour every slide into grey and white matter, using
the HALO analysis outlines as labels.

![Grey matter: slide, expert outline, model](shots/greymatter.jpg)
*Typical slides, not cherry-picked: each is the median-scoring slide of its region. Green = grey
matter, blue = white matter. Faded areas lie outside the region the experts outlined, so they weren't
scored. The model happily finds grey matter there too.*

| Test | Agreement with expert outline (Dice, 1 = perfect) |
|---|---|
| Unseen donors, all regions | **0.89** (simple colour threshold: 0.71) |
| A brain region it never trained on (frontal / temporal / visual cortex) | **0.90–0.91**, as good as if it had seen it |
| Hippocampus held out | 0.80 (0.84 when seen): different anatomy |
| A *stain* it never trained on | 0.83 (tau→amyloid), **0.68** (amyloid→tau) |

**Takeaways:**
- **Anatomy carries over between cortical regions.** Each new brain region does not need new labels.
- **A new stain does need labels.** Each stain colours tissue differently, so a new bank with H&E or
  LFB will need a few dozen outlined slides.
- **It helps the stain numbers a little.** Measuring burden inside predicted grey matter tightens the
  match with HALO: tau ρ 0.890→0.900, amyloid 0.700→0.718. Both gains are small but statistically real.

## 4. Does the pipeline's stain measure separate Alzheimer's from controls?

A simple sanity check of the training-free stain measurement: Alzheimer's donors (NIA-AA "High",
42 donors) vs low/no pathology (21 donors).

| | Frontal (DLPFC) | Temporal (MTG) | Hippocampal (HIP-MEC) | Visual (V1-V2) |
|---|---|---|---|---|
| Tau (AT8) AUC | **0.95** | **0.97** | 0.87 | 0.89 |
| Amyloid (6E10) AUC | 0.89 | 0.71 | 0.85 | 0.87 |

(AUC: 1 = perfect separation, 0.5 = coin flip.) Tau burden rises steeply with disease level
(median 0.001% → 0.002% → 0.004% → 0.30% of tissue from "none" to "High"). Temporal amyloid separates
least well: plenty of low-AD brains already have lots of plaques there, which fits the biology.

## 5. Is our metadata "AI-ready"? A CDE validator

I turned the MJFF / 10,000 Brains common-data-element (CDE) template from our Drive into a validator.
It checks the 82 fields, required fields, allowed values, date formats, the stain and anatomy vocabularies, and
NIA-AA consistency (e.g. Thal phase vs "A" score). Then I ran SEA-AD's own donor table through it as a test:

- **42% ready** on the required fields. Most gaps are fields SEA-AD simply doesn't share (hemisphere,
  slice orientation, onset age). Two others, autopsy diagnosis and institution, are present as columns but empty.
- **450 problems found, 243 fixable automatically.** All the fixable ones are capitalisation or spacing
  that doesn't match the CDE's allowed values exactly (sex, ADNC level, arteriolosclerosis).
- **One gap in the CDE itself:** 39 cases use the McKeith Lewy-body category "Not identified", which the
  template has no value for. Worth raising with whoever owns the CDE.

The validator outputs an aggregate readiness report that is safe to share, plus row-level issues and a
fixed CSV, which stay local. New banks can run it on their metadata before upload.

## 6. Ready for our own brain banks

- **One command per new bank** (`run_bank.py`): intake checks, QC, overlays and a summary.
- **Tested on one PART slide:** I ran it on the one PART slide (LFB-H&E) we can reach today. It runs, but
  fold detection and the stain measures need tuning for H&E/LFB, as expected.
- **Bucket access:** all five bank buckets still deny access. The exact access request is written up
  and ready to send.
- **Automated checks:** 14 regression tests (intake, QC, CDE validator). A Dockerfile is written but
  not yet built.

## Honest caveats

- Still one public dataset, one site, IHC only.
- **Small samples:** 74 test donors per score. Differences under about 0.15 stages can't be resolved.
- The benchmark's "calibrated proposal" is trained on the same cohort, using other donors only, so it is
  honest but *in-distribution*. On a new bank it would need recalibration.
- The grey-matter labels only cover the cortex SEA-AD analysed.

## What it cost

- **Compute:** one desktop, one graphics card.
- **Benchmark:** about $360 of API calls for the benchmark across 450 AI runs.
- **Copilot:** a few dollars for development and testing.
