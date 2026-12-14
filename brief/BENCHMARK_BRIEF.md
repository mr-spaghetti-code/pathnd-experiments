# A sealed neuropathology benchmark for frontier AI: a sketch

*7 December 2026. A starting point for a conversation between 10,000 Brains and Artificial Analysis.*

## The idea in one paragraph

Frontier labs now ship models that see images and use tools, but nobody measures whether they can do
**real expert work on whole-slide pathology**. Can they look through a brain donor's slides, the way a
neuropathologist does, and reach the right diagnosis? I propose a **sealed, independently run
benchmark**: 10,000 Brains supplies slides and expert labels that have never been public, and
Artificial Analysis runs a standard harness against every lab's models and publishes a leaderboard.
Labs never see the test data or the labels. This weekend I built and ran a working prototype on public
data, so the mechanics are proven, not hypothetical.

---

## Why this would be valuable

- **For the field:** it's the first apples-to-apples measure of AI on a high-stakes expert visual task.
  Whole-slide images are gigapixel-scale, so a model has to *navigate*, not just look at one picture.
- **For labs:** a hard, uncontaminated eval in a domain they can't easily scrape, with a clear real-world use.
- **For 10,000 Brains:** we learn which models are worth building on, and it raises the profile of our
  data and standards.
- **It tests things other evals don't:**
  - long-horizon visual search over huge images;
  - calibrated uncertainty;
  - integrating evidence across several slides;
  - and, as it turns out, **whether a model uses specialist tools well or gets misled by them.**

## What I've already learned from a prototype (SEA-AD, public data)

I built the harness and ran 450 AI runs (plus ~200 earlier) on 84 public donors (4 brain regions × 2 stains each).

| Finding | Why it matters for a benchmark |
|---|---|
| The harness works: a blinded slide-viewer API, a view budget, a structured submission tool | 450 runs, **0 failed submissions** (once memory limits were set right), all on the requested model |
| It's cheap: **~$0.80 and ~1 minute per case** for a frontier model | A 400-case eval is roughly $300–400 per model |
| It discriminates | It detected a 0.26-stage difference between two setups of the *same* model (95% CI 0.14–0.38) on 74 donors |
| The tasks aren't saturated | The frontier model is excellent on one score (95% exact), mediocre on another, about guessing level on a third |
| Tool use is a real axis | The same model got **worse** with a measurement toolset (it over-trusted raw numbers) |
| Simple baselines are strong | A stain-measurement model with no AI matched or beat the frontier model on tau staging. Every leaderboard needs these baselines in it |

---

## Proposed design

### Tasks (tracks)

1. **Donor staging (headline track).**
   - **Input:** 4–6 whole slides from one donor (several brain regions, one or more stains).
   - **Process:** the model navigates through a standard viewer API (overview, zoom, contrast) under a view budget.
   - **Output:** a probability distribution over standard scores: Braak (tau), Thal/CERAD (amyloid),
     and later Lewy body, LATE-NC and others.
2. **Staging with tools.** The same cases, plus a fixed toolkit of specialist measurements
   (stain burden, hotspots, grey/white matter maps). The question: *does the model get better or worse
   with tools?* Reported as the difference from track 1.
3. **Region questions (high volume, cheap).** Single fields of view with expert answers:
   - what structure or layer this is;
   - tangle vs thread vs plaque, neuritic vs diffuse;
   - real pathology vs artefact.

   Multiple choice plus short free text.
4. **Slide QC.** Find and localise folds, tears, pen, blur and stain failures, scored against expert
   sign-off. Unglamorous but operationally valuable.
5. **Grounding (later).** Do the regions the model says it relied on match expert-marked evidence?

### Data
- **Sealed test set: never public.** Slides and labels from 10,000 Brains partner banks, from multiple
  sites, scanners and stains (IHC first, then H&E and LFB).
  - **Size:** ~200–300 donors per track. At 74 donors I could only resolve differences of about 0.15–0.2 stages.
  - **Refresh:** a new set yearly, to prevent overfitting.
- **Public practice set:** SEA-AD (already public), with the same harness and code, so labs can
  debug without touching the sealed data.
- **Labels:**
  - standard NIA-AA / CERAD / Braak scores from each bank;
  - a **re-scored subset by an expert panel**, which estimates the *human ceiling* and flags ambiguous cases.

  Without that ceiling, "95% right" is meaningless.

### Harness and rules
- **Standard tools:** a standard MCP-style tool server.
  - Every model gets the same viewer, rendering, view budget and output schema.
  - It ends with a validated submission.
  - Runs with no submission count as failures.
- **Blinding:**
  - slide IDs are random;
  - no label or macro images and no scanner metadata;
  - no internet.
- **Data handling:**
  - slides are sent only to model endpoints under **zero data retention**;
  - the cases themselves are kept private;
  - the test set is retired if a lab breaches.
- **Reporting:** labs and the public see aggregate scores only. No per-case images or labels go back out.

### Metrics
- **Headline:** mean absolute error in stages, with exact and within-one accuracy.
- **Calibration:** log loss and the probability assigned to the truth. This matters for clinical use.
- **Statistics:** paired comparisons with donor-bootstrap confidence intervals. Statistical ties are
  shown as ties.
- **Practical:** cost per case, time per case, views used, failure rate.
- **Fixed baselines on every chart:** majority class; stain measurement without AI; pathology image
  models with a simple trained probe; the expert-panel ceiling.

---

## Who does what

| | 10,000 Brains | Artificial Analysis |
|---|---|---|
| Data | Slides, labels, consent and governance checks, expert panel | Never holds data beyond the eval run (to be agreed) |
| Harness | Open-source reference implementation (exists today) | Hardened, hosted runner; API relationships with labs |
| Results | Scientific interpretation, methods paper | Leaderboard, publication cadence, lab communications |

## Open questions to settle early

1. **Consent and DUAs:** do partner banks' consent and data-use terms allow slides to be sent to
   commercial model APIs for evaluation, even under zero retention? This is the gating question.
2. **Payment and cost:** who pays for inference (~$300–400 per model per full run at today's
   prices), and do labs get pre-release access?
3. **Scope of v1:** IHC staging only, or include H&E from day one?
4. **Human ceiling:** how many expert re-scores do we need, and from whom?
5. **Naming and ownership:** co-branded? Under what licence is the harness released?

## A possible timeline

| When | Milestone |
|---|---|
| Q1 2027 | Agree scope and governance; publish the public practice set and the harness on SEA-AD |
| Q2 2027 | Assemble sealed v1 from 2–3 banks (~200 donors, IHC); expert-panel re-scoring of a subset |
| Q3 2027 | First sealed run across major labs; leaderboard launch |
| 2028 | v2: H&E/LFB, more diseases (Lewy body, LATE), the grounding track, a refreshed test set |
