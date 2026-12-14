# I spent a weekend poking at our brain slides with AI. Here's what I found.

*5–7 December 2026 (updated 7 December, late)*

Hey all,

This weekend I jumped into the Path-ND data for the first time. I'm new to neuropathology, so I came
in with a pile of beginner questions. Mostly: **how much can today's best AI do with our slides
straight out of the box, with no custom training?** And how far can one person get in a weekend
with an AI coding assistant (Claude Code) doing most of the typing?

I used the public SEA-AD dataset from the Allen Institute: 84 brain donors, 4 brain regions each,
and 2 stains. One stain shows **tau** (tangles, the AT8 marker), the other shows **amyloid**
(plaques, the 6E10 marker). Each donor already has expert Alzheimer's scores. That's **672 whole
slides, about 770 GB**. Everything ran on one desktop with one graphics card. No cloud, nothing
bought, and no patient-identifying data used.

Three questions, three mini-projects.

## Update: round two (7 December)

I kept going. The short version (details in *Part 2* and *What I'd do next*):

- **Bolting tools onto the AI made it worse.**
  - **The test:** I gave Fable our own specialist tools: stain measurements, hotspots and
    grey-matter maps.
  - **The result:** it got *worse* at tau staging, +0.26 stages on 74 sealed donors. It over-trusted
    raw numbers and looked less.
  - **The lesson:** tools need to speak pathology, not percentages.
- **What actually works is routing.**
  - **Tau:** comes from calibrated numbers (error ~0.4, as good as the lab's HALO-based model).
  - **Amyloid spread:** comes from the AI looking at the slides (95% exact). When I let it review
    the numbers' amyloid calls, it fixed every one it changed. When I let it review tau, it made
    things worse.
- **Grey vs white matter, automatically.** About 90% agreement with expert outlines. It carries
  over to brain regions it never saw, but a new stain needs a few labelled slides.
- **An AI copilot** sits next to the Explorer. You ask questions in plain English; it uses our tools,
  looks at the slides and moves the viewer to what it's talking about. About $0.05–0.10 a question.
- **A metadata check against our own CDE:** SEA-AD is 42% "AI-ready" on the required fields, and
  the template itself has one gap (McKeith "Not identified").
- **The pipeline is ready for our banks** as soon as bucket access comes through.
- **A sealed industry benchmark:** Artificial Analysis is interested in running one, pitting the
  foundation labs against each other. A one-page sketch of what it could look like is in
  *Benchmark brief*.

---

## Q1. Can a frontier AI read the slides like a pathologist?

I built a slide viewer that the AI (Fable 5.2) can drive. It looks at an overview, decides where
to zoom, and then gives the standard Alzheimer's scores. I kept the test honest:

- the AI never saw the answers;
- I set aside 74 donors before I started;
- I had it re-read 20 donors without telling it, to check consistency;
- I compared it with simple baselines.

| Score | How it did |
|---|---|
| **Amyloid spread** (has it reached the memory areas?) | **95% right.** Beats every other method I tried. |
| **CERAD** (how many plaques) | Borderline better than a sensible guess. It tells "none" from "some" but not "some" from "many". |
| **Braak** (how far tau has spread) | Not better than guessing. It ranks donors in the right order but scores them about half a stage low. |
| **Consistency** | Same answer on a re-read 88% of the time, never more than one step off. |

**My take:** with zero training it already gets the big picture, and its mistakes are consistent,
which usually means fixable. It isn't ready for fine grading.

## Q2. Which public image models "understand" brain tissue?

These are models that turn an image patch into a list of numbers, which simple statistics can
then learn from. I compared 5 of them (plus 2 more overnight), and also two deliberately dumb baselines: colour only, and
random numbers.

- **Tau stage (Braak):** a pathology model plus a few minutes of training gets within **0.43 stages**
  on average. Guessing is off by 0.86, and the frontier AI by 0.62. That makes it the best
  tau scorer I found.
- **Amyloid:** no better than measuring colour. Amyloid amount is basically "how much brown
  stain", and colour captures that.
- **Which cortical layer is this patch from?** Harder: 65% right vs 20% by chance (69% with more context, see below).
- Fancier pooling and more tiles per slide didn't help. With 84 donors, the bottleneck is labelled
  data, not cleverness.

**Overnight extras.** While I slept, the graphics card tried three more things:

- **Letting the models see more context around each patch** (a wider field of view) helped
  everywhere it should. "Which layer is this patch from?" went up to **69%**, and the amyloid
  measures got noticeably closer to HALO, especially for dense-core plaques.
  It made no difference on tau.
- **Training my own brain-specific model** for about 5 hours, with no labels, just letting it
  learn from our tiles. It got better at anatomy (region and layer) but *worse* at measuring
  pathology. It learned what brain looks like, not what disease looks like. Also, it trained on
  the same slides it was tested on, so the gains are flattering.
- **Two more public models (Kaiko, Lunit):** no better than the ones I already had.

So the cheap win is to give the existing models more context.

## Q3. How much of our "AI-ready pipeline" can one person build in a weekend?

This is the one I'm most excited about. Our *AI-Ready Path-ND Pipeline* doc and the Via SOW lay
out a multi-month foundation layer. I wanted to see how much of it I could stand up on real slides,
so we'd have something concrete to react to. It's meant as a sketch to sharpen the requirements
and speed up the neuropathologist calibration sessions. It isn't a replacement for the Via work.

I built a local web app, the **Path-ND Explorer**, on top of a pipeline that processes all 672 slides:

- **Intake check.** Every slide gets opened, its size, magnification and scan resolution read
  and checked. All 672 passed (769 GB).
- **Automatic QC.** For every slide it finds the tissue and flags folds, tears/holes, pen marks
  and blurry areas. It also proposes a threshold for each problem and shows which slides would fail.
  With my proposed thresholds, **27 slides fail a rule** (mostly tears), **165 are just unusual**
  compared with the rest, and **480 are clean**. At first it flagged 52 slides for "pen ink"; those
  were scanner edge stripes, so I fixed the rule and it's down to 3.
- **Stain quantification without training.** It separates each stain's colours and measures how much tissue is
  positive, on a 64 µm grid for the whole slide. I checked it against the lab's commercial HALO
  numbers:
    - **tau (AT8): ρ = 0.90**, as good as the trained models;
    - **amyloid (6E10): ρ = 0.70**, decent but behind the trained models (0.77–0.85);
    - the secondary markers (Iba1 microglia, pTDP-43) are weak or unresolved: ρ 0.42 and 0.31.
- **Stain normalisation.** Batch-to-batch colour drift is measured and corrected toward a
  cohort reference, with before/after contact sheets.
- **Spatial-omics ROI picker.** For each slide it proposes the three best 6.5 mm squares (the size
  of a Visium capture area): lots of pathology, mostly tissue, no artefacts. That's 1,965 ROIs.
- **"Find similar tissue".** Click anywhere on a slide and it shows the most similar patches from
  *other* donors. On a quick benchmark, the top 10 matches come from the same brain region 55% of
  the time, against 25% at random.
- **Export to BDSA/Digital Slide Archive.** All the QC marks, stain heatmaps and ROIs are written
  as standard annotation files, so they could be loaded straight onto the slides there.
- **Everything is browsable.** There's a cohort table with thumbnails and filters, and a
  slide viewer with switchable overlays. Each slide has a QC sign-off form, so an expert can mark
  pass/fail and calibrate the thresholds.

Every result above comes with a report page in the app: the calibration plots, the HALO
validation, the search benchmark and the normalisation sheets.

I also built a small **expert review app**. It shows a neuropathologist each case where the AI
disagreed with the official score. They score the slides blind first, and only then see the AI's
reasoning, the spots it zoomed into, and the official answer. Then they mark who was right and
why. That turns the AI's mistakes into training signal and tells us whether some "mistakes" are
really ambiguous cases.

![Explorer: a tau slide with the AT8 heat-map and the three proposed spatial-omics ROIs](brief/shots/explorer_at8.jpg)
*A tau slide in the Explorer. Red is AT8-positive tissue; the orange boxes are the proposed spatial-omics ROIs.*

![Explorer: an amyloid slide](brief/shots/explorer_amyloid.jpg)
*An amyloid slide (6E10) from the middle temporal gyrus, one of the heaviest in the cohort.*

![Find similar tissue](brief/shots/explorer_search.jpg)
*"Find similar": click a spot and get the closest-looking patches from other donors.*

![Cohort table](brief/shots/explorer_cohort.jpg)
*The cohort table: all 672 slides with QC flags and stain burden, sortable and filterable.*

![Expert review app](brief/shots/review_app.jpg)
*The expert review app: one case, four slides (one per brain region). The reviewer scores them blind first, then sees the AI's reasoning.*

---

## What surprised me

1. **Out-of-the-box AI is a real starting point.** No custom models, and I still got usable tau
   staging, amyloid detection, tissue search and QC.
2. **The two kinds of AI are good at different things.** Image models plus a bit of training win
   on tau. The frontier AI, with no training, wins on where amyloid has spread, and it explains
   itself in words. A combination is probably the way to go.
3. **Simple and transparent often matches fancy.** For "how much stain is there", measuring colour
   matches the lab's commercial HALO analysis about as well as the big models.
4. **The plumbing is the work**: making slides viewable, aligning labels, designing fair tests,
   QC. All of that is reusable for 10,000 Brains.
5. **The speed is real.** Most of this was built over one weekend with an AI assistant writing the
   code while I steered.

## What I'd do next

- **Get a neuropathologist into the two review tools** for a couple of hours: the QC sign-off and
  the AI-disagreement review. That's the fastest way to calibrate thresholds and learn where the
  AI is wrong vs where the labels are ambiguous.
- **Point the pipeline at our own brain banks** (Mount Sinai, UCL, Newcastle) once we have bucket
  access. Cross-site variation and H&E are the big untested pieces.
- **Combine the approaches:** an image model scores tau, the frontier AI judges amyloid spread and
  takes a second look at uncertain cases.
- **Hand this to Via as a reference.** The calibration sheets, the QC sign-off flow and the BDSA
  export format could save weeks of discovery.
- **Literature search from a slide region** (our third proposal) is next. It needs access to a
  gated model (CONCH) and a paper corpus.

## Honest caveats

- One public dataset, one site, IHC stains only (no H&E). Small numbers (84 donors), so treat
  everything as early and directional, not clinical-grade.
- All QC thresholds are proposals until an expert signs them off.
- Several model results are close enough that the ranking could flip with more data.

## What it took

One desktop with one graphics card (RTX 4090), no cloud bills, and a weekend: Saturday to
early Monday morning, with the graphics card working overnight. Everything runs locally and the
two apps can be opened in a browser. Happy to demo.
