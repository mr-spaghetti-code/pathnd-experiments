# What I'd do next: practical takeaways for 10,000 Brains

*7 December 2026. Based on three days of hands-on experiments with the SEA-AD slides. See the two
write-ups for the details.*

Hey all,

I spent the last few days testing what today's AI can actually do with brain-bank slides. This is my
attempt to turn that into practical next steps for us: how we build AI, what we fund, and what we
could run in 2027. It's early evidence from one public dataset (84 donors), so read it as "where the
signal points", not as proof.

---

## The short version

1. **Off-the-shelf AI is already useful,** but no single AI does everything. Image models plus a bit of
   training are best at *how much* tau there is. Frontier AI (Fable) is best at judging *where*
   pathology has spread, and it explains itself in words.
2. **Combining them beats either alone,** but the combination has to be designed. Simply handing a
   frontier AI a bag of measurement tools made it *worse* at tau staging: it over-trusted raw numbers
   and looked less. The best result came from *routing* each question to whoever is best at it: numbers for tau, the AI's eyes for amyloid.
3. **Labelled data is the bottleneck, not cleverness.** Fancier methods and bigger models gave little
   extra on 84 donors. More well-labelled donors, stains and sites will move the needle most.
4. **The plumbing is most of the work, and it's reusable:** intake checks, QC, stain measurement,
   metadata validation and fair benchmarks. One person with an AI coding assistant built a working
   version in a few days.
5. **Experts are the scarce resource.** Their time is best spent calibrating (QC thresholds, review of
   AI disagreements), not labelling from scratch.

---

## What the evidence says, by strength of signal

| Signal | Strength | What I saw |
|---|---|---|
| Training-free stain measurement matches the lab's HALO quantification for tau | **Strong** | ρ = 0.90 over 672 slides; separates AD from controls with AUC 0.87–0.97 per region |
| Frontier AI judges amyloid spread (Thal) very well, with no training | **Strong** | 95% exact on 74 sealed donors; beats every numbers-based method |
| Raw-metric tools make a frontier AI *worse* at Braak | **Strong** | +0.26 stages worse than the same AI without tools (CI +0.14 to +0.38) |
| A calibrated proposal + AI review helps amyloid but hurts tau | Medium | Amyloid spread error 0.26 → 0.07 and plaques 0.74 → 0.61 after AI review; tau 0.39 → 0.51 |
| Image-model probes are the best tau (Braak) scorers | Medium | MAE 0.36–0.44 vs 0.55 for the AI by eye; close to the lab's HALO numbers |
| Grey/white matter segmentation carries over to new cortical regions | Medium | Dice 0.90–0.91 on a region it never saw; the hippocampus is harder (0.80) |
| …but not to a new stain | Medium | 0.68–0.83 across stains; each new stain needs some labels |
| CERAD (plaque density) is limited by the stain, not the AI | Medium | Every method plateaus around 0.45–0.6 error; the 6E10 antibody doesn't show neurites |
| Metadata isn't AI-ready by default | Medium | SEA-AD scores 42% on our own CDE's required fields; the CDE itself has a gap (McKeith) |
| Self-supervised training on our own slides helps anatomy, hurts pathology | Weak | Overnight test, transductive; worth revisiting with more data |

---

## 1. Implications for our AI efforts

**Build a hybrid, on purpose, and route by question.**
- **Reference design:**
  1. A calibrated numbers model scores *how much* pathology there is. Tau staging comes from the numbers.
  2. A frontier AI reviews the slides for *where* it is and *what kind*: amyloid spread, plaque type,
     artefacts.
  3. A neuropathologist reviews the cases where the two disagree.
- **The evidence:**
  - **Tau:** when the AI was given a calibrated tau proposal and allowed to overrule it, it made things
    worse. It moved 32 of 74 donors, almost always downwards, helping 12 and hurting 20.
  - **Amyloid:** it fixed every amyloid-spread call it changed (7 of 7), and improved plaque scores
    (helped 16, hurt 9).
  - **Overall:** routing beats every single model I tried. I chose the routing after seeing these
    results, so the next step is to confirm it on fresh donors.

**Give AI tools that speak pathology, not raw metrics.** A tool that says "AT8 1.3% of tissue,
69th percentile" made the AI under-call. Tools should return *interpretable* outputs: a calibrated
stage distribution, "entorhinal involvement: heavy", "neocortex: absent". This is a cheap design rule
for any agent we build or fund.

**Invest in the plumbing as shared infrastructure.**
- **What exists today** (`foundation/` and `agent/`), working on real slides with tests:
  - intake checks;
  - QC with expert sign-off;
  - training-free stain quantification;
  - grey/white matter segmentation;
  - ROI picking for spatial omics;
  - a CDE validator;
  - a BDSA export;
  - an agent copilot.
- **Use it to make the Via SOW concrete:** hand it over as a reference implementation and requirements
  sharpener.

**Plan for per-stain and per-site calibration from day one.**
- **What breaks on a new stain:** segmentation and stain measures need labels or recalibration. The
  one PART LFB-H&E slide I could test confirmed it.
- **What to budget per bank:** a small expert calibration set, e.g. 20–30 slides with outlines and QC
  sign-off.

**Keep benchmarks honest by default.** Every number above uses:
- donor-level splits;
- a sealed test set fixed before any run;
- simple baselines (majority class, numbers-only);
- paired confidence intervals.

This is what caught the "tools make it worse" result. Without the plain arm it would have looked like
a win. We should require the same of anyone we fund.

---

## 2. Implications for grants and RFPs we put out

**Fund the bottleneck: labelled, harmonised data.**
- Multi-site, multi-stain slide sets with **donor-level** neuropath scores, in our CDE format.
- **Region-level annotations,** e.g. grey matter, key subfields, plaque type (neuritic vs diffuse).
  This is the cheapest high-value label, because it unlocks segmentation and better staging.
- **H&E and LFB coverage,** since many banks won't have IHC for every marker.

**Fund the combination, not just bigger models.** Proposals that pair:
- quantitative models with frontier-AI review and human adjudication;
- with measured, honest comparisons against each part alone.

**Bake in evaluation requirements.** Every AI grant should ask for:
- donor-level splits;
- a held-out test set we control;
- simple baselines;
- confidence intervals;
- cost per slide;
- failure analysis (where and why it's wrong).

We can provide the test set and scoring code.

**Small, fast grants for tools.** Examples:
- an artefact detector validated by experts;
- a neuritic-plaque classifier;
- stain normalisation across sites;
- CDE converters for each bank's metadata format.

These are weeks of work each, and they compound.

---

## 3. Opportunities for 2027

### Hackathon and challenge ideas

Each one has data we can share (SEA-AD is public), a clear metric and a baseline to beat today.

| Challenge | Task | Baseline to beat |
|---|---|---|
| **Stage from four slides** | Predict Braak / CERAD / Thal from 4 regions per donor | Braak MAE 0.36–0.44, CERAD 0.45–0.6, Thal-lite 0.05 |
| **Tools that help, not hurt** | Design an agent toolset that makes a frontier AI *better* than viewer-only | Viewer-only Fable: Braak 0.55 |
| **Grey matter on a new stain** | Segment grey/white matter on a stain unseen in training | 0.68 (amyloid→tau) |
| **Artefact hunter** | Detect folds, tears, pen and blur, scored against expert sign-off | Our proposed rules (27 fails, 165 outliers) |
| **CDE in a day** | Convert a messy bank export into our CDE with the fewest manual fixes | SEA-AD: 42% ready, 243 auto-fixable |
| **Neuritic vs diffuse** | Classify plaque type from IHC patches | None yet; needs a small expert-labelled set |

**Format:** a public leaderboard with a hidden test set that we hold. Prizes could include compute or
collaborations. This is a cheap way to tap outside ML talent on our questions.

### Other opportunities
- **Expert calibration sessions.** Two hours of a neuropathologist's time in the review apps would:
  - set the QC thresholds;
  - tell us which AI "mistakes" are really ambiguous cases.

  Good material for a methods paper.
- **A 10,000 Brains benchmark** for AI-ready neuropathology. Versioned and multi-site once the banks
  come online. Labs and companies would want to cite it, and others could build on it.
- **Copilot for bank staff:** a chat assistant over the QC'd cohort ("show me slides that fail focus",
  "where is tau densest here?") for curators and visiting researchers.
- **Spatial-omics site selection:** the ROI picker proposes Visium-sized squares with the most
  pathology and the fewest artefacts. It could support any spatial-omics grants we run.

---

## 4. A pragmatic 90-day plan

| When | What | Needs |
|---|---|---|
| Weeks 1–2 | Get read access to the 5 bank buckets; run intake + QC on 20 slides per bank | Bucket owners grant access (request written) |
| Weeks 2–4 | Two-hour expert session: QC sign-off + AI-disagreement review | One neuropathologist |
| Weeks 3–6 | Validate the CDE with 2 banks; fix the McKeith gap in the template | CDE owner, bank data managers |
| Weeks 4–8 | Calibration set for H&E/LFB: 20–30 slides per stain with grey matter outlined | Annotator time |
| Weeks 6–10 | Hybrid staging pipeline on bank #1 (numbers + AI review + human adjudication) | Compute already in hand |
| Weeks 8–12 | Draft the 2027 challenge (data, metric, hidden test set) and the grant evaluation checklist | Program team |

---

## What would change my mind

- **Results don't hold across sites:** if the results don't replicate on our banks' slides (other
  scanners, H&E/LFB), the specific numbers are SEA-AD-specific. The *approach* (hybrid, honest
  benchmarks, calibration sets) should still hold.
- **Experts disagree with the "official" scores:** if neuropathologists disagree a lot with the
  official scores on the hard cases, label noise caps every method, and we should fund consensus
  scoring before fancier models.

## What it cost

- **Hardware:** one desktop with one graphics card; no cloud bills.
- **AI services:** about $360 of API calls for the benchmarks.
- **Time:** a long weekend of one person steering an AI coding assistant.
