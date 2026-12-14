# Frontier models and neuropathology: research notes (2026-12-05)

Three web-research passes plus one small blind test. Sources are linked inline. Nearly all 2025–2026 papers here are preprints, and most benchmark numbers come from model developers, not independent groups.

## 1. Frontier vision-language models (VLMs) on pathology

**General picture:**
- Frontier models recognise stain and tissue reasonably well, are mediocre at specific diagnosis, and are poor at finding evidence on a gigapixel slide.
- Benchmark scores overstate their visual skill:
  - Gemini-3-Pro averages 53.5% across 5 pathology VQA benchmarks **with no image at all** (PathBind, [arXiv 2607.21065](https://arxiv.org/abs/2607.21065)).
  - SlideChat scores 74.8% with the slide and 74.4% without it ([2610.26805](https://arxiv.org/abs/2610.26805)).

**Agentic whole-slide systems:**
- GIANT ([2511.19652](https://arxiv.org/html/2511.19652)) has GPT-5 pan and zoom over slides with no training:
  - 57–62.5% on questions written by pathologists, vs TITAN 43.8%;
  - but 32.3% vs TITAN 88.8% on 30-way TCGA diagnosis;
  - text-only GPT-5 already scores 45.3%.
- SlideSeek ([2506.20964](https://arxiv.org/html/2506.20964v1)) combines an o1 supervisor, GPT-4o explorers and PathChat+: 80% primary diagnosis on 150 slides.
- EviPathBench ([2607.19261](https://arxiv.org/abs/2607.19261)):
  - localising diagnostic regions: IoU < 0.09, worse than a "pick the centre" heuristic;
  - autonomous hit rate falls from 0.52 at low magnification to 0.02 at high magnification.

**Neuropathology:**
- Only one image study exists: Ono, Dickson, Koga 2024 (*Neuropathol Appl Neurobiol*). GPT-4V on tau lesions scored 40% zero-shot and 90% with 20 examples, matching a YOLOv8 detector. Text context biased its diagnoses.
- **Nothing published on any LLM doing Braak / Thal / CERAD staging, amyloid or tau burden, or brain region from histology.**

**Claude:**
- Claude 3.5 Sonnet trails Gemini 2.0 Flash and GPT-4o on most of PathChat+'s benchmarks.
- A July 2026 preprint on Claude Fable 5 ([2607.10849](https://arxiv.org/abs/2607.10849)) reports a **41.5% refusal rate on PathVQA**. Refusal is a real risk to measure.
- Nothing published on Fable 5.2 or Opus 5.5.

**Recommended controls**, from the papers above:
- a no-image baseline
- option rotation and paraphrase sets
- random-crop vs chosen-crop navigation
- confidence calibration (AUROC of stated confidence)
- a linear-probe-on-embeddings anchor: zero-shot prompting matched a linear probe on the same encoder in [2610.26805](https://arxiv.org/abs/2610.26805)

## 2. Pathology foundation models

**All fit a 4090:**
- Every candidate tile encoder fits on the 4090 for inference; the largest are about 1.1B parameters.
- On oncology H&E benchmarks the leaders, UNI2-h, Virchow2, H-optimus-1 and GenBio-PathFM, are close together.
- OpenMidnight 1.1 is Apache-2.0 and near the top.
- DINOv3-L clearly trails the pathology models.

**On neuro IHC** (Vizcarra et al. 2026, [PMC13648454](https://pmc.ncbi.nlm.nih.gov/articles/PMC13648454)), frozen models with linear probes **lose** to a ResNet-50 fine-tuned end to end on Tang amyloid and Emory tau tiles:

| | Amyloid macro-F1 | Tau macro-F1 |
|---|---|---|
| Fine-tuned ResNet-50 | 0.76 | 0.76 |
| Best frozen foundation model | ≤ 0.60 | ≤ 0.58 |

- This matches the BioKind students' finding on thumbnails.
- Lesion-level tasks need fine-tuning or adapters. ViTamyloid uses UNI2-h with an adapter and reaches AUROC around 0.99 on plaque types.

**NeuroFM** (Mount Sinai, [2512.05993](https://arxiv.org/html/2512.05993); weights `MountSinaiCompPath/neuroFM_HE20x`, CC-BY-NC-SA):
- Trained on 585k slides, 80% neuropathology, H&E and LFB-H&E.
- Mean rank 2.03 vs Prov-GigaPath 2.27 and UNI2 2.29 across 59 tasks: 12 significant wins, 25 ties, 22 losses.
- AD staging AUCs are only about 0.63–0.76; on Braak it slightly loses to UNI2.
- No SEA-AD tasks.

**SEA-AD itself:**
- SEA-AD quantified its pathology with HALO software, not deep learning. Those tables are ready-made measurement targets.
- Its spatial data is a 140-gene MERFISH panel on MTG.
- Histology-to-gene-expression models (HEST-1k) are H&E and cancer-trained; there is no human-brain result.

## 3. Gemma models

**EmbeddingGemma:**
- Text-only, 308M parameters, Matryoshka 768→128 dimensions, Gemma terms.
- Transferable ideas:
  - distil a large encoder into a small one by embedding matching;
  - Matryoshka heads, so tile indexes fit in RAM;
  - a "spread-out" regulariser, so embeddings survive int4/int8 quantisation;
  - "model souping" across data mixtures.

**CellGemma** (Google DeepMind, 1 Dec 2026, `google/cellgemma-e4b`, **Apache-2.0**):
- Built on Gemma 4 E4B, about 8B parameters including embeddings; fits on the 4090 for inference.
- Text only. It reads "cell sentences" (top-1,000 ranked genes) plus a perturbation (drug or knockdown) and predicts expression change.
- Mostly self-reported gains; an independent Nature Methods 2025 paper found linear baselines hard to beat on perturbation tasks.
- It doesn't apply directly to observational SEA-AD data. What transfers is the idea of **representing biology as tokens an LLM can read**.

**Other Gemma health models:**
- MedGemma 1.5 / 2 and Path Foundation are oncology-focused H&E, under the restrictive HAI-DEF terms.
- C2S-Scale (Yale/Google, CC-BY-4.0) is the earlier cell-sentence model.

## 4. Blind test: Opus 5.5 on 18 SEA-AD thumbnails

- **Setup:** files under random IDs; answers written down before opening the key (`data/probe_v0/`).

| | Opus 5.5 | Chance | Students' out-of-fold model |
|---|---|---|---|
| Stain | 7/18 (5/5 LFB+H&E easy; 2/13 IHC) | about 3/18 | — |
| Region | 7/18 | about 4.5/18 | 18/18 |

- **Caveats:** tiny n, a different model from Fable 5.2, and 768 px images with no cellular detail. This agrees with the literature: thumbnails starve VLMs, so any serious test must let the model zoom.

## 5. Facts checked after the research (2026-12-05)

**Stain codes**, decoded from SEA-AD's public HALO tables:

| Code | What it is |
|---|---|
| `AT` | Duplex: AT8 tau + pTDP-43 |
| `I6` | Duplex: Iba1 (microglia) + 6E10 (amyloid-β) |
| `LFB` | H&E-LFB; the table reports hematoxylin nuclei |
| `NEUN` | Neurons |
| `GFAP` | Astrocytes |
| `ASYN` | α-synuclein |

**Public per-donor measurements** (`full-tabular-data/`, 2025-09-22): all 84 donors, broken down as follows.

| Region | Breakdown |
|---|---|
| DLPFC, MTG | Grey matter + Layer1 / 2 / 3 / 4 / 5-6 |
| Hip-MEC | CA1–CA4, DG, EC, Sub, TEC, left and right |
| V1-V2 | Grey matter |

Measures include % AT8 area and AT8+ cell counts; 6E10 plaque area by dense-core / diffuse / fibrillar; Iba1 activation; GFAP; NeuN counts; nucleus morphology.

**Donor stage labels** (n = 84):

| Label | Distribution |
|---|---|
| Braak | 0:2, II:4, III:6, IV:23, V:34, VI:15 (skewed high) |
| Thal | 0:9, 1:5, 2:7, 3:12, 4:30, 5:21 |
| CERAD | 0:16, 1:12, 2:26, 3:30 |
| ADNC | none 9, low 12, intermediate 21, high 42 |
| Cognition | 42 / 42 |

**The slides carry the stage signal.** Spearman rank correlation between HALO measures and expert stages, in these exact sections:

| Region | % AT8 vs Braak | % 6E10 vs Thal |
|---|---|---|
| DLPFC | 0.65–0.67 | 0.77–0.81 |
| Hip-MEC | 0.65 | 0.64 |
| MTG | 0.80–0.81 | 0.75–0.81 |
| V1 | 0.76 | 0.77 |

**Zoom pyramids:** each slide has a DeepZoom (`.dzi`) pyramid over HTTP. One AT slide is 12,450 × 10,775 px, 512-px JPEG tiles. An agent's pan and zoom tool can run on these without downloading the 1.2 GB `.svs` files. They are downsampled relative to the scan, so cellular-level questions need the `.svs`.

## 6. Recommendation: NeuroStage

**Question:** can frontier agents and foundation models stage Alzheimer's from slides the way a neuropathologist does?

This is not one of the ten original projects. It merges Project 2 (embeddings → pathology) and Project 3 (foundation-model benchmark), and adds a new frontier-agent arm.

**Why it fits:**
- **The stage rules read across regions.** Braak and Thal staging judge how far tau and amyloid have spread *across regions*. SEA-AD sampled entorhinal / hippocampus (early), MTG (middle) and V1 (late), with tau (`AT`) and amyloid (`I6`) slides on every donor. *Whether SEA-AD's experts staged from these same sections or from separate diagnostic blocks is not yet checked;* look it up in the SEA-AD methods before claiming the agent sees what the neuropathologist saw.
- **The labels are graded by experts:** 84 donors with Braak, Thal, CERAD and ADNC. Because they are skewed, the main metrics are ordinal agreement (quadratic-weighted κ, Spearman) and the hard IV / V / VI split, not raw accuracy.
- **Ready-made references:**
  - HALO measurements per region and layer: a linear model on them is a strong non-deep-learning reference line;
  - hippocampal subfield and cortical layer masks, for tile-level checks.
- **It is new:** one search pass found no study of any LLM doing Braak / Thal / CERAD staging from slides.

**Arms:**

**A. Frontier agent arm.** Fable 5.2 (also Opus 5.5; optionally GPT and Gemini).
- **Tools:** a pan and zoom tool over the slides, and the NIA-AA staging protocol as text.
- **Agents:** one navigator agent per slide reports lesion findings per region. An aggregator applies the staging rules and gives a stage with calibrated confidence.
- **Graded micro-tasks** to find where it fails: stain, region, layer, lesion type (tangle vs plaque vs microglia), positive or negative tile.
- **Controls:**
  - no-image baseline
  - random-crop vs chosen-crop navigation
  - option rotation and paraphrases
  - refusal rate
  - AUROC of the model's stated confidence

**B. Embedding arm** (all on the local 4090).
- **Frozen tile encoders + attention pooling (ABMIL):** UNI2-h, Virchow2, H-optimus-1, Prov-GigaPath, OpenMidnight, NeuroFM, CONCH v1.5, DINOv3 baseline.
- **Plus fine-tuned / adapter variants,** because frozen probes lose on neuro IHC (Vizcarra 2026).
- **Targets:** donor stage, and HALO measures as continuous tile- and region-level targets.

**C. Head to head.** On the same sealed donors: agent vs embedding models vs HALO regression vs the students' thumbnail model. Where does each one fail, and do they fail on the same donors?

**D. Stretch arm, single-cell link** (the CellGemma "biology as tokens" idea). Write each donor's SEA-AD single-nucleus cell-type composition as text or cell sentences. Test whether histology embeddings predict it, e.g. loss of vulnerable neurons. Donor-level only (n ≤ 84); exploratory.

**Rules:**
- **Blinding:** random slide IDs; no label or macro images; no web access for the staging agent. Donor IDs are in public filenames and SEA-AD donor metadata is public, so without this the test measures lookup.
- **Dev / sealed split:** fix about 10 dev donors (stratified by Braak) for building prompts and tools; seal the other ~74 and score them once.
- Donor-level splits everywhere, with donor-bootstrap CIs.

**Pilot (about 1–2 days):**
- 5 dev donors × AT and I6 slides × 4 regions.
- Run Fable 5.2 navigation through Claude Code subagents (no API key needed; harness prompts make this a pilot, not the benchmark).
- Measure refusal rate, views per slide, time and cost, and whether lesion calls are plausible.
- Also extract one foundation model's embeddings for the same slides, to check the plumbing.

**Compute estimates:**
- **Download:** AT + I6 slides for all donors is 84 × 4 × 2 = 672 slides, about 0.8 TB. Disk has 1.5 TB free.
- **Embeddings:** about 1–2 days on the 4090 for 6–8 encoders.
- **Fine-tuning / adapters:** hours per model.
- **Frontier arm:** cost depends on views per slide. Measure it in the pilot before committing.
