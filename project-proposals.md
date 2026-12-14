# Ten agent-friendly projects on Path-ND brain-bank data

*Prepared 2026-12-05 from the Google Drive folder "Technical projects", the `path-nd-x-biokind` Workbench bucket and public model and data listings. Every claim taken from Drive cites its document. Where something could not be checked, this document says so.*

---

## 0. What this is built on

### 0.1 What was read

**Read in full myself:**
- `AI Ready Data Pipeline/`:
  - AI-Ready Path-ND Neuropathology Pipeline
  - Foundation-Layer
  - Anatomical-Localization
  - Layer-Tau-Quantification
  - Visual-Literature-Discovery
  - Via × 10K Brains SOW Draft
- `Via-Docs/`:
  - 2026-07-31 Board Update
  - 2026-07-22 via-qc-pipeline-flat.pdf
  - 2026-08-12 Via-PathND-Consortium.pdf
- `BioKind/`:
  - Brain_Region_Classification_BioKind.pptx
  - BioKind / 10,000 Brains Proposal Projects
  - Brain Region ML
  - Brain Bank landscaping

**Read by two helper agents, with summaries checked:**
- The rest of the folder (about 35 files): Technical Roadmap, Project ideas, Ryan / Mukta Tech Sync, Path-ND Benchmarking Framework, QA-Bench, Jan 14 Consortium Presentation, Moonshot Ideation, Pathology-First Subtyping, Workshop 2027, CDE 1.0 changes, Google.org / Nvidia / IDM proposals, Nov 5 Program Update, Uber Vision, Provenance docs, Digipath docs and CDE spreadsheets, and the CRISPRai papers.
- I checked every quotation from them below against the source text.

**Gaps:**
- `2026-07-29-ViaX10kBrains_TileLevelQC_5.pdf` was opened but has no extractable text (image-only pages). It is unread.
- The "Ryan / Mukta Tech Sync" notes run about 3,700 lines. Sep–Dec 2026 was read in full; earlier months were read in selected sections and keyword-searched.
- The CRISPRai PDFs: abstracts only. The GP2, BDSA and DigiPath CDE spreadsheets: skimmed for field categories.
- There is no subfolder literally named `Brain_Region_Classification_BioKind`. That is the title of the students' deck, which sits in the `BioKind/` subfolder.

### 0.2 What the data actually is (checked in the bucket, not just from docs)

**The SEA-AD package** (`gs://path-nd-dev-x-biokind-…/data/people/ryan/sea-ad-embeddings/`, README read):

- **Layout:** 2,016 slides = **84 donors × 4 regions × 6 stains**, perfectly balanced, 24 slides per donor. The donors split into 69 ACT and 15 ADRC. All come from one site (SEA-AD).
- **Regions:**
  - DLPFC (dorsolateral prefrontal cortex)
  - HIP-MEC (hippocampus with medial entorhinal cortex)
  - MTG (middle temporal gyrus)
  - V1-V2 (primary and secondary visual cortex)
- **Stains:**
  - `AT`: AT8 phospho-tau.
  - `NEUN`: neurons.
  - `GFAP`: astrocytes.
  - `ASYN`: α-synuclein.
  - `LFB`: shown in Via's decks as "LFB + H&E stained" (SEA-AD), so this is an H&E counterstain plus myelin stain. *There is no plain H&E slide in the package.*
  - `I6`: **unresolved.** SEA-AD's open-data listing names "Abeta (6E10), IBA1" among its stains. `I6` is probably one of those, most likely 6E10 amyloid-β, but nothing I read says so. See open question 3.
- **Thumbnails:** 768 px (1,995 of them; 21 slides have none).
- **Embeddings:** frozen **natural-image** models (ResNet-50, DINOv2-S, ResNet-18). The README says plainly: "These are natural-image models, not pathology foundation models."
- **Donor fields** (`donors.csv`, in `slides.parquet`):
  - Braak NFT stage, Thal phase, CERAD, NIA-AA ADNC, APOE, cognition, CASI, LATE-TDP-43, McKeith (Lewy), vascular scores, age and sex.
  - I did not look at label distributions: those tables stay in the workspace. *Label balance is unknown here*, so step 0 of every donor-label project is to tabulate it in the workspace.
- **The 0.936:** this is the out-of-fold accuracy (`oof_pred`) of **Joseph's SEA-AD-only 4-region classifier**: frozen ResNet-50 + DINOv2 features and logistic regression, with 5 donor folds (`results/joseph/qc/README.md`). It is *not* the students' fine-tuned final model.
  - In the team split `split_v1`, all of SEA-AD is `train`. So `final_model_v2` has seen every SEA-AD slide, and only the `oof_*` columns give honest predictions on SEA-AD.
- **Existing QC output:** 127 slides already carry a `qc_tier` flag:
  - 62 in tier 1, a block-level disagreement
  - 7 in tier 2, a confident single slide
  - 58 in tier 3, low confidence
  - The README adds: "Slides scored at least 0.9 confidence (69% of slides) are 99.1% correct."

**Public SEA-AD bucket** (`s3://sea-ad-quantitative-neuropathology`, us-west-2; listed anonymously, nothing downloaded):

- **Slides:** every slide in the package has a `public_s3_uri` to its full-resolution `.svs`. One sample AT8 slide is 1.18 GB.
- **Masks:** I listed two AT slides only, so coverage across the other slides and stains is unverified. For those two, each slide folder also holds **`analysis_masks/`**:
  - A DLPFC AT slide has `Layer1`, `Layer2`, `Layer3`, `Layer4` and `Layer5-6` masks (`.tif` plus `.annotations`).
  - A HIP-MEC AT slide has `CA1-L/R`, `CA2-L/R`, `CA3-L/R` … masks.
- **Tables:** there is a `full-tabular-data/` folder of per-region quantification CSVs (e.g. `DFC_all-values_aibs-ids_20250922.csv`). I did not open them: a local read was refused pending your DUA answer.
- **Other regions:** the bucket also has caudate/putamen/globus pallidus and superior temporal gyrus folders that are not in the package.
- **Terms:** the AWS Open Data registry lists the bucket's licence as `https://alleninstitute.org/legal/terms-use/`. I have not read those terms.

**QC assets:**
- `data/people/takshit/` holds the QC pipeline source and the **Fold Annotator (FAA!)**. Its README says it "produced the 16 masks that are the only fold ground truth in this project" and warns: "This tool produces ground truth; it is not itself validated."
- The 16 masks were painted on 460 px thumbnails by one person: 12 PART, 3 QSBB and 1 SEA-AD slide (`plan.md`).

**Handling note:**
- Nothing with donor fields was read or stored locally.
- I briefly wrote the *non-personal* slide table to the session scratchpad, then deleted it. After that, counts were streamed without saving.
- Drive text extracts from the helper agents sit in the session scratchpad (Drive document text only).

### 0.3 Data-location tags used below

| Tag | Meaning |
|---|---|
| **WS**: workspace (DUA) | Package files (thumbnails, embeddings, donor labels, OOF predictions, fold masks) on Workbench cloud apps. **Startable today.** |
| **PUB-COND**: local, conditional | Full-resolution SEA-AD slides, masks and tables pulled from the public S3 bucket to your 4090. **Blocked on open question 1.** Until then, the same work can run on a Workbench GPU VM that reads the public bucket. |
| **LOCAL**: unconditional | Public literature only (no consortium data). **Startable today on your machine.** |
| **PENDING** | Needs the raw-slide buckets (PART full-res, UCL, Mt Sinai, Newcastle, QSBB), which currently return permission denied. |

### 0.4 Foundation-model licences (from the Hugging Face API, 2026-12-05)

| Model | HF licence tag | Gated | Note for us |
|---|---|---|---|
| UNI, UNI2-h, CONCH, CONCH v1.5, TITAN (MahmoodLab) | CC-BY-NC-ND-4.0 | auto | Non-commercial, **no derivatives**: fine-tuned weights or released embeddings need a licence reading |
| Virchow2 (Paige) | CC-BY-NC-ND-4.0 | auto | same |
| Virchow (v1) | Apache-2.0 | auto | permissive |
| H-optimus-0 (Bioptimus) | Apache-2.0 | auto | permissive; ViT-g |
| H-optimus-1, H0-mini | CC-BY-NC-ND-4.0 | **manual** approval | |
| Prov-GigaPath | Apache-2.0 | auto | permissive; ViT-g |
| Phikon, Phikon-v2 (Owkin) | "other" | no | **terms not read**; check before use |
| neuroFM_HE20x (Mount Sinai, Crary lab) | CC-BY-NC-SA-4.0 | no | The only **neuropathology-trained** model found. ViT-L, H&E at 20×. Share-alike |
| Google Path Foundation | Health AI Developer Foundations terms | auto | separate terms |
| Hibou-L (HistAI) | Apache-2.0 | auto | |
| Kaiko Midnight | MIT | no | |
| DINOv2-S | Apache-2.0 | no | the natural-image baseline already in the package |

"Gated: auto/manual" means **you** have to accept terms on Hugging Face with your own account, and for some models give an institutional email. I can't do that for you. The Tech Sync notes say neuroFM_HE20x is the "easiest path" for C-Brain: "Likely easiest path ahead is to deploy Crary's FM on our data" (Ryan / Mukta Tech Sync, Oct 14).

### 0.5 Words a newcomer will meet

| Term | Meaning |
|---|---|
| **Whole-slide image (WSI)** | A gigapixel scan of a stained tissue section |
| **Stain / IHC** | H&E colours all tissue pink and purple. Immunohistochemistry (IHC) uses an antibody to colour one protein brown (DAB) on a blue background |
| **Tau, AT8** | Tau is a protein that forms tangles inside neurons in Alzheimer's disease (AD). AT8 is the antibody that shows it |
| **Amyloid-β plaques** | Protein deposits between cells, the other hallmark of AD |
| **Braak stage (0–VI)** | How far tau tangles have spread, from entorhinal cortex → hippocampus → temporal cortex → all of neocortex |
| **Thal phase (0–5)** | How far amyloid plaques have spread through brain regions |
| **CERAD score** | Density of neuritic plaques in neocortex (none / sparse / moderate / frequent) |
| **ADNC** | NIA-AA "AD neuropathologic change": combines Thal (A), Braak (B) and CERAD (C) into not / low / intermediate / high |
| **APOE** | A gene. Its ε4 variant raises AD risk |
| **Cortical layers I–VI** | The neocortex is built in six stacked layers with different cell types. Tau often hits specific layers |
| **NeuN, GFAP, LFB, α-synuclein** | Neurons; astrocytes (support cells that react to injury); myelin (white matter insulation); the protein of Lewy bodies (Parkinson's) |
| **Donor** | One brain. Every donor in SEA-AD contributes 24 slides |

**Why every project splits by donor, never by slide:** the 24 slides from one brain share the person's age, disease, fixation, and the lab batch they were cut and stained in. A model that sees donor X's MTG slide in training and donor X's DLPFC slide in testing can score well by recognising *the brain*, not the biology. All donor-level labels (Braak, ADNC …) are identical across a donor's slides, so a slide split would be outright label leakage. The BioKind students made the same rule: "No person's slides appear in both training and testing, so the model can't memorize a brain" (Brain_Region_Classification_BioKind.pptx, slide 6).

---

## 1. The ten projects

Each project lists: Drive source → Data → Compute → Method → Agentic angle → Risks → Value. All runtimes are **estimates**, not measurements.

### Project 1: Review queue for mislabelled slides on SEA-AD

**Pitch.** Brain banks label each slide with the region it came from, and those labels are sometimes wrong. The students built a model that predicts region from a slide thumbnail. On SEA-AD it already disagrees with the label on 127 slides. A disagreement is not proof of an error: it may be a mislabel, an unusual section, or a model mistake. This project turns that raw list into a short, evidence-backed review queue that a neuropathologist can clear in an afternoon. The queue shows each flagged slide beside the other five stains from the same tissue block, the model's probabilities, and a suggested cause. It then measures how much of the neuropathologist's time the queue saves.

**Drive source.**
- The students' own top recommendation: "Most impactful next step for 10,000 Brains is the QC report: it turns the model into something they can use right away" (BioKind deck, slide 21 notes).
- The original brief's deliverable 3: "A list of slides in the unverified dataset where the model's prediction disagrees with the stated label, ranked by confidence" (Brain Region ML).
- Anatomical-Localization, Stage 5: "flags slides whose predicted region disagrees with submitted metadata above a confidence threshold."

**Data.** **WS.**
- Columns in `slides_nonpersonal.parquet`: `oof_pred`, `oof_conf`, `oof_p_*`, `qc_tier`, `block_n_agree_other`, `block`, `stain`, `region`, `cv_fold`.
- Plus `thumbnails/*.png`, and `results/joseph/qc/seaad_qc_blocks.csv` and `seaad_qc_slides.csv`.
- No donor clinical fields are needed.

**Compute.** CPU is enough: a few hours. An optional re-score with a pathology foundation model on thumbnails takes under an hour on any Workbench GPU.

**Method.**
- **Inputs:** the existing out-of-fold (OOF) predictions; never `final_model_v2`, which trained on SEA-AD.
- **Build a review packet for each flagged block:**
  - the six stain thumbnails side by side
  - the predicted versus stated region
  - the agreement count across the block
  - the nearest correctly-labelled neighbours in embedding space
- **Rule out model error:** add a second, independent opinion. Re-score the flagged slides with a model of a different family, e.g. a pathology foundation model on the same thumbnails, still donor-out-of-fold.
- **Evaluation:**
  1. a neuropathologist adjudicates the queue and records a verdict for each slide;
  2. report precision of each tier, and time per slide with packets versus without;
  3. repeat the students' planted-mislabel test (swap 5% of labels, measure recall) on SEA-AD OOF predictions;
  4. donor-bootstrap CIs.

**Agentic angle.**
- **Useful:** one agent per flagged block assembles the evidence and drafts a structured "why this might be wrong" note: anatomical landmarks visible or missing, stain consistency across the block. A reviewer agent checks each note against the actual numbers. This is annotation triage: it cuts expert time, which is the scarce resource.
- **Theatre:** agents "deciding" which labels are wrong. The verdict must stay with the neuropathologist.

**Risks.**
- Only 127 flags from one site: the measured precision will have wide CIs.
- Region labels in SEA-AD may be very clean, so few real errors may turn up. That is still a useful finding.
- The SEA-AD-only OOF model is not the multi-site final model, so its error modes differ.

**Value to 10,000 Brains.**
- It is the first *used* output of the student project.
- It produces the consortium's first adjudicated mislabel ground truth.
- It provides a template for the ingestion hook in Anatomical-Localization.
- The Technical Roadmap's BioKind line asks "How to wrap up?". This is a concrete answer.

---

### Project 2: Do slide embeddings carry pathology? Predicting Braak, Thal, CERAD and ADNC per donor

**Pitch.** The consortium's strategy notes float a striking idea: embeddings (compact numeric fingerprints of each slide) could become the shareable "currency" of brain-bank data, safer to share than images. The same note asks: "How do you know the embeddings are useful? Benchmarking!" (Ryan / Mukta Tech Sync, Nov 18). This project runs that benchmark on data we already have. Can the existing slide embeddings predict a donor's disease stage? Tau spread (Braak) should be read from tau-stained slides, plaque spread (Thal, CERAD) from amyloid slides, and the overall AD score (ADNC) from all of them. The honest expected answer is "weakly, from thumbnails". The point is to measure how weakly, against simple baselines, so the consortium knows what thumbnail-level embeddings are worth before it builds a sharing strategy on them.

**Drive source.**
- Tech Sync, Nov 18: "Embeddings as a currency for scientific data sharing" and the "Benchmarking!" line above.
- Technical Roadmap, priority 8: "Benchmark Embeddings based on differnt FM … Publish report".
- Path-ND Benchmarking Framework, task family A: staging by Braak, Thal and CERAD.

**Data.** **WS** only, because donor labels stay in the workspace.
- `embeddings.npz` (`resnet50`, `dinov2s`, `resnet18`)
- `donors.csv`: `path_braak_neurofibrillary_tangle_stage`, `path_thal`, `path_cerad`, `nia_aa_adnc_score`, plus `apoe_status` and `cog_status` as harder secondary targets
- `slides.parquet` for `stain`, `region` and `donor`

**Compute.** Linear and shallow models on 1,995 × 2,816 features: minutes on a CPU. Hours for full nested CV with many seeds.

**Method.**
- **Step 0:** tabulate label balance in the workspace. With 84 donors, some Braak stages may have under 5 donors; merge stages (e.g. 0–II / III–IV / V–VI) by a rule written *before* modelling.
- **Unit of prediction:** the donor. Pool a donor's slides per stain and region, then predict. Ordinal logistic regression and ridge are the main models.
- **Baselines:**
  1. majority class
  2. age at death alone (a known correlate)
  3. thumbnail tissue fraction and colour statistics (shortcut check)
  4. stain-specific vs all-stain pooling
- **Evaluation:** nested 5-fold donor CV with the existing `cv_fold`, so it stays comparable to the region model. Report quadratic-weighted κ and Spearman ρ with donor-bootstrap CIs. Use a permutation test on labels to get the noise floor.
- **Confound to check:** ACT versus ADRC cohort (`study`) as a confound for label and image.

**Agentic angle.**
- **Useful:**
  - A parallel experiment search over feature set × pooling × label grouping × model, run under a pre-registered decision rule.
  - A separate "auditor" agent that checks every run for donor overlap and for selecting on test folds, and writes the integrity log.
  - A literature agent that sets *expectations*, e.g. published accuracies for tau staging from IHC, so a surprising result gets questioned.
- **Theatre:** dozens of agents tuning hyperparameters on 84 donors. That overfits the CV, so cap the search and report all runs.

**Risks.**
- **Too few donors:** 84 independent samples, so expect CIs of ±0.1–0.2 κ.
- **Resolution:** 768 px thumbnails cannot show individual tangles or plaques. Signal will come from gross staining density, which is partly a stain-batch artefact.
- **Leakage:** donor-level labels repeat across slides, hence donor-only splits.
- Everything is one site, so no cross-site claim.

**Value to 10,000 Brains.** It is a calibrated baseline for "what can embeddings tell you". It gives a negative-or-positive answer on thumbnail embeddings before anyone markets embeddings as currency, and it sets the yardstick that Project 3's pathology foundation models must beat.

---

### Project 3: Benchmark of neuropathology foundation models on SEA-AD tiles

**Pitch.** "Foundation models" are large networks pretrained on millions of pathology images; you feed in small tiles of a slide and get embeddings out. Almost all were trained on cancer tissue. The consortium's own grant draft says: "The foundation models that have transformed cancer pathology have never been systematically evaluated on neurodegenerative tissue" (Google.org application draft). The students found that frozen UNI2-h and Virchow2 *lost* to a fine-tuned ImageNet ResNet-50 on thumbnails. They noted that was off-distribution, and proposed to "Re-test pathology foundation models on tiles, where they were trained" (BioKind deck, slide 21). This project does exactly that on SEA-AD's full-resolution slides. It compares about six models, including the only neuropathology-trained one (neuroFM_HE20x), on a fixed task suite with donor-held-out evaluation, and publishes the results as a report and leaderboard.

**Drive source.**
- AI-Ready Pipeline, Module 4: "Systematic benchmarking of candidate pathology foundation models (UNI, CONCH, TITAN, Prov-GigaPath, Phikon, Virchow) … Output: benchmark suite, comparative report, primary-model recommendation, and a gap analysis".
- Technical Roadmap, priority 8.
- Nov 5 Program Update: "Next on the roadmap: embedding models".

**Data.**
- **PUB-COND:** full-res `.svs` via `public_s3_uri`, plus the `analysis_masks/` layer masks for a layer task.
- **WS:** labels: region, stain, `block`; donor Braak and ADNC for the staging task.
- **Until the DUA question is answered,** run the whole thing on a Workbench GPU VM that reads the public bucket. Embeddings and labels then stay in the workspace.
- Note: only `LFB` (H&E + LFB) slides match the H&E training domain of most models. The IHC slides are an extra domain-shift test.

**Compute.** These are estimates.
- **Subset:** 84 donors × 4 regions × 2 stains (LFB, AT) = 672 slides, about 0.8 TB at about 1.2 GB per slide. Download takes about 3–5 h on a fast link.
- **Tiles:** about 1,000 tissue tiles per slide at 0.5 µm/px gives about 670k tiles per model.
  - ViT-L models (UNI2-h, neuroFM, Phikon-v2): about 20–40 min each in fp16 on a 4090.
  - ViT-g / ViT-H models (H-optimus-0, Prov-GigaPath tile encoder, Virchow2): about 1–3 h each.
- **Totals:** about 1–2 days end to end on one 4090, including tile decoding. 64 GB RAM is fine if tiles stream from disk.

**Method.**
- **Encoders:**
  - The core set uses only permissive licences, so its results can be shared: H-optimus-0, Prov-GigaPath, Virchow (v1), Hibou-L, Midnight.
  - The NC-ND set (UNI2-h, Virchow2, CONCH) and neuroFM_HE20x (NC-SA) are run for research comparison.
  - DINOv2-S is the natural-image floor.
- **Tasks**, all frozen-embedding linear or ABMIL probes:
  1. 4-way region, with special attention to the cortical areas DLPFC / MTG / V1, the students' weak spot;
  2. stain identification (a sanity check);
  3. tile-level cortical layer (I, II, III, IV, V–VI) from the public masks;
  4. donor ADNC / Braak from AT tiles.
- **Evaluation:**
  - 5-fold donor CV on the same `cv_fold`, plus donor-bootstrap CIs.
  - Test whether the model ranking is stable across tasks.
  - Use a fixed tile-sampling seed and a fixed magnification, recorded in a config.
- **Baselines:** colour histogram and stain-only; the existing thumbnail embeddings.

**Agentic angle.**
- **Useful:**
  - A real parallel experiment grid of encoder × task × probe × magnification.
  - One agent per encoder handles install, licence-gating checks and throughput tuning. These are the parts that eat human days.
  - An orchestrator enforces the shared config and locks the test protocol.
  - A "results versus literature" agent compares each model's numbers with its paper's reported domain-shift behaviour, and flags implausible jumps for a human.
- **Theatre:** agents writing the benchmark's conclusions. The gap analysis needs a neuropathologist's read of which tasks matter.

**Risks.**
- **Licences:** NC-ND models can't be fine-tuned and redistributed. Sharing their embeddings publicly may count as a derivative, so ask.
- **One site, one scanner:** this measures neuro *content*, not cross-site robustness. Repeat the benchmark when PART and UCL arrive.
- **Layer masks:** coverage on stains other than AT, and how the masks were made, are unverified.
- **Leakage through tile overlap:** none if the split is by donor.

**Value to 10,000 Brains.** It directly produces the roadmap's "Publish report" deliverable, picks the encoder for consortium-wide embedding generation (roadmap priority 9), and fills the gap analysis the grant drafts promise.

---

### Project 4: Cortical layer segmentation using SEA-AD's own layer masks

**Pitch.** The cortex has six layers, and diseases damage them selectively. Layer-Tau-Quantification plans to pay neuropathologists to hand-draw layers on 20 slides before any model can be trained. SEA-AD's public bucket appears to already hold per-slide layer masks: Layer 1, 2, 3, 4 and 5-6, seen on a DLPFC tau slide; CA1–CA3 hippocampal fields on a HIP-MEC slide. If those masks exist across the dataset, this project can train and evaluate a layer segmenter on hundreds of slides with no new annotation. The first two weeks establish what the masks are: coverage, how they were drawn, and whether they align with the image. Only then is a model trained.

**Drive source.**
- Layer-Tau-Quantification, which budgets: "Expert layer annotations on 20 H&E slides for training the segmentation model".
- Its scientific question: "how robust are learned cortical layer boundaries across banks and disease stages".
- AI-Ready Pipeline, Stage 4: "Then assess whether segmentation can reliably extend … or whether a region-specific or cortical layer models are needed."

**Data.**
- **PUB-COND:** `analysis_masks/*_Layer*_analysis.tif` / `.annotations`, plus the `.svs` files. Inventory them by listing the bucket, which needs no download.
- **WS:** `block`, `stain` and `region` for the slide inventory.
- Train on NeuN or LFB slides, where layers are visible to the eye, and test transfer to AT.

**Compute.** These are estimates.
- **Mask inventory:** minutes, listing only.
- **Training:** a U-Net or SegFormer at 2–4 µm/px on about 300 cortical slides takes about 6–12 h on a 4090.
- **Download:** only the cortical regions' NeuN and LFB slides (about 500), about 0.6 TB.

**Method.**
1. **Inventory:** which slides and stains have masks, and in which regions? Do the annotation files say who or what drew them (manual or HALO classifier)?
2. **Alignment check:** have a human view 20 random mask overlays.
3. **Segmentation:** a frozen foundation-model encoder (from Project 3) with a light decoder, against a U-Net trained from scratch.
4. **Evaluation:**
   - per-layer Dice and boundary distance, with a donor-held-out test set
   - stratified by Braak stage, because the doc says "performance on advanced-disease cases is the load-bearing measurement" (Layer-Tau-Quantification, Stage 3)
   - cross-stain transfer, training on NeuN and testing on AT

**Agentic angle.**
- **Useful:**
  - The mask inventory and provenance hunt: crawl the bucket, parse `.annotations` headers, and cross-read SEA-AD's public documentation and methods papers to find out how the masks were drawn.
  - Overlay review triage: an agent ranks slides by mask/tissue misalignment metrics so the human looks at the worst 20 first.
- **Theatre:** agent-generated "corrections" to the masks.

**Risks.**
- **The masks may not be what they seem:** e.g. HALO analysis regions rather than true laminar boundaries, or present on AT slides only. *This is the go/no-go of week 2.*
- Layer 5-6 is merged in the masks. Disrupted lamination in late-stage disease may be underrepresented.

**Value to 10,000 Brains.** If the masks hold up, this could replace most of the Layer-Tau project's annotation budget and give the consortium an open layer model and benchmark. If they don't, the project ends with a documented answer in two weeks.

---

### Project 5: Open replication of SEA-AD's quantitative tau numbers, by layer, checked against Braak

**Pitch.** SEA-AD measured tau and other proteins in its slides with commercial software (HALO) and published per-region tables. The Path-ND pipeline aims to be open and reusable. Here is a clean test of whether it can be trusted: take the open pipeline's tissue masking, stain separation and positive-pixel measurement, apply it to the same slides, and check that its numbers match SEA-AD's published ones. Then go one step further, as Layer-Tau-Quantification proposes: report tau burden per cortical layer and ask whether the layer pattern tracks Braak stage better than a single per-slide number.

**Drive source.**
- Layer-Tau-Quantification, Stage 6: "Positive-pixel ratio per layer per case as the primary burden metric". Stage 7: "Compare layer-resolved tau distribution against Braak stage".
- Its Stage 5 selection criterion for stain normalization: "the chosen method preserves rank-order of cases by independent expert burden rating".
- AI-Ready Pipeline, Module 3: "a proof-of-concept rather than a full biomarker study".

**Data.**
- **PUB-COND:** AT `.svs` files, layer masks, and the `full-tabular-data/*_all-values_*.csv` tables. *I have not opened the tables*, so which measures they contain and at what granularity is unverified.
- **WS:** donor Braak, Thal and ADNC for validation.
- If the DUA forbids local use, run all of it on a Workbench VM.

**Compute.**
- Colour deconvolution and pixel counting on 336 AT slides (84 donors × 4 regions) at 2 µm/px: about 4–8 CPU-hours.
- The GPU is only needed if Project 4's segmenter supplies layers.

**Method.**
- **Implementation:** the pipeline's M4 stain normalization, comparing Macenko, Vahadane and Reinhard as the Layer-Tau doc specifies, then DAB positive-pixel ratio per mask.
- **Evaluation:**
  1. agreement with SEA-AD's tabular values (Spearman, Bland–Altman) per region;
  2. sensitivity of the results to the choice of normalization method;
  3. layer profile versus Braak, by ordinal regression with donor-bootstrap CIs; a total-burden-only model is the baseline.
- **Disagreements:** list donors where the layer pattern and Braak disagree as "candidates for expert review" (Layer-Tau-Quantification, Stage 7).

**Agentic angle.**
- **Useful:**
  - One agent per normalization variant runs the pipeline and logs provenance.
  - A diff agent explains every large disagreement with the HALO tables: thresholds, mask edges, background.
  - A literature agent checks the layer-pattern results against published laminar tau findings.
- **Theatre:** agents claiming biological discoveries from 84 donors at one site.

**Risks.**
- **Schema:** the HALO tables may not be layer-resolved, or may use different thresholds. Agreement is then a calibration exercise, not a validation.
- **Batch effects:** within-site stain batches could confound everything.
- **No FTD cases:** the AD-versus-FTD question in the Layer-Tau doc needs PENDING Mt Sinai data.

**Value to 10,000 Brains.**
- It is the first quantitative check that the open pipeline reproduces an established measurement.
- It provides a reusable "replicate SEA-AD" regression test for the pipeline's CI. Stage 5 of the AI-Ready doc asks for "regression tests".

---

### Project 6: QC ground truth, with agent-ranked annotation

**Pitch.** Before any model sees a slide, the pipeline checks for folds, blur, pen marks and bad staining. Today every threshold in the Path-ND QC pipeline is unset, and the only fold ground truth is 16 thumbnails painted by one person. The QC builders said it directly: "Via needs annotated data to be able to assess the quality of our algorithms" (2026-07-22 via-qc-pipeline-flat.pdf). This project builds the missing ground truth efficiently. Run every QC detector on all SEA-AD thumbnails, then let agents rank which slides are most informative for a human to annotate: borderline scores, detector disagreements, rare stains. Collect masks with the existing Fold Annotator, then calibrate thresholds with honest held-out evaluation.

**Drive source.**
- Foundation-Layer: thresholds "calibrated against pathologist judgment on a seed set of 50 slides before any slide is automatically rejected".
- Via SOW, Phase 2: "Threshold calibration against pathologist judgment on 50 seed slides".
- Via's Aug 12 status matrix shows pen detection "Untested … failed to locate relevant examples", staining quality "Untested", and fold detection on QSBB "Poor".
- Tech Sync (Aug): "QC Pipeline … foot in the door".

**Data.** **WS.**
- SEA-AD thumbnails (all 6 stains), `thumbnail_tissue_fraction`, the QC source in `data/people/takshit/src/`, and the FAA app with its 16 masks.
- The one PART demo slide.
- PART and QSBB at scale are **PENDING**.

**Compute.**
- The QC pipeline's M2 component at 8 µm/px on thumbnails: CPU, hours.
- Tile-level M3 (0.5 µm/px) on a 50-slide seed set needs full-res slides (PUB-COND for SEA-AD): about 1 day of CPU or GPU.

**Method.**
1. Run all M2 detectors (tissue, folds, pen, stain, focus) on 1,995 thumbnails.
2. Pick the seed set by uncertainty sampling plus stratification by stain, region and detector. Agents propose; the rule is fixed in advance.
3. Annotation:
   - a neuropathologist paints folds and tears in FAA and rates staining quality on a 3-point scale;
   - a second rater does 20% of slides, to report inter-rater κ.
4. Calibrate thresholds on train donors and test on held-out donors.
5. Report per-artifact precision and recall, and stain-stratified failure modes (faint IHC is a known gap: "IHC stained slides are very faintly coloured quality control for these slides is unclear and unexplored", Via 2026-07-22).
6. Add a synthetic-blur sweep for focus thresholds, extending Via's Gaussian-blur curves.

**Agentic angle.** This is the clearest case for a swarm.
- **Useful:**
  - Each detector's output is reviewed by an agent that writes a short "suspect" note per slide, e.g. "fold detector fires on blue LFB edge; likely false positive", the failure Via already saw.
  - A ranking agent builds the annotation queue. That is annotation triage plus QC review.
  - A bookkeeper agent keeps the threshold decision log that Foundation-Layer requires: "a reference framework document records every threshold, every parameter, and every decision rationale".
- **Theatre:** agents painting masks or overriding pathologists.

**Risks.**
- **Ground truth from one rater at thumbnail scale** (the FAA README's own warning), hence the second rater.
- SEA-AD alone is a single site with few artifacts. Pen marks may not occur at all; Via found none.
- Thresholds may not transfer to other banks until PENDING data arrives.

**Value to 10,000 Brains.** It unblocks shipping the QC pipeline (roadmap priority 7: "Create workflow to run it on all incoming data?") with documented, validated defaults: the "foot in the door" deliverable.

---

### Project 7: Synthetic-perturbation robustness benchmark ("sealed evaluation, lite")

**Pitch.** Real slides arrive blurred, faded, over-stained, compressed or folded, and models often fail silently on them. Instead of waiting for real bad slides, we can damage good ones in controlled ways and measure exactly how each model and QC metric degrades. The consortium's January presentation called this the quick win: "If the consortium wants a quick win to prove the platform concept, synthetic evaluation is the path" (Path-ND Consortium Presentation, Jan 14 2026). This project builds a small, versioned perturbation suite on SEA-AD. It then scores the students' region model, the existing embeddings and the QC detectors on it.

**Drive source.**
- Jan 14 presentation, listing synthetic perturbations of scanner, stain and tissue artifacts: "Real slides have artifacts: folds, bubbles, pen marks, coverslip edges, out-of-focus regions, dust."
- Nov 5 Program Update, outcome type "synthetic: perturbations such as scanning artifacts".
- Tech Sync (Oct 29, Nov 18): "sealed evaluation".

**Data.** **WS** for thumbnails, embeddings and OOF models. **PUB-COND** for tile-level perturbation.

**Compute.** Thumbnail perturbations × about 8 types × 5 severities × 1,995 slides gives about 80k images. Re-embedding them with ResNet-50 and DINOv2-S takes about 1 h on a GPU.

**Method.**
- **Perturbations:** Gaussian blur (matching Via's σ sweep), stain-vector shifts (Macenko-space jitter), brightness and contrast, JPEG compression, synthetic pen strokes, and synthetic fold overlays (a dark band with tissue duplication).
- **Metrics:**
  - accuracy drop of the OOF region model
  - embedding drift (cosine distance)
  - detection rate of each QC detector
  - severity at which each breaks
- **Splits:** donor-held-out, with fixed seeds. Hold back a "sealed" severity set and do not publish it.

**Agentic angle.**
- **Useful:** parallel generation and scoring per perturbation family; one agent writes the "data card" for each perturbation and checks it looks realistic against real artifact examples.
- **Theatre:** inventing realistic folds with generative models. Realism needs pathologist sign-off, so keep perturbations simple and documented.

**Risks.**
- **Realism:** synthetic artifacts may not resemble real ones, especially folds. Tech Sync notes "Synthetic data: not ideal for benchmarking but useful for model building (Shivam)".
- Results on thumbnails won't necessarily carry over to tiles.

**Value to 10,000 Brains.**
- A first working "sealed evaluation" artifact, a theme across the strategy notes and grant drafts.
- Hard numbers on QC detector sensitivity, feeding Project 6.

---

### Project 8: Visual literature retrieval prototype

**Pitch.** A neuropathologist sees an odd-looking region and wonders "has anyone published this?". Keyword search can't describe a picture. Image-text models like CONCH embed figures and captions in the same space, so a tissue patch can be used as the search query. This project builds a corpus of open-access neuropathology papers (figures plus captions) and an index. It then tests whether patch-to-figure search beats a text-only baseline, measuring contamination honestly by evaluating on papers newer than the model.

**Drive source.**
- Visual-Literature-Discovery, the whole doc. Notably: "The corpus is partitioned into a pre-cutoff subset … and a post-cutoff subset (published after the CONCH training cutoff, used as the primary evaluation corpus to avoid contamination)".
- Its ablation design: "(c) BM25 on captions and text as text-only baseline".

**Data.**
- **Corpus:** **LOCAL**. Open-access literature only: PMC OA subset and bioRxiv.
- **Queries:**
  - first pass: held-out figures from post-cutoff papers, so LOCAL;
  - second pass: SEA-AD tiles, PUB-COND;
  - the doc's 100 multi-bank slides spanning AD/PD/FTD: PENDING.

**Compute.**
- Corpus build is I/O-bound. For 5,000 papers: about 1–2 days of download and figure extraction.
- CONCH embedding of about 50k figure panels and text chunks takes under 1 h on a 4090. A FAISS index fits in RAM trivially.

**Method.**
- Follow the doc's stages 1–4 and 7.
- **Ablations:** tile→figure, tile→text, BM25-only, and pre- versus post-cutoff.
- **Metrics:** MRR and recall@k.
- **Ground truth:**
  - Stage 6's 50 neuropathologist-judged query/paper pairs with weighted κ.
  - A cheap proxy until then: figure→own-caption retrieval, plus "same-paper" retrieval of a held-out panel.
- **Splits:** when slide tiles are the queries, evaluate by donor so no donor's tiles appear in both the tuning and the test queries.

**Agentic angle.** Strong, because the corpus build is a lot of independent document work.
- **Useful:**
  - agents per batch of papers check the licence;
  - agents extract figures and captions, and tag disease, region and stain by NER from abstracts and methods, which the doc already proposes as "LLM-based NER";
  - a verifier agent spot-checks 5% against the PDF.
- **Theatre:** agents judging retrieval relevance. That is exactly the expert step the doc reserves for two neuropathologists.

**Risks.**
- **Licences:** CONCH is CC-BY-NC-ND. Figure reuse needs a per-paper licence check.
- **Contamination:** CONCH may have been trained on PMC figures, hence the post-cutoff split.
- **Expert time:** the 50 relevance judgments need neuropathologists.

**Value to 10,000 Brains.** It makes Path-ND queryable by example, a visible, demo-able tool, and builds a corpus that Project 9 reuses.

---

### Project 9: Path-ND-QA-Bench seed set and local VLM bake-off

**Pitch.** Chat-style AI models that look at images (vision-language models, VLMs) are being pitched for pathology. How well do they understand *brain* tissue? The consortium's QA-Bench vision is to turn published neuropathology figures and captions into thousands of checked question-answer items, and to score models on them. This project builds a first 500–1,000-item seed set from open-access literature and runs open-weight VLMs locally on the 4090, with frontier VLMs via API. It reports where they fail.

**Drive source.**
- Path-ND-QA-Bench (Scientific vision): "Curate a benchmark dataset of 5,000-10,000 Q&A items", with visual-dependency filtering, multi-model consensus, and "We will not publicly release copyrighted figures from academic literature."
- Technical Roadmap: QAbench at priority 9, with possible beta users at UC Davis.
- Nov 5 Program Update: a neuropath visual Q&A benchmark mining image-caption pairs from papers.

**Data.** **LOCAL**: open-access figures and captions only. The corpus can be shared with Project 8.

**Compute.**
- Q&A generation by LLM: API cost, or a local 7–14B text model.
- Evaluation: open VLMs that fit in 24 GB (7–14B class, 4-bit where needed). About 1–3 h per model per 1,000 items.

**Method.**
- Generate candidate multiple-choice questions from captions.
- **Filters:**
  1. drop items answerable without the image, by testing text-only models (the MMStar-style filter the doc cites);
  2. drop items where a consensus of models disagrees with the caption;
  3. expert review of a sample.
- Report accuracy by question type (stain ID, region, pathology identification, staging).
- **Splits:** by paper, not by figure, to avoid near-duplicate leakage. The donor split doesn't apply here, because there are no consortium donors.

**Agentic angle.**
- **Useful:** a generator → critic → filter pipeline is a natural swarm: one agent drafts questions, another tries to answer without the image, another checks against the caption, another de-duplicates.
- **Theatre:** treating LLM-generated items as ground truth without expert review. The doc plans 500–1,000 expert-reviewed items for a reason.

**Risks.**
- Copyright on figures: release derived Q&A only, as the doc says.
- Contamination of frontier models: the doc plans a "private pool, quarterly rolling release".
- LLM-written questions are biased toward caption wording. Expert time is again the bottleneck.

**Value to 10,000 Brains.** An early, publishable benchmark that needs no consortium data. Roadmap and board materials list QA-Bench as a wanted win.

---

### Project 10: Telling cortical areas apart on tiles, the BioKind follow-on (partly PENDING)

**Pitch.** The students' model easily recognises deep structures like hippocampus and cerebellum. It confuses look-alike cortical areas, frontal versus temporal versus occipital, especially at hospitals it has never seen. Their own diagnosis: at thumbnail size these areas look alike, and the differences are in the cell layers. They proposed two fixes: use high-resolution tiles, and find more hospitals with temporal and occipital slides. SEA-AD has all three cortex types (DLPFC, MTG, V1-V2) from 84 donors, so the tile-based model can be developed now. The cross-hospital test the students could not run has to wait for UCL and Mt Sinai access.

**Drive source.**
- BioKind deck, slide 13: "Cortex: 79-92% … At thumbnail size they look alike; the differences are in cell layers".
- Slide 16: "74% of temporal slides get called frontal … the fix is more data, not a new model".
- Slide 21: "Use higher-resolution tissue tiles to separate cortex regions".
- Anatomical-Localization names "ITC vs. DLPFC" as "the hard case".

**Data.**
- **Phase A, PUB-COND:** SEA-AD DLPFC, MTG and V1-V2 tiles; LFB and NeuN stains first.
- **Phase B, PENDING:** UCL and Mt Sinai tiles, plus the students' locked split (`results/joseph/splits/split_v1.csv`, WS). Use it to test at a new hospital. Note that the students' new-hospital test set covers only frontal and hippocampus.

**Compute.** 252 slides (84 donors × 3 cortical regions, one stain) × 1,000 tiles. Embedding plus an ABMIL head takes about 3–6 h on a 4090, reusing Project 3's embeddings.

**Method.**
- **Models:** attention-MIL over foundation-model tile embeddings against the students' thumbnail model on the same donors (OOF).
- **Explaining the result:** attention maps should concentrate on layer IV, which is thick in V1 and thin in frontal cortex. Project 4's layer masks would make that testable rather than eyeballed.
- **Evaluation:**
  - donor CV within SEA-AD;
  - for Phase B, leave-one-hospital-out, using the students' rules: locked test, opened once, with donor-bootstrap CIs.

**Agentic angle.**
- **Useful:** an agent compares attention-map hot spots against layer masks and published cytoarchitecture descriptions, and writes per-error explanations for review.
- **Theatre:** running Phase B "simulations" without the actual new-hospital data.

**Risks.**
- **Phase A is one site:** it can show that tiles separate cortical areas, not that they generalise to new hospitals.
- **Region confounded with block or batch:** SEA-AD blocks are per region per donor, so region and block are inseparable.
- NC-ND licences if fine-tuning UNI or Virchow2.

**Value to 10,000 Brains.**
- It closes the main failure mode of the region-QC model.
- It turns the student work into a deployable classifier that covers the cortex as well as deep structures.

---

## 2. Ranking: value × feasibility

The scores are my judgment on a 1–5 scale. Feasibility counts data access, expert time and the risk that the main assumption fails.

| Rank | Project | Value | Feasibility | Score | Can start |
|---|---|---|---|---|---|
| 1 | **1. Mislabel review queue** | 4 | 5 | 20 | **Today (WS)** |
| 2 | **6. QC ground truth with agent-ranked annotation** | 5 | 4 | 20 | Today (WS); needs neuropath hours |
| 3 | **3. Foundation-model benchmark on tiles** | 5 | 3 | 15 | Today on a Workbench VM; local after OQ1 |
| 4 | 2. Embeddings → donor pathology | 3 | 5 | 15 | Today (WS) |
| 5 | 9. QA-Bench seed and local VLM bake-off | 3 | 4 | 12 | Today (LOCAL) |
| 6 | 7. Synthetic-perturbation benchmark | 3 | 4 | 12 | Today (WS) |
| 7 | 4. Layer segmentation from public masks | 4 | 3 | 12 | After a 2-week mask check |
| 8 | 5. Open replication of SEA-AD tau numbers | 4 | 3 | 12 | Better after Project 4 |
| 9 | 8. Visual literature retrieval | 3 | 3 | 9 | Corpus today (LOCAL); evaluation needs experts |
| 10 | 10. Telling cortical areas apart on tiles | 4 | 2 | 8 | Phase A after Project 3; Phase B PENDING |

### Recommended first two

1. **Project 1, the mislabel review queue.**
   - It needs no new access and no DUA ruling.
   - It reuses everything the students left behind.
   - It produces the deliverable they named as most impactful.
   - It gives the consortium its first adjudicated label-error ground truth.
   - It is small enough to show an agent swarm doing visible, checkable work (evidence packets) inside a few weeks.
2. **Project 3, the foundation-model benchmark,** started on a Workbench GPU VM that reads the public SEA-AD bucket, and moved to your 4090 if the DUA allows local use.
   - It is the roadmap's next technical priority (8 and 9).
   - It answers the question every grant draft asks.
   - It produces the embeddings that Projects 2, 4, 5 and 10 build on.
   - It suits a swarm best: many independent model × task runs under one locked protocol.

**Close third: Project 6.** It may matter most to the consortium's near-term release, but it depends on booking neuropathologist hours. Start booking them now, so Project 6 can follow as soon as Project 1's review sessions show what expert time costs.

### Considered and left out
- **Pathology-First Disease Subtyping Engine:** concept only, with no data, models or timeline, and it needs "dark data" we don't have.
- **Brain Bank landscaping:** a good project, but it uses no slide data.
- **Spatial-omics prediction, multimodal foundation model, behavioural cloning:** larger than a few weeks, or they need data that doesn't exist yet. Spatial omics is about $5k per slide (Tech Sync, Oct 26).

---

## 3. Lessons from the BioKind students that every project should inherit

From the deck and from `results/joseph/final_model_v2/MODEL_CARD.md` and `qc/README.md`:

1. **Split by donor, and for multi-site work by institution too.** Fix the split once, before any model is trained, and never change it. "We fixed one split before any model was trained and never changed it" (deck, slide 7 notes).
2. **Lock the test sets and open them once.** The students used a marker file that blocks re-runs (`LOCKED_TEST_SETS_USED.txt`). Pick the model on validation only.
3. **Write decision rules before seeing results.** For example, "DINOv2 would only replace ResNet-50 if it was 3+ points better at new hospitals" (deck, slide 17 notes).
4. **Run shortcut baselines.** Use stain-only, colour- or shape-only and random baselines, and retrain with colour and shape stripped. In their case: a stain-only guess got 19.3% against 92.7% for the model; stripping colour and shape cost about 2 points.
5. **Use donor-bootstrap 95% CIs.** Count a difference only if its interval excludes zero.
6. **Calibrate honestly.** Fit the temperature on validation only, and *don't* apply it at never-seen hospitals, where it made the model overconfident (MODEL_CARD: "At never-seen hospitals T = 0.60 made the model overconfident").
7. **Test the real use case directly** with a planted-mislabel test: they swapped 5% of labels and caught 91% at UCL.
8. **Run integrity checks:** every slide accounted for and none twice, no donor or site in two sets, a split-file checksum.
9. **Report the confusion matrix and per-class results, not only accuracy.** The cortex-versus-deep-structure split was the main finding.
10. **Say what each test can and can't claim.** Their unseen-hospital test covers only frontal versus hippocampus (deck, slide 18).
11. **Know when it's a data problem.** Temporal and occipital collapse at new hospitals because "Only 2 hospitals supply temporal and occipital slides" (deck, slide 16). More models won't fix that.
12. **A disagreement is not a mislabel.** "A disagreement is a candidate for human review, not proof of a wrong label" (`qc/README.md`).
13. **At thumbnail scale, fine-tuning beat frozen pathology foundation models.** Don't judge foundation models at a resolution they weren't trained for.
14. **Training on all stains helped,** clearly so for tau and TDP-43 (deck, slide 12).
15. **Keep data in the workspace:** "Weights and outputs stay inside the Workbench workspace (DUA)" (MODEL_CARD).

**What went wrong or stayed open** (deck slides 17–18 and 21):
- Newcastle's 245 slides could not be used: "region letters not yet decoded".
- 46 Mt Sinai slides had conflicting labels and were set aside; 4 of them are unexplained.
- 21 slides had no thumbnail.
- Stain labels "4G8" and "4GB" still need merging.
- No test covers temporal or occipital at a new hospital.

**Discrepancies to resolve with the students before quoting numbers.** I am reporting these, not reconciling them.
- The deck is dated **December 9, 2026** and contains notes like "confirm with Joseph before presenting", so it is a draft.
- The deck's dataset slide says SEA-AD has **2,017** slides; the package has **2,016**.
- Leave-one-hospital-out results for unseen hospitals differ:

  | Region | Deck, slide 16 | MODEL_CARD |
  |---|---|---|
  | Temporal | 4.5–27.8% | "about 10-50%" |
  | Occipital | 53.4–64.9% | "about 55-80%" |

  The two cite different test runs (MODEL_CARD: "Tests 13 and 17").

---

## 4. Open questions for the consortium

1. **Does the DUA allow local use of SEA-AD slides from SEA-AD's own public AWS bucket?** The evidence conflicts:
   - **For "stays in the workspace":** the package README says "Data rule: stays in the workspace (DUA)", and MODEL_CARD repeats it for weights and outputs.
   - **On the other side:**
     - The Tech Sync notes say "Sea-AD is public already" and "Sea-AD and PART are public".
     - The DUA applies to outside researchers, while "10K brains has it's own access rules defined by the DCA".
     - The Google.org draft lists SEA-AD as "Open Access".
     - The bucket's registry licence points to the Allen Institute terms of use, which I have not read.
   - Please confirm in writing which of these applies to (a) raw public slides, (b) public masks and tables, (c) donor labels joined from the workspace, and (d) derived embeddings and models.
2. **May derived artifacts leave the workspace?** This covers embeddings computed from public slides, thumbnails, and models trained on them. The "embeddings as currency" idea depends on the answer, and so does whether NC-ND models' embeddings count as derivatives under their licences.
3. **What is the `I6` stain?** Probably 6E10 amyloid-β; possibly IBA1 (microglia). The Thal/CERAD tasks in Projects 2 and 3 depend on it.
4. **Provenance of SEA-AD's `analysis_masks`:** were the layer and CA masks drawn by hand, or produced by the HALO classifier? Do they exist for every stain and slide? This is Project 4's go/no-go.
5. **Licence policy for foundation models.** Is the consortium (or you personally) cleared to accept the gated terms of UNI, Virchow2, CONCH and H-optimus-1? Are NC-ND and NC-SA models acceptable for consortium deliverables, or should published work stick to Apache/MIT models (H-optimus-0, Prov-GigaPath, Virchow v1, Hibou, Midnight)? The Phikon terms still need reading.
6. **Neuropathologist time.** Projects 1, 6, 8 and 9 each need expert hours: adjudication, painting masks, relevance judgments, Q&A review. Who, and how many hours a month? The Via SOW alone estimated "approximately 4-5 days of neuropathologist time" for its QC calibration.
7. **Timeline for raw-bucket access:** PART, UCL, Mt Sinai, Newcastle, QSBB. Project 10 Phase B and every cross-site claim wait on it. Tech Sync records "UCL DCA still blocked" (Oct 5).
8. **Reserve a sealed test set now?** Several projects will reuse SEA-AD's 84 donors. Should a fixed group of donors be held out, never used by any project, for a future sealed evaluation? The Tech Sync notes say the DNAstack + Verily workbench-group model "doesn't actually allow this", because access is granted to whole datasets, not cohorts.
9. **The BioKind hand-off.** Are the students' code, weights (in-workspace) and locked splits the official baseline? Is the deck final? Which numbers should be quoted?
10. **Newcastle region codes:** can anyone decode the block letters? That would add a third hospital with region labels.
11. **Compute and egress.** Is there a Workbench GPU quota or budget? The students aimed for "under $10k GPU spend". Who pays egress if public-bucket slides are pulled into GCP? Tech Sync records intern access restricted "to in-system workspace analysis only" over egress cost.
12. **The status of the Via QC deliverables** relative to `pathnd-qc` 0.5.0. Are Via's calibrated thresholds expected, or should Project 6's ground truth feed them?
