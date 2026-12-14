# Path-ND experiments

A few weeks of me poking at digitized brain-tissue slides (the public SEA-AD cohort) as a newcomer to neuropathology, mostly to see how far frontier models and open-source vision encoders get on real neuropathology tasks, run on one local GPU.

The write-ups are the best place to start:

- [`brief/WRITEUP_DAY3.md`](brief/WRITEUP_DAY3.md): the main write-up (staging benchmark, copilot, grey-matter segmentation, data plumbing)
- [`brief/NEXT_STEPS.md`](brief/NEXT_STEPS.md): what I think it means and what to do next
- [`brief/BENCHMARK_BRIEF.md`](brief/BENCHMARK_BRIEF.md): sketch of a sealed industry benchmark
- [`BOARD_BRIEF.md`](BOARD_BRIEF.md): the original short brief
- [`neurostage/MAIN_REPORT.md`](neurostage/MAIN_REPORT.md), [`neurostage/PILOT_REPORT.md`](neurostage/PILOT_REPORT.md): the NeuroStage study reports

PDF versions sit next to the markdown in `brief/`.

## What's in here

| Folder | What it is |
|---|---|
| `neurostage/` | NeuroStage: can a model look at four IHC slides of a donor and stage Alzheimer's pathology (Braak, CERAD, Thal-lite)? Viewer, protocol, scoring, baselines |
| `neurostage/toolsarm/` | Claude Agent SDK harness comparing a plain viewer, a viewer plus dedicated pathology tools, and a hybrid with a calibrated numeric proposal |
| `bench/` | Frozen-encoder benchmark (DINOv2, Midnight, neuroFM and others) on slide tiles |
| `foundation/` | Slide QC / intake pipeline, stain calibration, grey-matter U-Net, similarity search, CDE metadata validator, the Explorer web app |
| `agent/` | The Copilot: a Claude Agent SDK chat agent with local slide tools |
| `brief/` | Write-ups, PDFs, screenshots and the scripts that build them |

## What's not in here

On purpose: the slides themselves, embeddings, masks, model weights, per-donor results and answer keys, run transcripts and logs, and anything with donor clinical or pathology fields. Slide IDs in the docs (`S…`) are blind IDs. The SEA-AD source data is public at `s3://sea-ad-quantitative-neuropathology`.

Absolute paths in the code were replaced with `/path/to/pathnd`; point them at your own checkout and data to run anything. The API key is read from a local `api.key` file that is not committed.

Third-party models (e.g. `MountSinaiCompPath/neuroFM_HE20x`, CC-BY-NC-SA) are loaded from Hugging Face, not bundled.
