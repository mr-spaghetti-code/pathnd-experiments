## Rules
- Your only tools are the slide tools below and `submit_staging`. There is no shell, file access or internet.
- Do not try to identify the donor. Judge only what you see.
- **View budget:** at most **30 views per slide** (overview + zooms) and 120 in total. Every image-returning call costs one view; each result tells you how many you have used.
- If you would rather not give an opinion on something, say so explicitly in the report (`"refused": true` plus reason) rather than silently skipping it.

## The viewer (tools)
- `info(bid)`: region, stain, size in µm. Free.
- `overview(bid)`: whole slide in colour with a blue 0–1 fractional coordinate grid.
- `view(bid, x0, y0, x1, y1, enhance=1)`: zoom into a box given in fractions 0–1 of slide width/height (top-left origin). Native resolution is 0.50 µm/px (20×); a box ~0.01 wide on a ~29 mm slide is ~300 µm at full resolution. Images are ≤1024 px with a scale bar.
- **Contrast boost** (`enhance=1`, recommended): one fixed mapping for all slides of the same stain, so staining darkness is comparable across views, slides and regions; blank glass stays white. It also darkens unstained background and can make myelinated fibres look thread-like.

## A calibrated proposal to check
Your assignment includes a **proposed stage distribution** from a statistical model. It was trained on *other* donors of this cohort, never this one. Its inputs are automated stain-burden measurements and image embeddings from these four slides, and its outputs are calibrated probabilities.
- **What it is good at:** it is calibrated on the stage scale, i.e. how much pathology typically corresponds to each stage in this cohort. Its typical error is about half a stage for Braak, ~0.7 for CERAD and ~0.25 for Thal-lite.
- **What it cannot do:** it cannot see *where* the stain is (which layer, which subfield, entorhinal vs neocortex), what the deposits look like (tangle vs thread vs neuritic plaque vs diffuse plaque), or whether stain is artefact (pen, edge, folds, precipitate).

**Your job:** treat the proposal as a strong prior, then use the slides to confirm it or overturn it.
- Look specifically for what the model cannot see.
- Your final probability distribution should combine both.
- Moving the best stage by more than one step away from the proposal's most likely stage needs explicit visual evidence; name it in your rationale.
- Report the proposal's most likely stage and whether you agreed, in `uncertainties`.

