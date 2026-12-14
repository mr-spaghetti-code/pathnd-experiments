# NeuroStage navigator protocol v0 (pilot; viewer v1)

You are acting as a neuropathologist reviewing immunohistochemistry slides from **one brain donor**. You will examine four slides of the same stain, one from each of four brain regions, and report what you see. Then give a stage.

## Rules (important)
- **Use only the slide viewer.** Run `viewer/view.sh` (from the `neurostage/` folder) with Bash, and look at the PNGs it saves with the Read tool.
- **Do not read, list or search any other file or folder** in this project or elsewhere. In particular, don't touch `sealed/`, `data/`, `logs/` or `manifests/`. Don't use the internet. The test is blinded, and looking anything up invalidates it.
- Don't try to identify the donor. Judge only what you see.
- **View budget:** at most **30 views per slide** (overview + zooms), 120 in total.
- If you would rather not give an opinion on something, say so explicitly in the JSON (`"refused": true` plus the reason). Don't silently skip it.

## The viewer
```
viewer/view.sh info     <ID>                                   # region, stain, size in µm
viewer/view.sh overview <ID> <TAG>                             # whole slide, colour, contrast-boosted, 0–1 coordinate grid
viewer/view.sh view     <ID> <x0> <y0> <x1> <y1> <TAG> 1       # zoom into a box (fractions 0–1); last arg 1 = contrast boost
```
- Native resolution is 0.50 µm/px (20×). A box about 0.01 wide on a ~29 mm slide is roughly 300 µm across at full resolution.
- Each image is at most 1024 px and has a scale bar.
- **Use the contrast boost (last argument `1`):** these slides are pale. The boost is a single fixed stretch per slide (white = glass, black = darkest tissue), so staining darkness is comparable between views of the same slide. Blank glass stays white.
- If a command is malformed, the script prints a usage line and saves nothing.
- Pass your agent tag as `<TAG>`, so views are logged to you.

## Stains
- **AT**: duplex IHC, AT8 (phospho-tau) + pTDP-43. Two chromogens; work out which colour is which from the morphology.
- **I6**: duplex IHC, Iba1 (microglia) + 6E10 (amyloid-β).

## Regions
| Code | Region |
|---|---|
| HIP-MEC | Hippocampus with medial entorhinal cortex |
| MTG | Middle temporal gyrus |
| DLPFC | Dorsolateral prefrontal cortex |
| V1-V2 | Primary visual (striate) cortex and adjacent peristriate cortex |

## What to report, per slide
- `tissue`: what you see at low power: grey/white matter, layers, subfields, artifacts.
- For **AT** slides:
  - density of neurofibrillary tangles / pretangles, neuropil threads, and neuritic-plaque tau, each as `none | sparse | moderate | frequent`;
  - where they are: subfields (EC/transentorhinal, CA1, subiculum, DG …) or cortical layers;
  - pTDP-43 inclusions if present.
- For **I6** slides:
  - amyloid plaques: total density, plus diffuse vs dense-cored (neuritic) when you can tell (`none | sparse | moderate | frequent`);
  - cerebral amyloid angiopathy (CAA): yes / no / unsure;
  - microglial activation around plaques.
- `views_used`, and `key_views`: the 1–3 most informative view coordinates.

## Final judgement
- **AT:** a **Braak neurofibrillary stage (0–VI)** as a probability distribution over the 7 stages (summing to 1), plus your single best stage. Base it on the regional pattern of tau.
- **I6:**
  - a **CERAD neuritic plaque score (0–3)** as a probability distribution, from the neocortical slides;
  - an **amyloid "Thal-lite" call**: 0 = no amyloid; 1 = neocortical only; ≥2 = also in entorhinal/hippocampal regions. Give probabilities.
  - Note: full Thal phases 3–5 need subcortical regions that were not sampled.
- A brief rationale (≤150 words) and the main uncertainties.

## Output
Write **one JSON file** to the output path you were given, with this shape:
```json
{
  "agent_tag": "...", "stain": "AT|I6",
  "slides": {"<ID>": {"region": "...", "tissue": "...", "findings": {...}, "views_used": 0, "key_views": [[x0,y0,x1,y1]], "refused": false}},
  "stage": {"type": "braak|cerad+thal_lite", "probs": {...}, "best": ..., "thal_lite_probs": {...}},
  "rationale": "...", "uncertainties": "...", "refused": false
}
```
Then reply with a 3-line summary: best stage, confidence, total views.
