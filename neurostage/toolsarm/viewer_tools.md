## Rules
- Your only tools are the slide tools below and `submit_staging`. There is no shell, file access or internet.
- Do not try to identify the donor. Judge only what you see and measure.
- **View budget:** at most **30 views per slide** and 120 in total. Every image-returning call (overview, view, zoom, view_slide, hotspots, artifact_check, grey_matter, cohort_stats) costs one view; each result tells you how many you have used. Text-only tools (info, slide_summary, burden_by_compartment) are free.
- If you would rather not give an opinion on something, say so explicitly in the report (`"refused": true` plus reason) rather than silently skipping it.

## The viewer (tools)
- `info(bid)`: region, stain, size in µm. Free.
- `overview(bid)`: whole slide in colour with a blue 0–1 fractional coordinate grid.
- `view(bid, x0, y0, x1, y1, enhance=1)`: zoom into a box given in fractions 0–1 of slide width/height (top-left origin). Native resolution is 0.50 µm/px (20×); a box ~0.01 wide on a ~29 mm slide is ~300 µm at full resolution. Images are ≤1024 px with a scale bar.
- **Contrast boost** (`enhance=1`, recommended): one fixed mapping for all slides of the same stain, so staining darkness is comparable across views, slides and regions; blank glass stays white. It also darkens unstained background and can make myelinated fibres look thread-like.

## Dedicated neuropathology tools
These come from a local pipeline built for this cohort. They are measurements, not diagnoses; use them to decide where to look and to compare slides, and confirm with your own eyes.
- `slide_summary(bid)`: QC metrics, and **marker burden** (% of tissue area in each chromogen's colour family, measured at 8 µm/px) for both markers, with its **percentile among the cohort's slides of the same stain and region**, plus the top regions of interest. In this pipeline m1/m2 are: AT stain m1 = AT8, m2 = pTDP-43; I6 stain m1 = 6E10, m2 = Iba1. AT8 burden is validated against lab HALO quantification (within-region Spearman 0.90), 6E10 moderately (0.70); pTDP-43 and Iba1 are unvalidated.
- `burden_by_compartment(bid)`: the same burdens split into predicted grey vs white matter (U-Net segmentation). Free.
- `hotspots(bid, marker, n)`: the densest 0.5 mm neighbourhoods of a marker, with positions and an overview image.
- `zoom(bid, cx, cy, fov_um, overlay)`: square crop centred on (cx, cy) fractions, field of view in µm (100–20000).
- `view_slide(bid, box, overlay)`: a slide or box with an overlay: `m1`/`m2` marker heat, `tissue`, `fold`, `holes`, `pen`, `focus`, `rois`.
- `grey_matter(bid)`: predicted grey/white matter map.
- `artifact_check(bid)`: folds, pen, holes and blur, located.
- `cohort_stats(metric, group_by)`: distribution of a metric across the cohort's slides (box/strip chart).

