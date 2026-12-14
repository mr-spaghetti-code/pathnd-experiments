# NeuroStage tools arm: pre-registration (written 2026-12-07, before any sealed tools-arm run)

## Question
Does Fable 5.2 stage AD neuropathology better from the slides when it also has dedicated neuropath tools
(marker burden with cohort percentiles, hotspots, marker heat overlays, grey/white matter segmentation, QC)
than with the slide viewer alone?

## Arms (same harness: Claude Agent SDK, `claude-fable-5-2`, no built-in tools, no advisor, no settings)
- **plain**: `info`, `overview`, `view`. Same renderer, contrast boost and grid as the v1 navigator.
- **tools**: plain plus `slide_summary`, `burden_by_compartment`, `hotspots`, `zoom`, `view_slide` (marker/QC
  overlays), `grey_matter`, `artifact_check`, `cohort_stats`.
- Prompt: navigator protocol v1.1 with only the Rules/viewer section swapped (`toolsarm/viewer_<arm>.md`) and the
  output delivered through a validating `submit_staging` tool. The view budget is unchanged: 30 per slide and 120 in total.
  Every image-returning call counts as a view.
- **Blinding:**
  - Tools accept only the run's four slide IDs.
  - No tool returns donor, clinical or stage data. `read_report`, `list_slides`, `compare_slides` and
    `find_similar` are excluded, and scan date is stripped from `slide_summary`.
  - Cohort percentiles are label-free.
  - Grey matter: 497/632 run slides use out-of-fold U-Net maps. The rest use the final model, which was trained on
    HALO grey-matter polygons (anatomy only, no stage information).

## Primary endpoint
Braak (AT runs, sealed donors): paired difference in mean |error| between **tools** and **plain**, with a
95% CI from 2,000 donor bootstrap resamples. Tools "help" if the CI excludes 0 below zero.

## Secondary endpoints
- CERAD and Thal-lite (I6 runs), the same paired contrast.
- Tools vs navigator v1, which differs in harness and had a Fable advisor, so it is reported as a reference only.
- Tools vs burden-LOO: a leave-one-donor-out multinomial LR on the same m1/m2 burdens, with no LLM.
  Its sealed scores were computed before any run, because it costs nothing: Braak MAE 0.41, CERAD 0.69, Thal-lite 0.24.
  It is supervised; the LLM arms are not.
- Exact accuracy, within-1, Spearman, p(true), cost per run, views per run.
- Failures: a run that never submits is scored as the majority class with p(true)=0 and is reported.

## Analysis
Run `toolsarm/score_arms.py --group sealed`. One run per donor × stain per arm. The prompt and toolset are frozen
after the dev-reserve pilot. Any change after a sealed run starts means restarting the arm and reporting both.

## Pilot (dev_reserve donors only; plumbing and cost; no accuracy claims)
Tags mAT_37755c and mI6_6a9c81, both arms.
