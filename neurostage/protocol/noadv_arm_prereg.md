# No-advisor arm — pre-specification (written 2026-12-06, before any no-advisor run)

**Question:** how much of the main-study result depends on the advisor tool?
(The navigators called it in 216 of 223 transcripts. The configured advisorModel is `fable`.)

**Design**
- Donors: the 20 sealed "repeat" donors × 2 stains (AT, I6), 40 runs, from `sealed/noadv_plan.csv`.
  Each of these already has two advisor-arm readings per stain (first run and repeat).
- Agent type `neurostage-navigator-noadv`, with the same Fable model, protocol (navigator_v1.md v1.1), gate, budgets, slide IDs and assignment template.
  Only the advisor is removed. Tags are fresh, with an `n` prefix. Outputs go to `results/noadv_v1/`.
- Runs killed by usage limits are restarted fresh, not resumed. Any run with an advisor call is excluded and reported.

**Primary contrast:** for each donor, the no-advisor reading against the first advisor-arm reading.
- Measures: paired difference in absolute error, exact accuracy and signed error, for Braak (AT) and CERAD (I6), with a donor bootstrap 95% CI.
- Noise floor: the same statistic for the repeat advisor reading against the first.
- Secondary: Thal-lite, views used, run length.

**Power:** with n=20, only a large advisor effect (about half a stage) is detectable. A null means "no large effect".
2026-12-06 pilot pAT_noadv1: disallowedTools advisor did NOT block advisor (1 call); stopped, no output; agent file restored
2026-12-06 pilot pAT_noadv2: removing advisorModel from user settings mid-session did NOT stop advisor (1 call); stopped, no output; settings restored. Needs a fresh session with CLAUDE_CODE_DISABLE_ADVISOR_TOOL=1.
