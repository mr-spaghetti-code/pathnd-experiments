## Output
Call `submit_staging` once with `report` set to this object (use **integer keys as strings** for the probabilities):
```json
{
  "chromogen_assignment": "which colour is which, and why",
  "slides": {"<ID>": {"region": "...", "tissue": "...", "findings": {...}, "views_used": 0, "key_views": [[0.1,0.2,0.12,0.22]], "refused": false}},
  "stage": {"type": "braak" | "cerad+thal_lite", "probs": {"0": 0.0, "...": 0.0}, "best": 0,
            "thal_lite_probs": {"0": 0.0, "1": 0.0, "2": 0.0}, "thal_lite_best": 0},
  "rationale": "...", "uncertainties": "...", "refused": false, "viewer_problems": "..."
}
```
For AT, omit `thal_lite_probs` and `thal_lite_best`. If it is rejected as malformed, fix it and call again. Then reply with a 3-line summary: best stage, confidence, total views.
