# Path-ND Copilot

A chat agent that sits next to the Path-ND Explorer slide viewer. It combines the general reasoning of
Claude (through the Claude Agent SDK) with tools that wrap the local neuropathology pipeline: QC metrics,
marker burden, slide images, a foundation-model similarity search and a grey-matter U-Net. When it talks
about a slide, it opens that slide in the viewer with the right overlay and zoom, so you see what it sees.

## Run it

```bash
cd ~/Documents/pathnd
# 1. the Explorer (slide viewer + cohort tables), port 8790
bench/.venv/bin/python foundation/explorer/server.py --port 8790 &
# 2. the copilot web app, port 8791
bench/.venv/bin/python agent/server.py --port 8791 [--model claude-opus-5-5] [--budget 2.0]
# open http://127.0.0.1:8791
```

Command-line, single question (prints the streamed answer and the tool calls):

```bash
bench/.venv/bin/python agent/copilot.py "Which DLPFC slides have the highest AT8 burden?"
```

The API key is read at runtime from `pathnd/api.key` by `core.load_api_key()` (only if
`ANTHROPIC_API_KEY` is not already set). It is never printed or logged.

Tests (no API calls): `CUDA_VISIBLE_DEVICES= bench/.venv/bin/python -m pytest -q agent/tests`

## Architecture

```
browser  http://127.0.0.1:8791
 ├─ left:  <iframe> Explorer (127.0.0.1:8790)  ◄── postMessage {type:"view", bid, box, overlay}
 │                                             ──► postMessage {type:"explorer-route", bid}  ("viewing S…")
 └─ right: chat  ── POST /api/ask (SSE) ──┐      ◄── GET /api/viewer-events (SSE of core.BUS)
                                           │
agent/server.py (starlette + uvicorn)      │
  one CopilotSession per browser session ◄─┘
     └─ worker task owns a ClaudeSDKClient  ── spawns the Claude Code CLI (no built-in tools)
            └─ in-process MCP server "pathnd" (agent/tools/*) ── core.viewer() → core.BUS
```

- `agent/core.py`: shared helpers for all tools (slide table without donor fields, cohort, maps,
  pixel reading, result blocks, `scrub()`, the viewer event bus).
- `agent/tools/*.py`: tool modules, each exporting `TOOLS`. `agent/tools/__init__.py` is the registry:
  it imports `cohort`, `vision`, `search_tools`, `segment_tools` into `ALL_TOOLS` (skipping, with a
  warning, any that fail to import; asserting unique names). `copilot.load_tools()` returns `ALL_TOOLS`.
- `agent/copilot.py`: `make_server()`, `make_options()`, the system prompt, `EventMapper` (SDK messages to
  UI events) and `CopilotSession` (multi-turn; `ask(text, viewing=None)` yields
  `text_delta`, `tool_use`, `tool_result`, `image`, `error`, `done` events).
  Tool images are captured at the source by wrapping each tool handler, so the UI shows exactly the
  images Claude was given.
- `agent/server.py`: `GET /`, `POST /api/ask` (SSE), `GET /api/viewer-events` (SSE), `POST /api/reset`.
- `agent/static/`: the page (`index.html`, `app.js`, `app.css`), no external CDNs.
- `foundation/explorer/static/index.html` has a small, backwards-compatible `message` handler: a parent
  page on a loopback origin can open a slide, set the overlay (`tissue, fold, holes, pen, focus, m1, m2,
  rois`; unknown names such as `gm` leave overlays as they are; `none` clears them) and zoom to a box.
  It also reports the slide being viewed back to the parent, which the chat sends with each question.

Agent configuration (`make_options`):

| setting | value | why |
|---|---|---|
| `tools` | `[]` | no Bash, Read, Write, web or other built-in tools |
| `allowed_tools` | each `mcp__pathnd__<tool>` | only our tools run, without prompts |
| `permission_mode` | `dontAsk` | anything not pre-approved is denied, never asked |
| `setting_sources` | `[]`, `strict_mcp_config=True`, `plugins=[]` | no CLAUDE.md, user settings, other MCP servers or plugins |
| `cwd` | `$TMPDIR/pathnd-copilot` | neutral directory, no project memory |
| `max_turns`, `max_budget_usd` | 30, 2.0 (`--budget`) | bounded cost per conversation |
| `include_partial_messages` | `True` | streamed text |

## Tools

13 tools, generated from the registry `agent/tools/__init__.py` (`ALL_TOOLS`, unique names). All are read-only. Coordinates are always fractions 0..1 of slide width/height, origin top-left. m1/m2 are % of tissue area in the marker's chromogen colour family (not cell counts): AT stain m1 = AT8 tau (validated vs HALO, rho 0.90), m2 = pTDP-43 (UNVALIDATED, 0.31); I6 stain m1 = 6E10 amyloid (validated, 0.70), m2 = Iba1 microglia (UNVALIDATED, 0.42).

| module | tool | arguments (required in bold) | purpose |
|---|---|---|---|
| `cohort` | `list_slides` | region, stain, flagged_only, sort_by, descending, limit | list/filter/rank slides with QC numbers, marker burdens and flags |
| `cohort` | `slide_summary` | **bid** | one slide: QC vs proposed thresholds, flags, markers (with validation status), ROIs, scan info |
| `cohort` | `cohort_stats` | **metric**, group_by | one metric across the cohort by region / stain / region x stain, with a box-strip chart |
| `cohort` | `read_report` | **name** | read a pipeline markdown report (validation, calibration, intake, normalisation, retrieval, about, segmentation; ad_vs_control is deliberately not exposed because it relates burden to clinical staging) |
| `cohort` | `compare_slides` | **bids** | 2-6 slides side by side: table plus thumbnail contact sheet |
| `vision` | `view_slide` | **bid**, box, max_px, overlay | a slide or box as an image with optional overlay (QC masks, focus, m1/m2 heat, ROIs); moves the viewer |
| `vision` | `zoom` | **bid**, **cx**, **cy**, fov_um, overlay | square field of view (100-20000 um) centred on a point, native resolution when possible; moves the viewer |
| `vision` | `hotspots` | **bid**, **marker**, n | densest ~0.5 mm neighbourhoods of m1 or m2, with an overview image |
| `vision` | `artifact_check` | **bid** | largest folds, pen marks and holes as boxes with mm2, blurriest focus samples, overview image |
| `search_tools` | `find_similar` | **bid**, **fx**, **fy**, k, same_stain, region | NeuroFM tiles from other brains that look like a point, with a contact sheet |
| `search_tools` | `similar_tissue_summary` | **bid**, **fx**, **fy**, k | region / layer / stain distribution of NeuroFM neighbours of a point (weak evidence) |
| `segment_tools` | `grey_matter` | **bid** | grey vs white matter segmentation (U-Net, 16 um/px) with areas, image and cross-validated Dice |
| `segment_tools` | `burden_by_compartment` | **bid** | m1/m2 burden split into grey-matter vs white-matter tissue |

`grey_matter` and `burden_by_compartment` return a "still training" error for slides without an out-of-fold prediction in `foundation/segment/pred/` until the final model `gm_unet.pt` exists.

Check every tool end to end (no API calls): `CUDA_VISIBLE_DEVICES= bench/.venv/bin/python agent/tests/smoke_all_tools.py`.

## Privacy design

- Tools see slides only through blind ids (`S001348`). `core.slides()` drops donor and S3 columns once;
  `core.scrub()` removes clinical/donor keys and redacts SEA-AD case names in every tool result, every
  viewer event and the streamed text.
- No tool reads `neurostage/sealed/` or any clinical field (ADNC, Braak, Thal, CERAD, cognition, age, sex,
  APOE). The system prompt tells the model it has no clinical data and must not infer identity or diagnosis.
- The model gets no file-system, shell or web tools, so it cannot read anything outside the tools.
- Images sent to the model are small JPEGs (at most 1024 px). Derived images and numbers go to the
  Anthropic API; raw slides stay on this machine (allowed under the DUA as confirmed on 2026-12-05).
- Both servers bind 127.0.0.1 only. The Explorer accepts view commands only from loopback origins.

## Validation status the agent reports

AT8 (ρ 0.90) and 6E10 (ρ 0.70) burdens are validated against lab HALO (within-region Spearman).
pTDP-43 (0.31) and Iba1 (0.42) are unvalidated and are labelled so. QC thresholds are proposed, not calibrated.

## Cost

Each question runs several model turns, and tool images add input tokens. Expect roughly a few cents to
tens of cents per question with Opus, depending on how many images the agent looks at. The SDK's
`max_budget_usd` (`--budget`, default 2.0) and `max_turns` (30) cap spending; whether the SDK applies the
budget per answer or per conversation, and whether its reported `total_cost_usd` is per answer or cumulative,
is to be confirmed in the end-to-end run. The chat footer shows the cost as reported. "New chat" ends the conversation and its CLI process.
