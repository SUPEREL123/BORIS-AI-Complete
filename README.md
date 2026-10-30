# BORIS with AI — Animal Behaviour Observation + LLM Video Analysis

A working tree combining the upstream [BORIS](https://github.com/olivierfriard/boris)
behaviour-observation application with a set of AI agents that add
YOLOE video segmentation, VLM (vision-language model) video understanding,
and an LLM chat assistant that can drive the BORIS GUI.

## Layout

| Path | What it is |
|---|---|
| `boris/` | Upstream BORIS source (v9.13.0) plus the AI Chat dock widget. Previously a nested git repo, now in-tree. |
| `BORIS-master/` | Upstream BORIS source (v9.15.0) with the YOLOE segmentation integration — `segmentation.py`, `segmentation_cli.py`, `segmentation_export.py` and tests. |
| `BORIS_ai_agent/` | The AI agent layer: web platforms, VLM pipelines, segmentation servers. |
| `demo_project/` | A sample `.boris` project plus headless open/verify scripts. |
| `m3.1/`, `minimax_ai_comparison/` | Dashboard HTML and MiniMax comparison notes. |
| `.env.example` | Template for the API keys the code reads. |

## Components

### AI agent layer (`BORIS_ai_agent/`)

| File | Purpose |
|---|---|
| `main.py` | Web UI that turns a plain-English description into a BORIS project setup (`.boris` file) via a Tencent HY3 preview model. |
| `vlm_server.py` | Standalone VLM server (port 5002) for single-frame animal detection + description. |
| `V3.py` | First-frame animal detection and VLM description (OpenRouter). |
| `V4.py` | Full-video VLM pipeline at a configurable FPS, with token/cost accounting. |
| `combined_app.py` | Integrated segmentation + VLM detection app (port 5004). |
| `v4_viewer.py` | Web viewer for V4 results (port 5003). |
| `local_seg_web.py` | YOLOE local segmentation web platform with progress bar and timeline. |
| `detect_walking.py` | Walking-action detection on video and images. |
| `run_yoloe_server.py`, `run_yoloe_local.py` | Standalone YOLOE segmentation entry points. |

### BORIS segmentation integration (`BORIS-master/boris/`)

- `segmentation.py` — in-app YOLOE segmentation on an observation's media
- `segmentation_cli.py` — command-line entry point
- `segmentation_export.py` — JSON/CSV metadata export
- `ai_assistant.py` — OpenRouter chat panel with tool-calling over the loaded project

See `BORIS-master/boris/SEGMENTATION_README.md` for the user flow.

## Chatbot improvements

The updated conversational assistant is in `BORIS-master/`. See
[BORIS-master/AI_CHAT.md](BORIS-master/AI_CHAT.md) for provider setup, supported
actions, privacy, and validation. Use your own API key in the panel; shared
credentials have been removed from the current source and need revocation by
their owner. The legacy `boris/` setup generator remains separate.

## Setup

```bash
# Python 3.10+ for the agent layer, 3.12+ recommended
python3 -m venv .venv
source .venv/bin/activate

# BORIS itself (PySide6 app). `boris/` and `BORIS-master/` are two snapshots
# of the same package name, so install one of them, not both:
pip install -e BORIS-master

# ...or use the uv lockfile:
uv sync --project boris

cp .env.example .env      # then fill in OPENROUTER_API_KEY
```

Large assets are **not** committed and must be obtained separately:

- `yoloe-26l-seg.pt` — YOLOE segmentation weights (~76 MB)
- `yolov8n-seg.pt`, `yolov8n-oiv7.pt` — smaller YOLO weights
- Test videos — generate or download your own; only small clips are kept

## Running

```bash
# BORIS GUI (macOS)
./BORIS-master/run_boris.command

# AI agent web platform
cd BORIS_ai_agent && python main.py

# Standalone VLM server
cd BORIS_ai_agent && python vlm_server.py

# YOLOE segmentation CLI
python -m boris.segmentation_cli --help
```

## Tests

```bash
python BORIS-master/tests/run_segmentation_tests.py
```

## Notes

- `.env` holds API keys and is git-ignored. Previously committed credentials
  remain in Git history and must be revoked by their owner.
- Media files, model weights, virtual environments and generated results are
  excluded by `.gitignore` — re-create them locally with the commands above.
