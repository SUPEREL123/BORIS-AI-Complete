<div align="center">

# BORIS with AI

**Chat-driven animal segmentation, tracking, and behavior labeling — built on [BORIS](https://github.com/olivierfriard/BORIS)**

![Python](https://img.shields.io/badge/python-3.13-blue)
![Platform](https://img.shields.io/badge/platform-macos-lightgrey)
![GUI](https://img.shields.io/badge/GUI-PySide6-informational)
![LLM](https://img.shields.io/badge/LLM-MiniMax_M3_via_OpenRouter-7c3aed)
![Vision](https://img.shields.io/badge/Vision-YOLOE_+_ByteTrack-22c55e)
![License](https://img.shields.io/badge/license-GPL--3.0_(upstream_BORIS)-red)

[![BORIS AI demo — 52-second walkthrough](docs/demo/demo-poster.jpg)](https://github.com/SUPEREL123/BORIS-AI-Complete/raw/main/docs/demo/BORIS_AI_demo_edit.mp4)
*Click the image to play the 52-second demo video (opens in your browser's video player; download it from [`docs/demo/`](docs/demo/BORIS_AI_demo_edit.mp4))*

</div>

---

## How it works

| Step | What happens |
|------|-------------|
| **1. Project first** | Create or open a `.boris` project with subjects and an ethogram |
| **2. Segment from chat** | "Segment elephants in this video with tracking IDs" runs local YOLOE segmentation with ByteTrack IDs |
| **3. Review & assign** | Click an animal's mask, assign its track ID to a subject (e.g. `id:1` → `Elephant_A`) |
| **4. Label behavior** | Log state and point events in the same player; saved automatically to the project |
| **5. AI suggestions** | A vision model proposes behaviors from your ethogram — you accept or reject each one |
| **6. Continue in BORIS** | Open the observation in native BORIS with all events already present, or export an individual crop/masked MP4 |

Video inference is **fully local** (YOLOE + ByteTrack on Apple MPS or CPU). Only short text prompts and low-rate track crops go to the LLM/VLM provider you configure with your own key. Segmented results auto-play and AI behavior suggestions run automatically after each segmentation.

## Screenshots

**Create or open a project** — subjects and behaviors are defined up front:

![Project setup with a project name, save location, elephant subjects, and walking/resting behaviors](docs/screenshots/01-project-setup.jpg)

**Ask chat to segment** — local processing with progress and a cancel button:

<a href="docs/screenshots/02-chat-command.jpg"><img src="docs/screenshots/02-chat-command.jpg" alt="AI Assistant showing the OpenRouter provider, MiniMax M3 model, video path, and an animal-tracking chat command" width="560"></a>

**Review and assign** — click a mask, assign its track ID to a subject:

![Animal masks and track IDs in the reviewer, with track 1 assigned to Elephant_A](docs/screenshots/03-assign-track.jpg)

**Label behavior** — state and point events save to the project automatically:

![Reviewer showing a manually saved walking interval for Elephant_A, starting at 2.000 seconds and stopping at 4.000 seconds](docs/screenshots/04-label-behavior.jpg)

**Continue in native BORIS** — your events appear in the normal coding interface:

![BORIS native observation showing saved event rows at two and four seconds for Elephant_A](docs/screenshots/05-native-boris-events.jpg)

**Extract an individual** — export a crop or masked MP4 of one subject:

![The exported eight-second individual crop opened in QuickTime Player](docs/screenshots/06-individual-export.jpg)

<details>
<summary>Get the elephant sample used in these screenshots</summary>

```bash
curl -fL https://res.cloudinary.com/demo/video/upload/elephants.mp4 \
  -o "$HOME/Downloads/elephants-original.mp4"

ffmpeg -ss 10 -i "$HOME/Downloads/elephants-original.mp4" \
  -t 8 -an -vf 'scale=960:-2,fps=15' -c:v libx264 -crf 20 \
  "$HOME/Downloads/elephants-tracking-sample.mp4"
```

</details>

<details>
<summary>AI behavior suggestions in detail</summary>

After segmentation, the labeling window can propose behaviors automatically. Click **Suggest behaviors (AI)** or ask in chat: *"What are the tracked foxes doing?"*

1. A local step crops each track from the **original** frames (about one crop per second, max 200 images) using the track's mask box plus 15% padding.
2. After you confirm, each crop is sent to OpenRouter with **your** panel API key. The model must pick a code from the project ethogram or `unknown`. Default model: `mistralai/mistral-small-3.2-24b-instruct` (override with `BORIS_VLM_MODEL`). The inference subprocess never receives the key.
3. Same-behavior samples merge into intervals and appear as **pending suggestions** — never as events. While the video plays, a card under the player shows the suggestion for the selected track, with a crop thumbnail and **Accept this**.
4. **Details…** opens the full table (times, status, model description, tokens, cost). Accepted rows pass the same validation as manual labels and carry the comment `AI-suggested (<model>), human-accepted`, so they can be filtered in BORIS.

A single frame per second cannot see motion, so treat suggestions as a first pass that needs review. Unmatched crops appear as `unknown` and cannot be accepted.

</details>

## What is saved

- **Your `.boris` project:** subjects, ethogram, behavior events, track assignments, and segmentation result references.
- **`ai_results/<run-id>/`:** annotated MP4, preview image, detection CSV, per-frame mask polygons, and run summary.
- **`ai_results/<run-id>/individuals/<export-id>/`:** individual MP4 and export manifest.

Keep the original videos and result folders with the project; paths are currently absolute. Generated videos, model weights, and local projects are git-ignored.

## Quick start

Requires macOS with **Python 3.13**. Use separate environments for BORIS and YOLOE so their dependencies stay isolated.

```bash
# System dependencies (if needed)
brew install uv mpv ffmpeg

# BORIS desktop runtime
uv venv --python 3.13 BORIS-master/.venv
uv pip install --python BORIS-master/.venv/bin/python -e BORIS-master

# Local animal segmentation and tracking runtime
uv venv --python 3.13 .venv-yoloe
uv pip install --python .venv-yoloe/bin/python \
  'ultralytics>=8.4.0' pip 'lap>=0.5.12' scipy

# Start the desktop app with AI Assistant visible
BORIS_AI_CHAT_OPEN=1 ./BORIS-master/run_boris.command
```

The first segmentation run downloads `yoloe-26s-seg.pt` and its text encoder. Inference uses Apple MPS when available, otherwise CPU.

The chat panel reads the key entered in its password field, or `OPENROUTER_API_KEY` from the environment. Copy `.env.example` to `.env` if you prefer environment-based configuration. Chat text and low-rate track crops go to OpenRouter; video inference stays local, and full video frames/masks are not uploaded by chat.

## Tests

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=BORIS-master \
  BORIS-master/.venv/bin/python -m pytest \
  BORIS-master/tests/test_ai_assistant.py \
  BORIS-master/tests/test_chat_segmentation.py \
  BORIS-master/tests/test_animal_review_project.py -q
```

## Repository layout

| Path | Contents |
|------|----------|
| `BORIS-master/` | **Current desktop integration** — install this one. |
| `boris/` | Older BORIS snapshot with a setup generator — install one snapshot, not both. |
| `BORIS_ai_agent/` | Earlier web/VLM experiments and standalone segmentation tools. |
| `demo_project/` | Sample project and headless verification scripts. |
| `m3.1/`, `minimax_ai_comparison/` | Earlier dashboard and model-comparison material. |
| `docs/` | Walkthrough screenshots and the demo video. |

Full details: [AI workflow guide](BORIS-master/AI_CHAT.md).

## Credits

BORIS is developed upstream by [Olivier Friard and contributors](https://github.com/olivierfriard/BORIS) and licensed GPL-3.0 — see the [user guide](https://www.boris.unito.it/user_guide/). Segmentation and tracking use [YOLOE](https://docs.ultralytics.com/models/yoloe/) and ByteTrack via [Ultralytics](https://github.com/ultralytics/ultralytics). Language and vision features use [OpenRouter](https://openrouter.ai/) models (MiniMax M3, Mistral Small 3.2).
