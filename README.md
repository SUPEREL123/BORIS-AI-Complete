<div align="center">

# BORIS with AI

**Chat-driven animal segmentation, tracking, and behavior labeling — built on [BORIS](https://github.com/olivierfriard/BORIS)**

Describe what to segment in plain language, get tracked animals with masks, assign
them to subjects, label behavior, and export individuals — all saved to a native
BORIS project.

![Python](https://img.shields.io/badge/python-3.13-blue)
![Platform](https://img.shields.io/badge/platform-macos-lightgrey)
![GUI](https://img.shields.io/badge/GUI-PySide6-informational)
![LLM](https://img.shields.io/badge/LLM-MiniMax_M3_via_OpenRouter-7c3aed)
![Vision](https://img.shields.io/badge/Vision-YOLOE_+_ByteTrack-22c55e)
![License](https://img.shields.io/badge/license-GPL--3.0_(upstream_BORIS)-red)

[Visual walkthrough](#visual-walkthrough) · [Quick start](#quick-start) · [How it works](#how-it-works) · [AI behavior suggestions](#ai-behavior-suggestions) · [Repository layout](#repository-layout) · [Detailed guide](BORIS-master/AI_CHAT.md)

</div>

---

## What it does

| Step | What happens | Where |
|------|-------------|-------|
| **1. Project first** | Create or open a `.boris` project with subjects and an ethogram | Desktop app |
| **2. Segment from chat** | "Segment elephants in this video with tracking IDs" runs local YOLOE segmentation with ByteTrack IDs — video never leaves your machine | `chat_segmentation.py` |
| **3. Review & assign** | Pause, click an animal's mask, assign its track ID to a subject (e.g. `id:1` → `Elephant_A`) | `animal_label_review.py` |
| **4. Label behavior** | Log state and point events in the same player; saved automatically to the project | Desktop app |
| **5. AI suggestions** | Track crops are sent to a vision model, which proposes behaviors from your ethogram — you accept or reject each one | `ai_assistant.py` |
| **6. Continue in BORIS** | Open the observation in native BORIS with all events already present, or export an individual crop/masked MP4 | Desktop app |

Video inference is **fully local** (YOLOE + ByteTrack on Apple MPS or CPU). Only
short text prompts and low-rate track crops go to the LLM/VLM provider you configure
with your own key. Segmented results auto-play and AI behavior suggestions run
automatically after each segmentation.

```mermaid
flowchart LR
    A["Chat command"] --> B["YOLOE segmentation<br/>+ ByteTrack IDs (local)"]
    B --> C["Review window<br/>masks + track IDs"]
    C --> D["Assign track → subject"]
    C --> E["AI behavior suggestions<br/>(VLM, human-accepted)"]
    D --> F["Behavior events<br/>(state / point)"]
    E --> F
    F --> G["Native BORIS project<br/>(.boris)"]
    D --> H["Export individual<br/>crop / masked MP4"]
```

## Visual walkthrough

These screenshots come from the running macOS app using a short elephant video. The example walking interval was entered manually; YOLOE supplies masks and track IDs, not behavior labels. Click any screenshot to view it at full size.

### 1. Create or open a project

The app asks for a project before you begin. Enter a **Project name** and choose the `.boris` file location. Optionally enter comma-separated subjects, such as `Elephant_A, Elephant_B`, and state behaviors, such as `walking, resting`. Click **Create project**, or **Open existing project…** to continue saved work.

![Project setup with a project name, save location, elephant subjects, and walking/resting behaviors](docs/screenshots/01-project-setup.jpg)

*The behaviors entered here are state events. You can add point events later in the labeling window.*

### 2. Ask chat to segment the video

In **AI Assistant**, choose **OpenRouter**, enter your own API key, and use model ID `minimax/minimax-m3`. The key lasts for the current app session. Select a video with **📎**, drag it onto chat, or paste its absolute path into **Video path**.

Then send:

> Segment elephants in this video with tracking IDs. Process all 8 seconds.

<a href="docs/screenshots/02-chat-command.jpg"><img src="docs/screenshots/02-chat-command.jpg" alt="AI Assistant showing the OpenRouter provider, MiniMax M3 model, video path, and an animal-tracking chat command; API key field is empty" width="560"></a>

*The chat panel is undocked here for readability; the same controls appear docked in the main window. The screenshot deliberately contains no API key.*

Processing runs locally with progress and a **Cancel segmentation** button. The review window opens when the annotated video is ready. For another animal, change the category name in your command—for example, `dolphins`, `cats`, or `dogs`.

<details>
<summary>Get the elephant sample used in these screenshots</summary>

The source is Cloudinary's public [elephant sample MP4](https://res.cloudinary.com/demo/video/upload/elephants.mp4). On macOS, these commands download it to Downloads and create an eight-second sample containing the herd:

```bash
curl -fL https://res.cloudinary.com/demo/video/upload/elephants.mp4 \
  -o "$HOME/Downloads/elephants-original.mp4"

ffmpeg -ss 10 -i "$HOME/Downloads/elephants-original.mp4" \
  -t 8 -an -vf 'scale=960:-2,fps=15' -c:v libx264 -crf 20 \
  "$HOME/Downloads/elephants-tracking-sample.mp4"
```

Choose `elephants-tracking-sample.mp4` in the app. The screenshot file paths are examples from the demo machine; select your own local file.

</details>

### 3. Assign a tracked animal to a subject

Pause or scrub through the annotated video. Click an animal's mask, or choose its ID in **Track**. Select a **Subject**, then click **Assign track → subject**. In this example, `id:1` is assigned to `Elephant_A`.

![Animal masks and track IDs in the reviewer, with track 1 assigned to Elephant_A](docs/screenshots/03-assign-track.jpg)

Use **Add subject…** if needed. If one animal has several fragmented IDs, you can assign those fragments to the same subject after reviewing them. IDs can switch when animals overlap or disappear, so a track ID alone does not establish an animal's identity.

### 4. Label behavior in the same player

Choose a behavior from the ethogram, or use **Add behavior…**.

- **State event:** seek to the beginning and click **Start state**; play or seek to the end, then click **Stop state + save**.
- **Point event:** seek to the event and click **Log point now**.

![Reviewer showing a manually saved walking interval for Elephant_A, starting at 2.000 seconds and stopping at 4.000 seconds](docs/screenshots/04-label-behavior.jpg)

*Here, the demonstration interval is 2–4 seconds. Both boundaries are saved together using the original video's timestamps.*

Assignments and completed labels save automatically to the project. **Cancel start** discards an unfinished interval; **Undo last review label** removes the last label made in this review. Double-click a saved event row to seek to its time.

### 5. Continue in native BORIS

Click **Open original observation in BORIS**. The original source video opens in BORIS's normal coding interface, with your subjects, ethogram, and saved events already present.

![BORIS native observation showing saved event rows at two and four seconds for Elephant_A](docs/screenshots/05-native-boris-events.jpg)

*These are ordinary BORIS events, with review provenance in their comments. On this macOS build, original-video playback opens in a separate MPV window. Close the active observation before returning to the tracked-animal labeling window.*

### 6. Extract an individual

In the reviewer, select a track assigned to the subject you want. Choose **Individual crop** or **Masked individual (black background)**, then click **Export assigned individual**.

![The exported eight-second individual crop opened in QuickTime Player](docs/screenshots/06-individual-export.jpg)

Exports use the original video pixels, without the colored segmentation overlay. All track fragments assigned to that subject are included. A rectangular crop can include neighboring animals; choose the masked option to remove pixels outside the selected masks.

The exported MP4 is silent and keeps the reviewed interval's duration, including blank frames when the subject is not detected. Masked MP4s use a black background, not transparency. A `manifest.json` records the subject, track IDs, and source interval alongside the video.

## AI behavior suggestions

After segmentation, the labeling window can propose behaviors automatically. Click **Suggest behaviors (AI)** or ask in chat: *"What are the tracked foxes doing?"*

1. A local step crops each track from the **original** frames (about one crop per second, max 200 images) using the track's mask box plus 15% padding.
2. After you confirm, each crop is sent to OpenRouter with **your** panel API key. The model must pick a code from the project ethogram or `unknown`. Default model: `mistralai/mistral-small-3.2-24b-instruct` (override with `BORIS_VLM_MODEL`). The inference subprocess never receives the key.
3. Same-behavior samples merge into intervals and appear as **pending suggestions** — never as events. While the video plays, a card under the player shows the suggestion for the selected track, with a crop thumbnail and **Accept this**.
4. **Details…** opens the full table (times, status, model description, tokens, cost). Use **Accept selected**, **Accept all pending for track**, or **Reject selected**. Accepted rows pass the same validation as manual labels and carry the comment `AI-suggested (<model>), human-accepted`, so they can be filtered in BORIS.

A single frame per second cannot see motion, so treat suggestions as a first pass that needs review. Unmatched crops appear as `unknown` and cannot be accepted.

## What is saved

- **Your `.boris` project:** subjects, ethogram, ordinary behavior events, track assignments, and segmentation result references. Saved results reappear when you reopen the project.
- **`ai_results/<run-id>/`:** annotated MP4, preview image, detection CSV, per-frame mask polygons, and run summary.
- **`ai_results/<run-id>/individuals/<export-id>/`:** individual MP4 and export manifest.

Keep the original videos and result folders with the project. Paths are currently absolute, so moving the files to another computer may require updating their locations. Generated videos, model weights, and local projects are git-ignored.

The current workflow supports **animal segmentation, tracking IDs, and human behavior coding**. It does not automatically recognize actions on its own — AI suggestions are proposals that a human accepts. Use BORIS's standard editor for behaviors with modifiers or coding maps.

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

The first segmentation run downloads `yoloe-26s-seg.pt` and its text encoder. Inference uses Apple MPS when available, otherwise CPU. For custom inference/cache locations, see [the detailed guide](BORIS-master/AI_CHAT.md#inference-environment).

The desktop chat panel reads the key entered in its password field, or `OPENROUTER_API_KEY` from the environment. It does **not** automatically load the repository's `.env` file. Chat text, project context, and result summaries go to OpenRouter; video inference stays local, and video frames/masks are not uploaded by chat.

Copy `.env.example` to `.env` and add your own OpenRouter key if you prefer environment-based configuration. No keys are included in this repository; credentials previously committed to Git history have been removed from the current source and must be revoked by their owner.

## Tests

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=BORIS-master \
  BORIS-master/.venv/bin/python -m pytest \
  BORIS-master/tests/test_ai_assistant.py \
  BORIS-master/tests/test_chat_segmentation.py \
  BORIS-master/tests/test_animal_review_project.py -q
```

The focused suite covers project-first setup, project preservation, chat/tool sequencing, process success/failure/cancellation, track assignment, source timestamps, paired states, overlap rejection, undo, click selection, and review-window reuse. Automated provider tests use a local mock server; live MiniMax M3 and the macOS review/export flow have also been exercised manually.

## Repository layout

| Path | Contents |
|------|----------|
| `BORIS-master/` | **Current desktop integration** — `ai_assistant.py`, `chat_segmentation.py`, isolated inference runner, and `animal_*` modules for project setup, human labeling, and individual export. Install this one. |
| `boris/` | Older BORIS snapshot with a setup generator. A separate copy of the same package — install one desktop snapshot, not both. |
| `BORIS_ai_agent/` | Earlier web/VLM experiments and standalone segmentation tools (`main.py`, `vlm_server.py`, `V3.py`, `V4.py`, `combined_app.py`, `local_seg_web.py`). |
| `demo_project/` | Sample project and headless verification scripts. |
| `m3.1/`, `minimax_ai_comparison/` | Earlier dashboard and model-comparison material. |
| `docs/screenshots/` | Actual application captures used by the walkthrough. |

Additional entry points:

```bash
# Earlier agent web UI
(cd BORIS_ai_agent && python main.py)

# Segmentation CLI, from an environment with BORIS installed
python -m boris.segmentation_cli --help

# Segmentation tests
python BORIS-master/tests/run_segmentation_tests.py
```

## Credits

BORIS is developed upstream by [Olivier Friard and contributors](https://github.com/olivierfriard/BORIS) and licensed GPL-3.0. See the upstream [user guide](https://www.boris.unito.it/user_guide/) and the [AI workflow guide](BORIS-master/AI_CHAT.md) for more detail.

Segmentation and tracking use [YOLOE](https://docs.ultralytics.com/models/yoloe/) and ByteTrack via [Ultralytics](https://github.com/ultralytics/ultralytics). Language and vision features use [OpenRouter](https://openrouter.ai/) models (MiniMax M3, Mistral Small 3.2).
