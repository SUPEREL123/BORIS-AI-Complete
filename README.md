# BORIS with AI

Use chat to segment and track animals, assign tracks to subjects, and save human behavior labels in a BORIS project. The desktop workflow combines **MiniMax M3 through OpenRouter**, **local YOLOE segmentation with ByteTrack IDs**, and **BORIS's native event format**.

**Create/open project → segment from chat → assign subjects → label behavior → export individuals**

[Visual walkthrough](#visual-walkthrough) · [Install on macOS](#install-on-macos) · [Run](#run) · [Tests](#tests) · [Detailed guide](BORIS-master/AI_CHAT.md)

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

## What is saved

- **Your `.boris` project:** subjects, ethogram, ordinary behavior events, track assignments, and segmentation result references. Saved results reappear when you reopen the project.
- **`ai_results/<run-id>/`:** annotated MP4, preview image, detection CSV, per-frame mask polygons, and run summary.
- **`ai_results/<run-id>/individuals/<export-id>/`:** individual MP4 and export manifest.

Keep the original videos and result folders with the project. Paths are currently absolute, so moving the files to another computer may require updating their locations. Generated videos, model weights, and local projects are git-ignored.

The current workflow supports **animal segmentation, tracking IDs, and human behavior coding**. It does not automatically recognize actions. Use BORIS's standard editor for behaviors with modifiers or coding maps.

## Install on macOS

The desktop implementation is in **`BORIS-master/`** and requires **Python 3.13**. Use separate environments for BORIS and YOLOE so their dependencies remain isolated.

```bash
# Install system dependencies if needed.
brew install uv mpv ffmpeg

# BORIS desktop runtime.
uv venv --python 3.13 BORIS-master/.venv
uv pip install --python BORIS-master/.venv/bin/python -e BORIS-master

# Local animal segmentation and tracking runtime.
uv venv --python 3.13 .venv-yoloe
uv pip install --python .venv-yoloe/bin/python \
  'ultralytics>=8.4.0' pip 'lap>=0.5.12' scipy
```

The first segmentation run downloads `yoloe-26s-seg.pt` and its text encoder. Inference uses Apple MPS when available, otherwise CPU. For custom inference/cache locations, see [the detailed guide](BORIS-master/AI_CHAT.md#inference-environment).

## Run

```bash
# Start the desktop app with AI Assistant visible.
BORIS_AI_CHAT_OPEN=1 ./BORIS-master/run_boris.command
```

On the configured demo Mac, you can also double-click **BORIS AI.app**. That local launcher is machine-specific and is not part of a fresh checkout.

The desktop chat panel reads the key entered in its password field, or `OPENROUTER_API_KEY` from the environment. It does **not** automatically load the repository's `.env` file. Chat text, project context, and result summaries go to OpenRouter; video inference stays local, and video frames/masks are not uploaded by chat.

## Tests

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=BORIS-master \
  BORIS-master/.venv/bin/python -m pytest \
  BORIS-master/tests/test_ai_assistant.py \
  BORIS-master/tests/test_chat_segmentation.py \
  BORIS-master/tests/test_animal_review_project.py -q
```

The focused suite has **13 tests** covering project-first setup, project preservation, chat/tool sequencing, process success/failure/cancellation, track assignment, source timestamps, paired states, undo, click selection, and review-window reuse. Automated provider tests use a local mock server; live MiniMax M3 and the macOS review/export flow have also been exercised.

## Repository reference

<details>
<summary>Source layout and earlier integrations</summary>

- **`BORIS-master/`** — the current desktop integration: `ai_assistant.py`, `chat_segmentation.py`, the isolated inference runner, and `animal_*` modules for project setup, human labeling, and individual export.
- **`boris/`** — an older BORIS snapshot with a setup generator. It is a separate copy of the same Python package; install one desktop snapshot, not both.
- **`BORIS_ai_agent/`** — earlier web/VLM experiments and standalone segmentation tools: `main.py`, `vlm_server.py`, `V3.py`, `V4.py`, `combined_app.py`, `local_seg_web.py`, and others.
- **`demo_project/`** — sample project and headless verification scripts.
- **`m3.1/`, `minimax_ai_comparison/`** — earlier dashboard and model-comparison material.
- **`docs/screenshots/`** — actual application captures used by this walkthrough.

Additional entry points:

```bash
# Earlier agent web UI.
(cd BORIS_ai_agent && python main.py)

# Existing segmentation CLI, from an environment with BORIS installed.
python -m boris.segmentation_cli --help

# Existing segmentation tests.
python BORIS-master/tests/run_segmentation_tests.py
```

Shared credentials were removed from the current source. Previously committed credentials remain in Git history and need revocation by their owner. Use your own key for new work.

</details>

BORIS is developed upstream by [Olivier Friard and contributors](https://github.com/olivierfriard/BORIS). See the upstream [user guide](https://www.boris.unito.it/user_guide/) and the [AI workflow guide](BORIS-master/AI_CHAT.md) for more detail.
