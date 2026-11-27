# BORIS AI chat

This implementation lives in `BORIS-master/`; `boris/` is an older, separate
snapshot with a setup generator, not this conversational assistant.

Open **Help > AI Assistant**. Choose **OpenRouter**, enter a tool-capable model
ID (default `minimax/minimax-m3`) and your own API key. The key is held only for
the app session; alternatively export `OPENROUTER_API_KEY` before launching.
The repository's `.env` file is not automatically loaded by this desktop panel.

Try:

> Create a project named Elephant study with subjects E1 and E2. Add walking
> and resting as state behaviors, with keys w and r.

Then:

> What subjects and behaviors are in this project?

Chat text and project setup are sent to OpenRouter. Attaching media sends its
local path, not its bytes; the chatbot does not watch or analyze the video.
Provider charges apply. Save project changes through **Project > Save**.

The assistant supports conversational replies, project creation when blank,
adding behaviors and subjects, creating media observations, and explicitly
requested event logging. Existing projects cannot be replaced through chat,
and behaviors referenced by recorded events cannot be removed. Close an active
observation before editing through chat. Open playback using BORIS's menus.
The local Ollama option needs a running server and a tool-capable installed
model; change the model field to match its installed name.

Network requests run in background threads. Every tool call receives a result,
including invalid calls, and the model can continue through up to eight tool
rounds. Project edits are validated on a copy before being applied. If the
project changes during a request, its tool calls are rejected. Wait for the
current request (60-second network timeout) before closing the app.

Validation:

```sh
QT_QPA_PLATFORM=offscreen PYTHONPATH=BORIS-master python -m pytest BORIS-master/tests/test_ai_assistant.py -q
```

The automated tests use a local mock provider. MiniMax M3 through OpenRouter
was also verified live in the Mac desktop app: project creation with two subjects
and two state behaviors, followed by a Chinese-language project edit. Previously committed shared keys must be revoked
by their owner; removing them from the current source does not revoke them or
remove them from Git history.

## Animal segmentation and tracking from chat

Select a local video with the paperclip, drag and drop it, or paste its absolute
path into **Video path**. A video already in the current BORIS project is also
available to the assistant. Create or open a saved BORIS project first.

Example commands:

- "Segment elephants in this video with tracking IDs."
- "Segment dolphins from 10 to 20 seconds with confidence 0.35."
- "Try cats and dogs with IDs on this clip."
- "Show the last segmentation result again."

The assistant translates animal category names into short English prompts for
YOLOE. Segmentation covers **animals and tracking IDs only**. It does not infer
actions or automatically create BORIS behavior events; see *AI behavior
suggestions* below for the optional, human-reviewed step. IDs can fragment or
switch during overlap/occlusion; the number of track IDs is not the number of
individual animals. Predictions need human review.

A separate local process runs YOLOE with ByteTrack. Progress and a Cancel button
appear in chat. Each successful job opens a review player with play/pause and
scrubbing; **Review video + IDs** reopens a completed run without recomputation.
The player also offers **Open MP4**, **Open original**, and **Results folder**.
Inference and export do not block the Qt main thread.

Every run has a unique folder under the repository's ignored `ai_results/`:
`annotated.mp4` (H.264, silent), `preview.jpg`, `detections.csv`, `masks.jsonl`,
and `summary.json`. Source timestamps are retained in metadata. Output is capped
at 960 pixels wide and 15 fps; source files are preserved. The 30-minute job
limit stops stalled runs. Cancellation/failure never publishes a completed
result or reuses an old output. Result references are saved in the project and restored when that project is reopened.

### Inference environment

Use a separate environment to keep Torch/Ultralytics out of BORIS's pinned Qt
and NumPy runtime:

```sh
uv venv --python 3.13 .venv-yoloe
uv pip install --python .venv-yoloe/bin/python 'ultralytics>=8.4.0' pip 'lap>=0.5.12' scipy
```

The app looks for `.venv-yoloe/bin/python` in the repository, then its parent.
Set `BORIS_YOLO_PYTHON` for another executable. FFmpeg must be on `PATH`.
The default model is `yoloe-26s-seg.pt`; its first run downloads the model and
text encoder. It uses Apple MPS when available and otherwise CPU.
`BORIS_YOLO_CACHE` sets the model/encoder working directory. By default it uses
`.yoloe-cache/`, or reuses the parent workspace's prototype encoder when present.
Only local video paths selected by the user or present in the project can be
processed. API credentials are excluded from the inference process environment.
The chatbot receives job metadata, not video frames or masks.

Tests:

```sh
QT_QPA_PLATFORM=offscreen PYTHONPATH=BORIS-master python -m pytest BORIS-master/tests/test_ai_assistant.py BORIS-master/tests/test_chat_segmentation.py -q
```

Verified live on macOS: a MiniMax M3 chat request processed the eight-second
online elephant sample, opened the embedded review player, and played the
annotated H.264 MP4 with masks and track IDs. All 120 sampled frames were
processed. Overlapping animals produced fragmented tracks; the exported ID
count is explicitly not presented as an animal count. Seven automated tests
cover validation, process success/failure/cancellation, and asynchronous chat
tool sequencing, in addition to the chatbot project-edit regressions.

## Project-first animal labeling

The AI launcher now asks you to **Create or open a BORIS project** at startup.
Enter a project name and file path, optionally subject names and state behavior
codes separated by commas. Existing project files are never overwritten by the
creation form. A saved project is required before chat tools run. The
**Create / open project** button can switch projects after pending labels or
exports are finished.

After chat segmentation completes, the original source video is linked to a
BORIS observation, and the labeling window opens:

1. Click a visible animal mask or choose its track ID.
2. Choose a subject and click **Assign track → subject**. Add a subject if needed.
3. Choose a behavior, or add a Point/State behavior.
4. For a point behavior, use **Log point now**. For a state, use **Start state**,
   move/play to its end, and use **Stop state + save**.
5. Inspect saved events in the table; double-click a row to seek to it.
   **Undo last review label** removes only the last label created by this review.
6. **Open original observation in BORIS** opens the original source in the normal
   BORIS coding interface, with those events already present.

These are human labels saved as standard BORIS events, not AI-inferred actions.
State boundaries are saved together, and duplicate/overlapping intervals are
rejected. Simple Point/State behaviors are supported in this reviewer; use
BORIS's standard editor for behaviors with modifiers or coding maps. Do not
simultaneously edit the same observation in both players.

Assignments, result references and review provenance are stored under each
observation's `ai animal reviews` metadata. Completed results are restored when
the project is reopened, provided their files remain available. The original
source uses its own timestamps and FPS, including when segmentation covers a
subinterval or downsampled output. Existing multi-media or offset observations
are preserved; review creates a separate source observation when necessary.
Project writes are atomic. Labels and assignments save automatically, including
other current in-memory project edits. Keep project/result/source files together
when moving work between computers; paths are currently absolute.

### Exporting an individual

Assign the chosen animal's track IDs to a subject, review the assignments, then
select **Individual crop** or **Masked individual (black background)** and click
**Export assigned individual**. Multiple fragments assigned to the same subject
are included. The export uses original video pixels, not the colored overlay.
It keeps the review clip's frame rate and duration, with blank frames when the
subject is not detected. Masked MP4s use a black background, not alpha/transparency;
exports are silent. `manifest.json` records the selected subject, IDs and source
interval alongside the MP4. A track ID still does not prove a biological identity.

### AI behavior suggestions (after segmentation)

This ports the V4 viewer's idea (YOLOE crop → vision model "[animal] [action]")
onto tracked BORIS results. In the labeling window click **Suggest behaviors (AI)**,
or ask in chat: "What are the tracked foxes doing?" (`suggest_animal_behaviors`).

1. A local step crops each track from the **original** frames, about one crop per
   second, max 200 images, using that track's mask box plus 15% padding. If any
   tracks are assigned to subjects, only those tracks are used. Crops stay in
   `ai_results/<run>/actions/<id>/` with `manifest.json`.
2. After you confirm, each crop is sent to OpenRouter with your panel API key.
   The model must pick a code from the project ethogram (Point/State behaviors
   without modifiers) or `unknown`. The default model is
   `mistralai/mistral-small-3.2-24b-instruct`; override it with `BORIS_VLM_MODEL`.
   Four requests run in parallel, with retries on rate limits. The inference
   subprocess still never receives the key.
3. Consecutive same-behavior samples per track merge into intervals. A State
   interval ends one sample after its last match, clipped to the clip. A Point
   event uses the first match. These are stored as `ai_action_suggestions` in
   the review metadata, **not** as events. While you play the video, a card
   under the player shows the suggestion for the selected track at the current
   timestamp, with a crop thumbnail and **Accept this**. The line beside
   **Suggest behaviors (AI)** only says how many are left to review.
4. **Details…** opens the full table: times, status, the model's free-text
   description, crop count/failures, tokens, cost, and **Open crops folder**.
   From there, use **Accept selected**, **Accept all pending for track**, or
   **Reject selected**. Assign the track to a subject first. Accepted rows go
   through the same validation as manual labels (overlap, range, pairing).
   Their event comment reads `AI-suggested (<model>), human-accepted; …`, so
   they can be filtered in BORIS. **Undo last review label** also reverts an
   accepted suggestion to pending.

A single frame per second cannot see motion, so treat suggestions as a
first pass that needs review. Add behaviors to the ethogram first; unmatched
crops appear as `unknown` and cannot be accepted.


Validation of the labeling integration: 13 tests passed, covering startup gating,
project-file preservation, save/reload, frame/timestamp conversion, paired states,
overlap rejection, undo, hit testing, and reusing an existing review window.
The live macOS check created a demo project, assigned a track to Elephant_A,
saved a walking interval, displayed its START/STOP rows in native BORIS, reopened
its saved review, and exported the assigned individual's crop. Native BORIS
project reload and integrity checks reported no issues. Both crop and masked
export paths were exercised on the original elephant sample. Automated UI
harnesses can set `BORIS_AI_SKIP_PROJECT_SETUP=1`; ordinary launches ask for a
project before work begins.
