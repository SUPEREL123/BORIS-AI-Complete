# YOLOE Segmentation Integration

BORIS can run [YOLOE](https://docs.ultralytics.com/models/yoloe/) video
segmentation on a media file directly from the observation window and
auto-load the result into player #1.

Inference never runs inside the BORIS process. The GUI only starts an
isolated Python process (`.venv-yoloe`) that runs the same runner used
by the AI chat, so a crash or missing dependency in torch/ultralytics
can no longer take down BORIS.

## User flow

1. Open **Observations → New observation** (or edit an existing one).
2. Add a media file as usual (`.mov`, `.mp4`, ...).
3. Click **Segment video** in the media toolbar.
4. If the observation has multiple media files, pick which one to segment.
5. Enter the classes to detect (comma-separated, e.g. `panda, person, dog`).
6. Pick the confidence threshold (0.0 – 1.0).
7. Confirm. A modal progress dialog appears with a **Cancel** button.
8. When YOLOE finishes, the observation launches automatically and the
   segmented video plays in player #1.

Before the job starts, BORIS checks that the isolated inference
environment can import `ultralytics`, `torch` and `cv2`. If not, it
shows an error dialog instead of starting the job.

## Output location

Segmented videos are saved to a unique run directory:

```
<project_folder>/segmented/<observation_id>_<hex>/annotated.mp4
```

If the project hasn't been saved yet, the output goes to BORIS's temp
directory instead.

## Project persistence

The segmented video path is stored under the observation's `media_info`
in the `.boris` project file:

```python
pj["observations"][obs_id]["media_info"]["segmented_videos"] = [
    "/path/to/segmented/annotated.mp4",
    ...
]
```

When you reopen an observation, BORIS checks which saved segmented
videos still exist on disk and aren't already in the media list, and
offers to add them back.

Observations are written to the project file as soon as they are saved
or started, so a newly created observation is not lost if BORIS closes.

## Configuration

### Inference interpreter

The job runs with, in order:

1. `BORIS_YOLO_PYTHON` (must point to an existing executable), else
2. `<repo>/.venv-yoloe/bin/python`, else
3. the interpreter running BORIS.

The working directory (model/encoder cache) is `BORIS_YOLO_CACHE`,
defaulting to `<repo>/.yoloe-cache`.

### Model path

By default the job uses:

```
BORIS_AI_agent/yoloe-26l-seg.pt
```

If that file is missing, the runner downloads `yoloe-26s-seg.pt` into
the cache instead. You can override the model via **File → Preferences
→ FFmpeg tab → YOLOE model path**, or with the `model_path` job key.

### Confidence threshold

The user picks the confidence threshold per-segmentation run via a
dialog. The default is `0.15` (see `cfg.YOLOE_DEFAULT_CONFIDENCE`).

## Architecture

### `boris/segmentation.py`

- **`build_job(...)`** — validates prompts and builds the JSON job dict.
- **`run_directory(...)`** — creates a unique output directory per run.
- **`check_inference_runtime()`** — verifies the isolated interpreter
  can import the ML stack (never imports it in the GUI process).
- **`SegmentationController(QObject)`** — starts a `SegmentationProcess`
  and re-emits `progress(int, str)`, `finished_result(str)`, `failed(str)`.
- **`BatchSegmentationController(QObject)`** — chains jobs, moving each
  output to `<output_path>.mp4`.

### `boris/chat_segmentation.py`

- **`SegmentationProcess(QProcess)`** — runs
  `chat_segmentation_runner.py` in the isolated interpreter, sends the
  job as one JSON line on stdin and parses `BORIS_JOB` lines from stdout
  (`progress` / `result` / `error`). API-key environment variables are
  stripped before launch.

### `boris/observation.py`

- **`pbStartSegmentation`** — toolbar button (added programmatically so
  the auto-generated `observation_ui.py` stays untouched).
- **`pbStartSegmentation_clicked()`** — main handler: picks media, asks
  for classes / confidence, checks the runtime, starts the controller.
- **`_on_segmentation_complete()`** — validates output, removes original,
  persists path, auto-launches observation.
- **`_pick_media_for_segmentation()`** — multi-media picker.
- **`_ask_classes()`** — class input dialog.
- **`_ask_confidence()`** — confidence threshold picker.
- **`_resolve_segmentation_output_path()`** — output path computation.
- **`_remove_media_by_path()`** — removes a media row by absolute path.

### `boris/segmentation_cli.py`

Command-line entry point running the same isolated runner:

```bash
python -m boris.segmentation_cli --video input.mp4 --output out.mp4 --classes "panda,person"
python -m boris.segmentation_cli --video-dir videos/ --output-dir out/ --classes dog
```

### `boris/config.py`

- **`YOLOE_DEFAULT_MODEL_FILENAME`** — bundled model filename.
- **`YOLOE_DEFAULT_CONFIDENCE`** — default confidence threshold.
- **`YOLOE_OUTPUT_SUBDIR`** — output directory name.
- **`YOLOE_SUPPORTED_OUTPUT_FORMATS`** — tuple of supported extensions.
- **`YOLOE_DEFAULT_OUTPUT_FORMAT`** — default output extension.

### `boris/config_file.py`

- Reads/writes `yoloe_model_path` in `~/.boris`.

### `boris/core.py`

- **`yoloe_model_path`** attribute on `MainWindow`.

### `boris/preferences.py`

- Adds a **YOLOE model path** field to the FFmpeg tab (programmatically).

### `boris/observation_operations.py`

- Passes `yoloe_model_path` to the observation window.
- Offers to re-load saved segmented videos when editing an observation.
- Aborts observation setup with an error dialog if the video player
  could not be created (instead of continuing with a missing player).

## Dependencies

The isolated environment needs:

- `ultralytics` (for YOLOE), `torch`, `opencv-python`, `lap`
- `ffprobe` (for progress estimation; falls back gracefully if missing)

The main BORIS environment needs none of these. See `AI_CHAT.md` for
the setup commands for `.venv-yoloe`.

## Testing

```bash
pytest tests/test_segmentation.py
```

The tests cover job building, path resolution, signal exposure,
cancellation, and error handling without requiring the actual YOLOE
model or ultralytics. One test asserts the GUI process never imports
`torch` or `ultralytics`.

## Logging

The segmentation lifecycle is logged via Python's standard `logging`
module:

- `logging.info` when segmentation starts and finishes.
- `logging.error` when segmentation fails.
- `logging.warning` when a saved segmented video can't be re-loaded.

Check the BORIS log file for details if something goes wrong.
