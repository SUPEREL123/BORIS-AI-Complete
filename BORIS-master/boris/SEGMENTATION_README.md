# YOLOE Segmentation Integration

BORIS can run [YOLOE](https://docs.ultralytics.com/models/yoloe/) video
segmentation on a media file directly from the observation window and
auto-load the result into player #1.

## User flow

1. Open **Observations → New observation** (or edit an existing one).
2. Add a media file as usual.
3. Click **Start segmentation** in the media toolbar.
4. If the observation has multiple media files, pick which one to segment.
5. Enter the classes to detect (comma-separated, e.g. `panda, person, dog`).
6. Pick the output format (`.avi` or `.mp4`).
7. Pick the confidence threshold (0.0 – 1.0).
8. Confirm. A modal progress dialog appears with a **Cancel** button.
9. When YOLOE finishes, the observation launches automatically and the
   segmented video plays in player #1.

## Output location

Segmented videos are saved to:

```
<project_folder>/segmented/<observation_id><ext>
```

If the project hasn't been saved yet, the output goes to BORIS's temp
directory instead.

## Project persistence

The segmented video path is stored under the observation's `media_info`
in the `.boris` project file:

```python
pj["observations"][obs_id]["media_info"]["segmented_videos"] = [
    "/path/to/segmented.avi",
    ...
]
```

When you reopen an observation, BORIS checks which saved segmented
videos still exist on disk and aren't already in the media list, and
offers to add them back.

## Configuration

### Model path

By default the worker uses:

```
BORIS_ai_agent/yoloe-26l-seg.pt
```

You can override this via **File → Preferences → FFmpeg tab → YOLOE
model path**. Leave empty to use the bundled default.

### Confidence threshold

The user picks the confidence threshold per-segmentation run via a
dialog. The default is `0.15` (see `cfg.YOLOE_DEFAULT_CONFIDENCE`).

### Output format

The user picks `.avi` or `.mp4` per-segmentation run via a dialog.
The default is `.avi` (see `cfg.YOLOE_DEFAULT_OUTPUT_FORMAT`).

## Architecture

### `boris/segmentation.py`

- **`SegmentationWorker(QObject)`** — runs YOLOE in a background thread.
  Emits `progress(int, str)`, `finished(str)`, `failed(str)` signals.
- **`run_segmentation_in_thread(...)`** — convenience helper that wires
  the worker into a `QThread` and starts it.

### `boris/observation.py`

- **`pbStartSegmentation`** — toolbar button (added programmatically so
  the auto-generated `observation_ui.py` stays untouched).
- **`pbStartSegmentation_clicked()`** — main handler: picks media, asks
  for classes / format / confidence, shows progress dialog, runs worker.
- **`_on_segmentation_complete()`** — validates output, removes original,
  persists path, auto-launches observation.
- **`_pick_media_for_segmentation()`** — multi-media picker.
- **`_ask_classes()`** — class input dialog.
- **`_ask_output_format()`** — output format picker.
- **`_ask_confidence()`** — confidence threshold picker.
- **`_resolve_segmentation_output_path()`** — output path computation.
- **`_remove_media_by_path()`** — removes a media row by absolute path.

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

## Model

By default the worker uses:

```
BORIS_ai_agent/yoloe-26l-seg.pt
```

To use a different model, set the path in **File → Preferences** or
pass `model_path=` to `SegmentationWorker`.

## Dependencies

- `ultralytics` (for `YOLOE`)
- `ffprobe` (for progress estimation; falls back gracefully if missing)

If `ultralytics` is not installed, the user gets a clear error message
instructing them to run `pip install ultralytics`.

## Testing

```bash
pytest tests/test_segmentation.py
```

The tests cover path resolution, signal exposure, cancellation, and
error handling without requiring the actual YOLOE model or ultralytics
to be installed.

## Logging

The segmentation lifecycle is logged via Python's standard `logging`
module:

- `logging.info` when segmentation starts and finishes.
- `logging.error` when segmentation fails.
- `logging.warning` when a saved segmented video can't be re-loaded.

Check the BORIS log file for details if something goes wrong.
