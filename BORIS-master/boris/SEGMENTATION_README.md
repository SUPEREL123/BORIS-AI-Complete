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
6. Confirm. A modal progress dialog appears with a **Cancel** button.
7. When YOLOE finishes, the observation launches automatically and the
   segmented video plays in player #1.

## Output location

Segmented videos are saved to:

```
<project_folder>/segmented/<observation_id>.avi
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
  for classes, shows progress dialog, runs worker.
- **`_on_segmentation_complete()`** — validates output, removes original,
  persists path, auto-launches observation.
- **`_pick_media_for_segmentation()`** — multi-media picker.
- **`_ask_classes()`** — class input dialog.
- **`_resolve_segmentation_output_path()`** — output path computation.
- **`_remove_media_by_path()`** — removes a media row by absolute path.

## Model

By default the worker uses:

```
BORIS_ai_agent/yoloe-26l-seg.pt
```

To use a different model, pass `model_path=` to `SegmentationWorker`.

## Dependencies

- `ultralytics` (for `YOLOE`)
- `ffprobe` (for progress estimation; falls back gracefully if missing)

## Testing

```bash
pytest tests/test_segmentation.py
```

The tests cover path resolution, signal exposure, cancellation, and
error handling without requiring the actual YOLOE model or ultralytics
to be installed.
