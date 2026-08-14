# Walking Action Detection with YOLOE

This directory contains tools for detecting walking actions using the YOLOE model.

## Files

- `detect_walking.py` - Main walking detection script for videos and images
- `test_walking_detection.py` - Test script for quick validation

## Requirements

- Python 3.12+
- YOLOE model (`yoloe-26l-seg.pt`)
- OpenCV
- NumPy

## Usage

### 1. Detect Walking in a Video

```bash
python detect_walking.py path/to/your/video.mp4
```

This will:
- Process the video
- Draw bounding boxes around detected walking persons
- Save the output to `video_walking_detected.mp4`

### 2. Detect Walking in an Image

```bash
python detect_walking.py path/to/your/image.jpg --image
```

### 3. Test with Webcam

```bash
python test_walking_detection.py --webcam
```

Press 'q' to quit the webcam test.

### 4. Test with Image File

```bash
python test_walking_detection.py --image path/to/your/image.jpg
```

## Advanced Options

### Change Confidence Threshold

```bash
python detect_walking.py video.mp4 --conf 0.7
```

### Limit Number of Frames (for testing)

```bash
python detect_walking.py video.mp4 --max-frames 100
```

### Disable Preview Window

```bash
python detect_walking.py video.mp4 --no-preview
```

### Specify Custom Model

```bash
python detect_walking.py video.mp4 --model path/to/custom_model.pt
```

## Output

The detection results include:
- Bounding boxes around detected persons
- Confidence scores
- Segmentation masks (if available)
- Walking status text

## How It Works

1. The script loads the YOLOE model
2. For each frame, it runs inference to detect persons
3. It filters detections based on:
   - Confidence threshold (default: 0.5)
   - Bounding box area (filters too small or too large)
4. It draws bounding boxes and masks on the output
5. It displays walking status in real-time

## Customization

You can modify the walking detection criteria in `detect_walking.py`:

```python
# Change confidence threshold
CONF_THRESHOLD = 0.5

# Change bounding box area limits
MIN_BBOX_AREA = 1000
MAX_BBOX_AREA = 100000
```

## Notes

- The YOLOE model detects persons (COCO class 0)
- Walking detection is based on person presence and size
- For more sophisticated gait analysis, you may need additional processing

## Troubleshooting

**Model not found**: Make sure `yoloe-26l-seg.pt` is in the `BORIS_ai_agent` directory.

**No detections**: Try lowering the confidence threshold with `--conf 0.3`

**Slow performance**: Use `--max-frames` to test with fewer frames first.
