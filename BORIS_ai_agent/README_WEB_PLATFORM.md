# YOLOE Web Platform

A web-based platform for video upload and YOLOE segmentation with real-time results display.

## Features

- 📁 Upload any video file
- 🦁 Specify animal name for segmentation
- 🎥 Real-time video player
- 📊 Integrated results display
- 📈 Statistics and metrics
- 🔄 Progress tracking

## How to Use

### Starting the Server

1. Navigate to the BORIS_ai_agent directory:
   ```bash
   cd "/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)/BORIS_ai_agent"
   ```

2. Run the server:
   ```bash
   uv run --active --project ../boris python run_yoloe_server.py
   ```

3. Open your browser and navigate to:
   ```
   http://localhost:8080
   ```

### Using the Platform

1. **Upload Video**: Click the "📁 Upload Video" button and select your video file
2. **Enter Animal Name**: Type the name of the animal you want to segment (e.g., "panda", "lion", "rabbit")
3. **Run Segmentation**: Click the "🚀 Run Segmentation" button
4. **View Results**: Watch the progress and view results in the integrated display

## Platform Components

### Web Interface (`yoloe_web_platform.html`)
- Video upload functionality
- Animal name input
- Progress tracking
- Video player
- Results display
- Statistics panel

### Server (`run_yoloe_server.py`)
- HTTP server on port 8080
- API endpoints for segmentation
- File handling and processing
- Status updates

## API Endpoints

### GET /
Serves the web platform HTML interface

### GET /api/health
Health check endpoint

### POST /api/segment
Starts video segmentation
- **Request Body**: JSON with `video_path` and `animal` fields
- **Response**: JSON with segmentation status and results

## Output Directory

Segmented videos are saved to:
```
BORIS_ai_agent/segmented_video/
```

## Integration with BORIS

The YOLOE web platform can be used alongside the BORIS AI chat integration:

1. Use the AI chat widget in BORIS to generate behavior coding setups
2. Use the web platform to segment videos with YOLOE
3. Combine results for comprehensive behavioral analysis

## Dependencies

- Python 3.12+
- ultralytics (for YOLOE)
- PySide6 (for BORIS integration)
- Standard library modules (http.server, json, pathlib)

## Future Enhancements

- [ ] Real YOLOE segmentation integration
- [ ] Batch video processing
- [ ] Export results to BORIS format
- [ ] Multiple animal tracking
- [ ] Custom model support
- [ ] Advanced statistics and metrics

## Troubleshooting

### Server won't start
- Check if port 8080 is already in use
- Ensure you have the correct Python environment

### Video upload fails
- Check file size limits
- Ensure video format is supported (MP4, AVI, MOV)

### Segmentation not working
- Verify YOLOE model is installed
- Check video file integrity
- Review server logs for errors

## License

Same as BORIS project (GPL-3.0)