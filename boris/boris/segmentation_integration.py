import subprocess
import sys
from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QMessageBox


def run_panda_segmentation(self):
    """Run the panda segmentation helper from the BORIS_ai_agent folder."""
    workspace_root = Path(__file__).resolve().parents[2]
    ai_agent_dir = workspace_root / "BORIS_ai_agent"
    script_path = ai_agent_dir / "panda_segmentation.py"
    model_path = ai_agent_dir / "yoloe-26l-seg.pt"

    if not script_path.exists():
        QMessageBox.critical(self, "BORIS", f"Segmentation script not found:\n{script_path}")
        return

    if not model_path.exists():
        QMessageBox.critical(self, "BORIS", f"Segmentation model not found:\n{model_path}")
        return

    video_file, _ = QFileDialog.getOpenFileName(
        self,
        "Select a video file",
        str(workspace_root),
        "Video files (*.mp4 *.mov *.avi *.mkv *.mpg *.mpeg)",
    )
    if not video_file:
        return

    default_output_dir = ai_agent_dir / "segmented_video"
    output_dir = QFileDialog.getExistingDirectory(self, "Select an output folder", str(default_output_dir))
    if not output_dir:
        output_dir = str(default_output_dir)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        str(script_path),
        "--video",
        video_file,
        "--output-dir",
        str(output_path),
        "--model",
        str(model_path),
    ]

    QMessageBox.information(self, "BORIS", f"Running panda segmentation on:\n{video_file}\n\nThis may take a few minutes.")

    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    except Exception as exc:  # pragma: no cover - UI fallback
        QMessageBox.critical(self, "BORIS", f"Failed to start segmentation:\n{exc}")
        return

    if completed.returncode != 0:
        error_text = (completed.stderr or completed.stdout or "Unknown error").strip()
        QMessageBox.critical(self, "BORIS", f"Segmentation failed.\n\n{error_text}")
        return

    QMessageBox.information(self, "BORIS", f"Segmentation completed.\n\nOutput folder:\n{output_path}")
