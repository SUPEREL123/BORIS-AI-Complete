"""
Export segmentation metadata to JSON or CSV.

Useful for downstream analysis: which videos were segmented, with what
classes, when, and where the output files live.
"""

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def collect_segmentation_records(pj: dict) -> list[dict[str, Any]]:
    """
    Walk the project dict and collect one record per segmented video.

    Each record contains:
        - observation_id
        - segmented_path (absolute or relative, as stored)
        - project_path (the .boris file path, if available)
    """
    records: list[dict[str, Any]] = []
    observations = pj.get("observations") or pj.get("OBSERVATIONS") or {}
    project_path = pj.get("project_path", "")

    for obs_id, obs in observations.items():
        media_info = obs.get("media_info") or obs.get("MEDIA_INFO") or {}
        segmented_list = media_info.get("segmented_videos", [])
        for seg_path in segmented_list:
            records.append({
                "observation_id": obs_id,
                "segmented_path": seg_path,
                "project_path": project_path,
            })
    return records


def export_to_json(records: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Write records to a JSON file. Returns the output path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "exported_at": datetime.now().isoformat(),
        "record_count": len(records),
        "records": records,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info(f"Exported {len(records)} segmentation record(s) to {output_path}")
    return output_path


def export_to_csv(records: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Write records to a CSV file. Returns the output path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["observation_id", "segmented_path", "project_path"]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({k: record.get(k, "") for k in fieldnames})

    logger.info(f"Exported {len(records)} segmentation record(s) to {output_path}")
    return output_path


def export_segmentation_metadata(
    pj: dict,
    output_path: str | Path,
    fmt: str | None = None,
) -> Path:
    """
    Convenience: collect records from the project and export them.

    Format is inferred from the file extension if not provided.
    Supported: .json, .csv.
    """
    output_path = Path(output_path)
    if fmt is None:
        fmt = output_path.suffix.lstrip(".").lower()

    records = collect_segmentation_records(pj)

    if fmt == "json":
        return export_to_json(records, output_path)
    if fmt == "csv":
        return export_to_csv(records, output_path)
    raise ValueError(f"Unsupported export format: {fmt!r}. Use 'json' or 'csv'.")
