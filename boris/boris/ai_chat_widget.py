# -*- coding: utf-8 -*-

"""
AI Chat Widget for BORIS
Provides an AI-powered chat interface to generate BORIS project setups from plain English descriptions.
"""

import json
import os
import re
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PySide6.QtCore import Qt, QThread, Signal, QSize
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QTextEdit, 
    QLineEdit, QPushButton, QDockWidget, QMessageBox
)

# Import AI agent functions from main.py
ROOT = Path(__file__).resolve().parent.parent
BORIS_OUTPUT_FILE = ROOT / "AI_agent.boris"
TENCENT_HY3_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def normalize_name(value: str) -> str:
    """Normalize project name."""
    return re.sub(r"[^a-zA-Z0-9_\-]+", "_", value).strip("_") or "project"


def infer_project_name(prompt: str) -> str:
    """Infer project name from prompt."""
    cleaned = re.sub(r"\s+", " ", prompt).strip()
    if not cleaned:
        return "BORIS_Project"
    first_sentence = cleaned.split(".")[0].strip()
    if not first_sentence:
        return "BORIS_Project"

    stopwords = {
        "a", "an", "and", "are", "button", "for", "from", "in", "into", "is", "of", "on",
        "there", "the", "to", "with"
    }
    words = [w for w in re.split(r"[^a-zA-Z0-9]+", first_sentence) if w]
    filtered_words = [w for w in words if w.lower() not in stopwords]
    return "_".join(filtered_words[:6]) or "BORIS_Project"


def infer_subjects(prompt: str) -> List[Dict[str, Any]]:
    """Infer subjects from prompt."""
    lower_prompt = prompt.lower()

    if re.search(r"\bmouse(s)?\b", lower_prompt):
        subject_label = "Mouse"
    elif re.search(r"\brabbit(s)?\b", lower_prompt):
        subject_label = "Rabbit"
    elif re.search(r"\bcat(s)?\b", lower_prompt):
        subject_label = "Cat"
    elif re.search(r"\bdog(s)?\b", lower_prompt):
        subject_label = "Dog"
    else:
        subject_label = "Subject"

    button_actions = re.findall(r"button\s*[\'\"]?([a-zA-Z0-9])[\'\"]?\s*(?:for|->)?\s*([a-zA-Z]+)", prompt)
    if button_actions:
        return [
            {
                "key": key.lower(),
                "name": f"{subject_label}_{index + 1}",
                "description": action.lower()
            }
            for index, (key, action) in enumerate(button_actions[:4])
        ]

    return [
        {
            "key": "e",
            "name": f"{subject_label}_01",
            "description": ""
        }
    ]


def infer_behaviors(prompt: str) -> List[str]:
    """Infer behaviors from prompt."""
    behavior_keywords = [
        "eat", "sleep", "rest", "run", "jump", "play", "walk", "talk",
        "look", "hide", "drink", "sing", "dance", "fight", "climb"
    ]
    matches = []
    for keyword in behavior_keywords:
        if re.search(rf"\b{keyword}\b", prompt, re.IGNORECASE):
            matches.append(keyword)

    if matches:
        return [match.capitalize() for match in matches[:6]]

    return ["Behavior_01"]


def normalize_boris_output(data: Optional[Dict[str, Any]], prompt: str) -> Dict[str, Any]:
    """Normalize BORIS output data."""
    if not isinstance(data, dict):
        data = {}

    subjects_conf = data.get("subjects_conf")
    if isinstance(subjects_conf, dict):
        normalized_subjects = {}
        for index, subject in subjects_conf.items():
            if isinstance(subject, dict):
                normalized_subjects[str(index)] = {
                    "key": str(subject.get("key") or "a"),
                    "name": str(subject.get("name") or "rabbit"),
                    "description": str(subject.get("description") or "")
                }
            else:
                normalized_subjects[str(index)] = {"key": "a", "name": "rabbit", "description": ""}
    else:
        normalized_subjects = {"0": {"key": "a", "name": "rabbit", "description": ""}}

    return {
        "time_format": data.get("time_format") or "hh:mm:ss",
        "project_date": data.get("project_date") or datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "project_name": data.get("project_name") or infer_project_name(prompt),
        "project_description": data.get("project_description") or "",
        "project_format_version": data.get("project_format_version") or "7.0",
        "subjects_conf": normalized_subjects,
        "behaviors_conf": {},
        "observations": {},
        "behavioral_categories": [],
        "behavioral_categories_config": {},
        "independent_variables": {},
        "coding_map": {},
        "behaviors_coding_map": [],
        "converters": {}
    }


def build_fallback_boris(prompt: str) -> Dict[str, Any]:
    """Build fallback BORIS structure."""
    subjects = infer_subjects(prompt)
    subjects_conf = {}
    for index, subject in enumerate(subjects):
        subjects_conf[str(index)] = {
            "key": str(subject.get("key") or "e"),
            "name": str(subject.get("name") or f"Subject_{index + 1}"),
            "description": str(subject.get("description") or "")
        }

    return {
        "time_format": "hh:mm:ss",
        "project_date": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "project_name": infer_project_name(prompt),
        "project_description": "",
        "project_format_version": "7.0",
        "subjects_conf": subjects_conf,
        "behaviors_conf": {},
        "observations": {},
        "behavioral_categories": [],
        "behavioral_categories_config": {},
        "independent_variables": {},
        "coding_map": {},
        "behaviors_coding_map": [],
        "converters": {}
    }


def extract_json_object(text: Optional[str]) -> Optional[Dict[str, Any]]:
    """Extract JSON object from text."""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`\n")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        return None
    return None


def call_tencent_hy3_preview(prompt: str, api_key: Optional[str] = None) -> Optional[str]:
    """Call Tencent HY3-preview API."""
    key = api_key or TENCENT_HY3_API_KEY
    if not key:
        return None

    example_json = '{"time_format": "hh:mm:ss", "project_date": "2026-07-10T21:08:47", "project_name": "fsdaafd", "project_description": "", "project_format_version": "7.0", "subjects_conf": {"0": {"key": "a", "name": "rabbit", "description": "eat"}}, "behaviors_conf": {}, "observations": {}, "behavioral_categories": [], "behavioral_categories_config": {}, "independent_variables": {}, "coding_map": {}, "behaviors_coding_map": [], "converters": {}}'

    payload = {
        "model": "tencent/hy3-preview",
        "messages": [
            {
                "role": "system",
                "content": "Return ONLY valid JSON matching the BORIS setup schema exactly."
            },
            {
                "role": "user",
                "content": (
                    "Convert this plain-English setup into BORIS JSON. "
                    f"Use this exact format: {example_json}. "
                    "Do not add extra keys, commentary, or markdown. "
                    f"Prompt: {prompt}"
                )
            }
        ],
        "temperature": 0.1,
        "stream": False
    }

    endpoint = f"{OPENROUTER_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json"
    }

    try:
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=25) as response:
            data = json.loads(response.read().decode("utf-8"))
            content = None
            if isinstance(data, dict):
                choices = data.get("choices") or []
                if choices:
                    message = choices[0].get("message", {})
                    content = message.get("content") or message.get("text")
                if content is None and data.get("data"):
                    content = data["data"]
            if isinstance(content, list):
                content = content[0] if content else None
            if isinstance(content, dict):
                return json.dumps(content)
            if isinstance(content, str):
                return content.strip()
    except Exception:
        return None

    return None


def generate_boris_setup(prompt: str, api_key: Optional[str] = None) -> Tuple[Dict[str, Any], str]:
    """Generate BORIS setup from prompt."""
    ai_text = call_tencent_hy3_preview(prompt, api_key)
    parsed = extract_json_object(ai_text)
    if parsed is not None:
        normalized = normalize_boris_output(parsed, prompt)
        prompt_lower = prompt.lower()
        if "rabbit" in prompt_lower:
            return normalized, "ai"
        if isinstance(normalized.get("subjects_conf"), dict):
            for subject in normalized["subjects_conf"].values():
                if isinstance(subject, dict):
                    text = " ".join([str(subject.get("name") or ""), str(subject.get("description") or "")]).lower()
                    if "rabbit" in text and "rabbit" not in prompt_lower:
                        return build_fallback_boris(prompt), "fallback"
        return normalized, "ai"

    fallback = build_fallback_boris(prompt)
    return fallback, "fallback"


class AIChatWorker(QThread):
    """Worker thread for AI API calls."""
    finished = Signal(dict, str)
    error = Signal(str)

    def __init__(self, prompt: str, api_key: Optional[str] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.prompt = prompt
        self.api_key = api_key

    def run(self):
        try:
            boris_json, mode = generate_boris_setup(self.prompt, self.api_key)
            self.finished.emit(boris_json, mode)
        except Exception as e:
            self.error.emit(str(e))


class AIChatWidget(QWidget):
    """AI Chat widget for BORIS."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setupUi()
        self.worker: Optional[AIChatWorker] = None

    def setupUi(self):
        """Set up the UI."""
        self.setObjectName("AIChatWidget")
        self.resize(400, 500)

        self.verticalLayout = QVBoxLayout(self)
        self.verticalLayout.setSpacing(6)
        self.verticalLayout.setContentsMargins(9, 9, 9, 9)

        # Label
        self.label = QLabel(self)
        self.label.setText("Describe your observation setup in plain English:")
        self.verticalLayout.addWidget(self.label)

        # Prompt text edit
        self.textEditPrompt = QTextEdit(self)
        self.textEditPrompt.setMinimumHeight(100)
        self.textEditPrompt.setPlaceholderText(
            "Example: Create a study for rabbits eating and sleeping. "
            "There are two rabbits, and I want to log eating and resting behavior."
        )
        self.verticalLayout.addWidget(self.textEditPrompt)

        # API key line edit
        self.lineEditApiKey = QLineEdit(self)
        self.lineEditApiKey.setPlaceholderText(
            "Optional: Paste your API key (leave empty to use default)"
        )
        self.lineEditApiKey.setEchoMode(QLineEdit.Password)
        self.verticalLayout.addWidget(self.lineEditApiKey)

        # Generate button
        self.pushButtonGenerate = QPushButton(self)
        self.pushButtonGenerate.setText("Generate BORIS Setup")
        self.pushButtonGenerate.clicked.connect(self.on_generate_clicked)
        self.verticalLayout.addWidget(self.pushButtonGenerate)

        # Status label
        self.labelStatus = QLabel(self)
        self.labelStatus.setText("")
        self.labelStatus.setWordWrap(True)
        self.verticalLayout.addWidget(self.labelStatus)

        # Output label
        self.labelOutput = QLabel(self)
        self.labelOutput.setText("Generated BORIS structure:")
        self.verticalLayout.addWidget(self.labelOutput)

        # Output text edit
        self.textEditOutput = QTextEdit(self)
        self.textEditOutput.setReadOnly(True)
        self.textEditOutput.setMinimumHeight(150)
        self.textEditOutput.setPlaceholderText("Your generated BORIS structure will appear here...")
        self.verticalLayout.addWidget(self.textEditOutput)

        # Save button
        self.pushButtonSave = QPushButton(self)
        self.pushButtonSave.setText("Save to AI_agent.boris")
        self.pushButtonSave.clicked.connect(self.on_save_clicked)
        self.verticalLayout.addWidget(self.pushButtonSave)

    def on_generate_clicked(self):
        """Handle generate button click."""
        prompt = self.textEditPrompt.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "Input Error", "Please describe your setup in plain English.")
            return

        api_key = self.lineEditApiKey.text().strip() or None

        # Disable UI during generation
        self.pushButtonGenerate.setEnabled(False)
        self.labelStatus.setText("Generating...")

        # Start worker thread
        self.worker = AIChatWorker(prompt, api_key, self)
        self.worker.finished.connect(self.on_generation_finished)
        self.worker.error.connect(self.on_generation_error)
        self.worker.start()

    def on_generation_finished(self, boris_json: Dict[str, Any], mode: str):
        """Handle generation completion."""
        self.pushButtonGenerate.setEnabled(True)
        
        output_text = json.dumps(boris_json, ensure_ascii=False, indent=2)
        self.textEditOutput.setPlainText(output_text)

        note = "Using Tencent HY3-preview when configured." if mode == "ai" else "Falling back to local BORIS template generation."
        self.labelStatus.setText(f"Mode: {mode}. {note}")

    def on_generation_error(self, error_msg: str):
        """Handle generation error."""
        self.pushButtonGenerate.setEnabled(True)
        self.labelStatus.setText(f"Error: {error_msg}")
        self.textEditOutput.setPlainText(f"Error: {error_msg}")

    def on_save_clicked(self):
        """Handle save button click."""
        output_text = self.textEditOutput.toPlainText()
        if not output_text or output_text == "Your generated BORIS structure will appear here...":
            QMessageBox.warning(self, "Save Error", "No output to save. Generate first.")
            return

        try:
            with BORIS_OUTPUT_FILE.open("w", encoding="utf-8") as handle:
                handle.write(output_text)
            QMessageBox.information(self, "Save Success", f"Saved to {BORIS_OUTPUT_FILE}")
            self.labelStatus.setText(f"Saved to {BORIS_OUTPUT_FILE}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Failed to save: {e}")
            self.labelStatus.setText(f"Save error: {e}")


class AIDockWidget(QDockWidget):
    """Dock widget wrapper for AIChatWidget."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__("AI Chat", parent)
        self.setObjectName("AIDockWidget")
        self.setAllowedAreas(Qt.AllDockWidgetAreas)
        
        self.ai_chat_widget = AIChatWidget(self)
        self.setWidget(self.ai_chat_widget)
        
        # Set minimum size
        self.setMinimumSize(QSize(400, 500))