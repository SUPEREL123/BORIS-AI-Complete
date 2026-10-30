"""
AI assistant docked panel for BORIS.

Talks to OpenRouter (Grok / GPT-4o / Claude / etc.) and can take actions on
the loaded project via tool-calling:
    - add_behavior:   add an entry to the ethogram
    - remove_behavior: drop an entry from the ethogram
    - add_subject:    add a row to the subjects table
    - add_observation: add a new (empty) observation

The panel slides in from the right of the main window.

SECURITY WARNING: an OpenRouter API key is hardcoded below for local
testing. REMOVE IT before committing this file to any public repo.
Replace with os.environ.get("OPENROUTER_API_KEY") for safer use.
"""

import datetime as dt
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import (
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from . import config as cfg
from . import menu_options

# ---------------------------------------------------------------------------
# API configuration
# ---------------------------------------------------------------------------
# TODO: move to env var before sharing this file.
OPENROUTER_API_KEY = "sk-or-v1-REDACTED"
OPENROUTER_URL     = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL   = "x-ai/grok-4.3"     # the user picked Grok 4.3 (batch)

SYSTEM_PROMPT = (
    "You are an embedded AI assistant for BORIS, an animal-behavior "
    "video-coding application used by ethologists. You can help the user "
    "build and modify the loaded project by calling the provided tools. "
    "When the user describes a behavior they want to add, infer the key, "
    "type (State event vs Point event), and a concise description. "
    "IMPORTANT workflow rules:\n"
    "  - After creating or modifying a project, the GUI (ethogram and "
    "    subjects docks) is automatically refreshed and made visible — "
    "    you do NOT need to call any tool to show the project to the user.\n"
    "  - After making changes, you may call view_ethogram if you want to "
    "    print a textual summary in the chat.\n"
    "  - When the user asks to create a new project, prefer the one-shot "
    "    style: ask for the project name, observation id, subjects, and "
    "    behaviors in a single message rather than step-by-step.\n"
    "  - When the user says 'start a new observation' or 'start coding a "
    "    video', you need to do TWO things:\n"
    "       (a) add_observation with the observation_id and (if known) the "
    "           absolute path to the video file in media_file. BORIS will "
    "           probe the file with ffprobe to fill in length/fps. If the "
    "           file path is not given, ask the user to provide it.\n"
    "       (b) After the observation is in the project, tell the user to "
    "           click Observations > New observation (or Ctrl+N) to open "
    "           the player. BORIS will pre-fill the existing obs id.\n"
    "  - The user can drag-and-drop a video file onto the chat panel or "
    "    click the paperclip button to attach a file. The file path will "
    "    appear in their message as '[Attached file: /path/to/video.mp4]'. "
    "    When you see this, AUTOMATICALLY call add_observation with that "
    "    file path as media_file. Use a sensible observation id derived "
    "    from the file name (e.g. 'session_01' or the file stem). Do not "
    "    ask the user to manually paste the path.\n"
    "  - Once an observation is active, you can record events by calling "
    "    log_event. For STATE events (behaviors with duration), log two "
    "    events with the same subject+code: one for the START and one for "
    "    the STOP. For POINT events, log a single event with the time.\n"
    "Always confirm what you did at the end of your reply. Be concise."
)

# ---------------------------------------------------------------------------
# Tool definitions (OpenAI / OpenRouter tool-calling format)
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add_behavior",
            "description": "Add a new behavior to the project's ethogram.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key":         {"type": "string", "description": "1-3 letter keyboard shortcut, e.g. 'f'"},
                    "code":        {"type": "string", "description": "Short behavior name, e.g. 'forage'"},
                    "type":        {"type": "string", "enum": ["State event", "Point event"]},
                    "description": {"type": "string", "description": "Operational definition of the behavior"},
                    "color":       {"type": "string", "description": "Hex color, e.g. '#32CD32'"},
                },
                "required": ["code", "type", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remove_behavior",
            "description": "Remove a behavior from the ethogram by its code.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_subject",
            "description": "Add a new subject to the project.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name":        {"type": "string", "description": "Subject name / id, e.g. 'P03'"},
                    "description": {"type": "string", "description": "Optional notes about the subject"},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_observation",
            "description": (
                "Add a new observation to the project, optionally with a media "
                "(video) file attached so the user can start coding immediately. "
                "If media_file is given, the file should be an absolute path on "
                "the user's machine. The file is stored relative to the project "
                "file when possible so the project stays portable."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "observation_id": {"type": "string", "description": "Unique id for the observation"},
                    "description":     {"type": "string", "description": "Optional notes about this observation"},
                    "media_file":      {"type": "string", "description": "Optional absolute path to a video/audio file to attach"},
                },
                "required": ["observation_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "start_observation",
            "description": (
                "Open an existing observation (by id) in the BORIS player so the "
                "user can begin coding. Use this after add_observation to make "
                "the observation 'active' (this is what 'start coding' means in "
                "BORIS). If the observation has no media file, the user will "
                "be prompted to add one via the normal file dialog."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "observation_id": {"type": "string", "description": "Id of the observation to start"},
                },
                "required": ["observation_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "log_event",
            "description": (
                "Log a coded event into an existing observation. Use this when "
                "the user wants to record a behavior at a specific time. For a "
                "Point event, just give time. For a State event, log two events "
                "with the same subject+code: one for the START and one for the "
                "STOP. The behavior must already be in the ethogram."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "observation_id": {"type": "string", "description": "Id of the target observation"},
                    "time":           {"type": "number", "description": "Event time in seconds (float)"},
                    "subject":        {"type": "string", "description": "Subject name (must exist in pj[cfg.SUBJECTS]); use empty string '' for 'No focal subject'"},
                    "behavior_code":  {"type": "string", "description": "Behavior code (must exist in pj[cfg.ETHOGRAM])"},
                    "modifier":       {"type": "string", "description": "Optional modifier value (empty string if none)"},
                    "comment":        {"type": "string", "description": "Optional free-text comment"},
                },
                "required": ["observation_id", "time", "behavior_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_project",
            "description": (
                "Create a brand-new blank project from scratch, overwriting any "
                "currently loaded project. The user supplies a project name, one "
                "optional observation id, an optional list of subjects, and an "
                "optional list of behaviors. Subjects are objects with a 'name' "
                "and optional 'description'. Behaviors are objects with 'code', "
                "'type' (State event or Point event), 'description', optional "
                "'key' (1-3 letter shortcut), and optional 'color' (hex)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "project_name":  {"type": "string", "description": "Human-readable project name, e.g. 'Dolphin ethogram 2026'"},
                    "description":   {"type": "string", "description": "Optional project description"},
                    "observation_id":{"type": "string", "description": "Optional observation id to seed, e.g. 'session_01'"},
                    "subjects": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name":        {"type": "string"},
                                "description": {"type": "string"},
                            },
                            "required": ["name"],
                        },
                    },
                    "behaviors": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "code":        {"type": "string", "description": "Short behavior code, e.g. 'forage'"},
                                "type":        {"type": "string", "enum": ["State event", "Point event"]},
                                "description": {"type": "string"},
                                "key":         {"type": "string", "description": "1-3 letter keyboard shortcut"},
                                "color":       {"type": "string", "description": "Hex color, e.g. '#32CD32'"},
                            },
                            "required": ["code", "type", "description"],
                        },
                    },
                },
                "required": ["project_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "view_ethogram",
            "description": (
                "Return a human-readable summary of the current project's "
                "ethogram, subjects, and observation ids. Use this to show the "
                "user what's in the project (the panel will print it to the chat)."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

# Map tool name -> python callable
def _behavior_index_by_code(pj: dict, code: str):
    """Return (index_key, entry) for a behavior code, or (None, None)."""
    for k, b in pj[cfg.ETHOGRAM].items():
        if b[cfg.BEHAVIOR_CODE] == code:
            return k, b
    return None, None


def _next_index(pj: dict, kind: str) -> str:
    used = [int(k) for k in pj[kind] if k.isdigit()]
    return str(max(used) + 1) if used else "0"


def _exec_tool(name: str, args: dict, pj: dict) -> str:
    """Apply a tool call to the project dict. Returns a status message."""
    if name == "add_behavior":
        code = args["code"]
        # check duplicate
        if _behavior_index_by_code(pj, code)[0] is not None:
            return f"Behavior '{code}' already exists; not added."
        idx = _next_index(pj, cfg.ETHOGRAM)
        pj[cfg.ETHOGRAM][idx] = {
            "key":         args.get("key", "")[:3],
            "code":        code,
            "type":        args["type"],
            "description": args["description"],
            "color":       args.get("color", "#888888"),
            "category":    "",
            "modifiers":   "",
            "excluded":    False,
        }
        return f"Added behavior '{code}' ({args['type']}) as ethogram row {idx}."

    if name == "remove_behavior":
        idx, _ = _behavior_index_by_code(pj, args["code"])
        if idx is None:
            return f"Behavior '{args['code']}' not found; nothing removed."
        del pj[cfg.ETHOGRAM][idx]
        return f"Removed behavior '{args['code']}'."

    if name == "add_subject":
        name = args["name"]
        if any(s.get("name") == name for s in pj[cfg.SUBJECTS].values()):
            return f"Subject '{name}' already exists; not added."
        idx = _next_index(pj, cfg.SUBJECTS)
        pj[cfg.SUBJECTS][idx] = {
            "key": str(len(pj[cfg.SUBJECTS]) + 1),
            "name": name,
            "description": args.get("description", ""),
        }
        return f"Added subject '{name}' as row {idx}."

    if name == "add_observation":
        oid = args["observation_id"]
        if oid in pj[cfg.OBSERVATIONS]:
            return f"Observation '{oid}' already exists; not added."

        obs = {
            cfg.TYPE: cfg.MEDIA,
            "date": dt.datetime.now().replace(microsecond=0).isoformat(),
            cfg.DESCRIPTION: args.get("description", ""),
            cfg.FILE: {},
            cfg.MEDIA_INFO: {"length": {}, "fps": {}, "hasAudio": {}, "hasVideo": {}},
            cfg.TIME_OFFSET: 0.0,
            cfg.EVENTS: [],
        }

        media_path = args.get("media_file", "").strip()
        if media_path:
            if not os.path.isfile(media_path):
                pj[cfg.OBSERVATIONS][oid] = obs
                return (f"Observation '{oid}' created (no media: file not found at "
                        f"'{media_path}'). Use start_observation to open it, or "
                        f"add the media via Observations > New observation.")
            # Probe the file with ffprobe to fill media_info
            media_rel = media_path
            try:
                import subprocess
                probe = json.loads(subprocess.check_output(
                    ["ffprobe", "-v", "error", "-print_format", "json",
                     "-show_streams", "-show_format", media_path]
                ).decode())
                vstreams = [s for s in probe["streams"] if s["codec_type"] == "video"]
                astreams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
                if vstreams:
                    afr = vstreams[0]["avg_frame_rate"].split("/")
                    fps = float(afr[0]) / float(afr[1]) if float(afr[1]) else 0
                    obs[cfg.FILE] = {"1": [media_rel]}
                    obs[cfg.MEDIA_INFO][cfg.LENGTH]   = {media_rel: float(probe["format"]["duration"])}
                    obs[cfg.MEDIA_INFO][cfg.FPS]      = {media_rel: fps}
                    obs[cfg.MEDIA_INFO][cfg.HAS_AUDIO] = {media_rel: bool(astreams)}
                    obs[cfg.MEDIA_INFO][cfg.HAS_VIDEO] = {media_rel: bool(vstreams)}
                else:
                    pj[cfg.OBSERVATIONS][oid] = obs
                    return f"Observation '{oid}' created (no media: '{media_path}' has no video stream)."
            except Exception as e:
                pj[cfg.OBSERVATIONS][oid] = obs
                return (f"Observation '{oid}' created (no media: ffprobe failed: {e}). "
                        f"You can add media later via Observations > New observation.")
            pj[cfg.OBSERVATIONS][oid] = obs
            return f"Added observation '{oid}' with media '{media_path}' (length={obs[cfg.MEDIA_INFO][cfg.LENGTH][media_rel]:.1f}s, fps={obs[cfg.MEDIA_INFO][cfg.FPS][media_rel]:.1f})."

        pj[cfg.OBSERVATIONS][oid] = obs
        return (f"Added empty observation '{oid}'. The user can start coding "
                f"after attaching a media file via Observations > New observation, "
                f"or you can call add_observation again with media_file set.")

    if name == "start_observation":
        oid = args["observation_id"]
        if oid not in pj[cfg.OBSERVATIONS]:
            return f"Observation '{oid}' not found in project."
        # Just confirm the obs exists; the actual "start" happens via the
        # menu item Observations > New observation, which BORIS will run
        # when the user picks it (the obs already exists in pj so the
        # dialog will pre-fill it).
        return (f"Observation '{oid}' is in the project. Have the user click "
                f"Observations > New observation, or call actionNew_observation "
                f"to start it. (BORIS will pick up the existing obs id.)")

    if name == "log_event":
        oid = args["observation_id"]
        if oid not in pj[cfg.OBSERVATIONS]:
            return f"Observation '{oid}' not found in project."
        # Validate the behavior exists in the ethogram
        code = args["behavior_code"]
        if not any(b[cfg.BEHAVIOR_CODE] == code for b in pj[cfg.ETHOGRAM].values()):
            return f"Behavior '{code}' not in ethogram; not logged."
        obs = pj[cfg.OBSERVATIONS][oid]
        time = float(args["time"])
        frame = int(time * 25)  # assume 25 fps if not known
        # try to refine frame using obs's media_info if available
        if obs.get(cfg.MEDIA_INFO, {}).get(cfg.FPS):
            for fps in obs[cfg.MEDIA_INFO][cfg.FPS].values():
                if fps:
                    frame = int(time * fps)
                    break
        event_row = [time, args.get("subject", ""), code,
                     args.get("modifier", ""),
                     args.get("comment", ""),
                     frame]
        obs[cfg.EVENTS].append(event_row)
        return f"Logged {code} at {time:.2f}s in observation '{oid}'."

    if name == "create_project":
        # Overwrite the project in place. Always include the 5 top-level keys BORIS requires.
        pj.clear()
        pj[cfg.TIME_FORMAT]    = cfg.HHMMSS
        pj[cfg.PROJECT_DATE]   = ""
        pj[cfg.PROJECT_NAME]   = args["project_name"]
        pj[cfg.PROJECT_DESCRIPTION] = args.get("description", "")
        pj[cfg.PROJECT_VERSION]      = cfg.project_format_version
        pj[cfg.SUBJECTS]       = {}
        pj[cfg.ETHOGRAM]       = {}
        pj[cfg.OBSERVATIONS]   = {}
        pj[cfg.BEHAVIORAL_CATEGORIES]      = []
        pj[cfg.BEHAVIORAL_CATEGORIES_CONF] = {}
        pj[cfg.INDEPENDENT_VARIABLES]      = {}
        pj[cfg.CODING_MAP]     = {}
        pj[cfg.BEHAVIORS_CODING_MAP]       = []
        pj[cfg.CONVERTERS]     = {}

        # Seed subjects
        for i, s in enumerate(args.get("subjects") or []):
            pj[cfg.SUBJECTS][str(i)] = {
                "key": str(i + 1),
                "name": s["name"],
                "description": s.get("description", ""),
            }

        # Seed behaviors
        for i, b in enumerate(args.get("behaviors") or []):
            pj[cfg.ETHOGRAM][str(i)] = {
                "key":         b.get("key", "")[:3],
                "code":        b["code"],
                "type":        b["type"],
                "description": b["description"],
                "color":       b.get("color", "#888888"),
                "category":    "",
                "modifiers":   "",
                "excluded":    False,
            }

        # Seed observation (optional)
        oid = args.get("observation_id")
        if oid:
            pj[cfg.OBSERVATIONS][oid] = {
                cfg.TYPE: cfg.MEDIA,
                cfg.DESCRIPTION: "",
                cfg.FILE: {},
                cfg.MEDIA_INFO: {"length": {}, "fps": {}, "hasAudio": {}, "hasVideo": {}},
                cfg.TIME_OFFSET: 0.0,
                cfg.EVENTS: [],
            }

        parts = [f"Created new project '{args['project_name']}'"]
        parts.append(f"  subjects  : {len(pj[cfg.SUBJECTS])}")
        parts.append(f"  behaviors : {len(pj[cfg.ETHOGRAM])}")
        parts.append(f"  observations: {len(pj[cfg.OBSERVATIONS])}")
        return "\n".join(parts)

    if name == "view_ethogram":
        lines = [f"Project: {pj.get(cfg.PROJECT_NAME, '(unnamed)')}"]
        lines.append("")
        lines.append(f"Subjects ({len(pj[cfg.SUBJECTS])}):")
        for k, s in pj[cfg.SUBJECTS].items():
            desc = s.get('description', '')
            lines.append(f"  [{k}] {s.get('name', '?')}  -  {desc}" if desc else f"  [{k}] {s.get('name', '?')}")
        lines.append("")
        lines.append(f"Ethogram ({len(pj[cfg.ETHOGRAM])} behaviors):")
        for k, b in pj[cfg.ETHOGRAM].items():
            lines.append(f"  [{k}] key={b.get('key','')!r:>4}  code={b.get('code','?'):<14}  type={b.get('type','?')}  -  {b.get('description','')}")
        lines.append("")
        lines.append(f"Observations ({len(pj[cfg.OBSERVATIONS])}):")
        for oid in pj[cfg.OBSERVATIONS]:
            n = len(pj[cfg.OBSERVATIONS][oid].get(cfg.EVENTS, []))
            lines.append(f"  - {oid}  ({n} events)")
        return "\n".join(lines)

    return f"Unknown tool: {name}"


# ---------------------------------------------------------------------------
# Network worker (runs the OpenRouter call in a background thread)
# ---------------------------------------------------------------------------
class ChatWorker(QThread):
    finished = Signal(dict)        # full assistant message
    failed   = Signal(str)         # error string

    def __init__(self, messages: list):
        super().__init__()
        self.messages = messages

    def run(self):
        payload = {
            "model":    OPENROUTER_MODEL,
            "messages": self.messages,
            "tools":    TOOLS,
            "tool_choice": "auto",
            "max_tokens": 800,
        }
        req = urllib.request.Request(
            OPENROUTER_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type":  "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            self.finished.emit(body["choices"][0]["message"])
        except urllib.error.HTTPError as e:
            try:
                err_body = e.read().decode("utf-8")
            except Exception:
                err_body = str(e)
            self.failed.emit(f"HTTP {e.code}: {err_body[:500]}")
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Chat panel UI
# ---------------------------------------------------------------------------
class AIChatPanel(QWidget):
    """A simple chat panel with history + input box."""

    def __init__(self, parent_window):
        super().__init__(parent_window)
        self.parent_window = parent_window
        self.messages: list = []        # OpenAI-format message history
        self.pending_worker: ChatWorker | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        # History view
        self.history = QListWidget()
        self.history.setWordWrap(True)
        self.history.setUniformItemSizes(False)
        layout.addWidget(self.history, stretch=1)

        # Status line
        self.status_label = QLabel(f"Model: {OPENROUTER_MODEL}")
        self.status_label.setStyleSheet("color: gray; font-size: 10px;")
        layout.addWidget(self.status_label)

        # Input box — also accepts drag-and-drop of video files
        self.input = QTextEdit()
        self.input.setPlaceholderText(
            "Ask the AI to add behaviors, subjects, observations...  "
            "(Enter to send, Shift+Enter for newline,  drag a video onto the panel or click \U0001F4CE to upload)"
        )
        self.input.setMaximumHeight(90)
        self.input.setFixedHeight(90)
        self.input.setAcceptDrops(True)
        self.input.dragEnterEvent = self._input_drag_enter
        self.input.dropEvent = self._input_drop
        layout.addWidget(self.input)

        # History list — also accepts drag-and-drop
        self.history.setAcceptDrops(True)
        self.history.dragEnterEvent = self._history_drag_enter
        self.history.dropEvent = self._history_drop

        # Buttons
        btn_row = QHBoxLayout()
        self.attach_btn = QPushButton("\U0001F4CE")  # paperclip
        self.attach_btn.setToolTip("Attach a video file to the next message")
        self.attach_btn.setFixedWidth(36)
        self.attach_btn.clicked.connect(self._on_attach_clicked)
        self.send_btn = QPushButton("Send")
        self.send_btn.clicked.connect(self._on_send)
        self.clear_btn = QPushButton("Clear chat")
        self.clear_btn.clicked.connect(self._on_clear)
        btn_row.addWidget(self.attach_btn)
        btn_row.addWidget(self.send_btn, stretch=1)
        btn_row.addWidget(self.clear_btn)
        layout.addLayout(btn_row)

        # Shortcut: Ctrl+Enter to send
        QShortcut(QKeySequence("Ctrl+Return"), self.input, activated=self._on_send)
        # Enter (without shift) should also send — handled by overriding keyPressEvent
        self.input.installEventFilter(self)

        # Track the most-recently-attached file so the next Send includes it
        self.pending_attachment: str | None = None

        # Seed the system message
        self.messages.append({"role": "system", "content": SYSTEM_PROMPT})
        self._append_history("AI Assistant", f"Ready. Model: {OPENROUTER_MODEL}\n\nI can add/remove behaviors, add subjects, and add observations. You can also drag a video file onto this panel (or click the \U0001F4CE button) to attach it to your next message.")

    # --- File attachment (paperclip + drag-and-drop) -----------------------

    VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mp3", ".wav", ".flac", ".ogg"}

    @staticmethod
    def _pick_video_file(url: str) -> str | None:
        """Return the first local file URL in a QMimeData payload, or None."""
        from PySide6.QtCore import QUrl
        if not url:
            return None
        local = url.toLocalFile()
        return local if local else None

    def _on_attach_clicked(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Attach a video/audio file", "",
            "Media files (*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.mp3 *.wav *.flac *.ogg);;All files (*)",
        )
        if path:
            self._attach_file(path)

    def _input_drag_enter(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def _input_drop(self, event: QDropEvent):
        for url in event.mimeData().urls():
            path = self._pick_video_file(url)
            if path and os.path.isfile(path):
                self._attach_file(path)
                event.acceptProposedAction()
                return
        event.ignore()

    def _history_drag_enter(self, event: QDragEnterEvent):
        # Re-dispatch to the input area so the whole panel accepts drops
        self._input_drag_enter(event)

    def _history_drop(self, event: QDropEvent):
        self._input_drop(event)

    def _attach_file(self, path: str):
        ext = os.path.splitext(path)[1].lower()
        if ext not in self.VIDEO_EXTS:
            self._append_history("AI Assistant", f"⚠ '{os.path.basename(path)}' doesn't look like a media file (got {ext or 'no extension'}). Attaching anyway.")
        self.pending_attachment = path
        # Show a chip in the input box so the user knows what's attached
        basename = os.path.basename(path)
        self.input.setPlaceholderText(f"📎 Attached: {basename}   (type a message and press Enter to send)")
        self._append_history("You", f"📎 Attached file: {path}")

    def _take_pending_attachment(self) -> str | None:
        """Return the pending attachment path and clear it (called when Send is pressed)."""
        path = self.pending_attachment
        self.pending_attachment = None
        self.input.setPlaceholderText(
            "Ask the AI to add behaviors, subjects, observations...  "
            "(Enter to send, Shift+Enter for newline,  drag a video onto the panel or click \U0001F4CE to upload)"
        )
        return path

    # Enter-to-send (without Shift) in the input box
    def eventFilter(self, obj, event):
        if obj is self.input and event.type() == event.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                self._on_send()
                return True
        return super().eventFilter(obj, event)

    def _append_history(self, who: str, text: str):
        # Plain text with a small label, like a chat log
        item = QListWidgetItem(f"[{who}]\n{text}\n")
        font = QFont("Menlo", 10)
        item.setFont(font)
        if who == "You":
            item.setBackground(Qt.GlobalColor.lightGray)
        self.history.addItem(item)
        self.history.scrollToBottom()

    def _on_clear(self):
        self.history.clear()
        self.messages = [m for m in self.messages if m.get("role") == "system"]
        self._append_history("AI Assistant", "Chat cleared.")

    def _on_send(self):
        if self.pending_worker and self.pending_worker.isRunning():
            return
        user_text = self.input.toPlainText().strip()
        attachment = self._take_pending_attachment()
        if not user_text and not attachment:
            return
        if not user_text:
            user_text = "(no message; see attached file)"
        if attachment:
            # Add the file path to the message so the AI can see it
            user_text = f"{user_text}\n\n[Attached file: {attachment}]"
        self.input.clear()
        self._append_history("You", user_text)
        self.messages.append({"role": "user", "content": user_text})
        self._set_busy(True)
        self.status_label.setText("Thinking...")
        self.pending_worker = ChatWorker(list(self.messages))  # copy
        self.pending_worker.finished.connect(self._on_reply)
        self.pending_worker.failed.connect(self._on_error)
        self.pending_worker.start()

    def _set_busy(self, busy: bool):
        self.send_btn.setEnabled(not busy)
        self.clear_btn.setEnabled(not busy)
        self.input.setReadOnly(busy)

    def _on_reply(self, assistant_message: dict):
        self.messages.append(assistant_message)
        # 1. show any plain text reply
        text = assistant_message.get("content") or ""
        if text:
            self._append_history("AI", text)
        # 2. execute any tool calls
        tool_calls = assistant_message.get("tool_calls") or []
        # Track if we just added an observation with a media file, so we can
        # auto-open the player dialog after the GUI refresh.
        added_obs_with_media: str | None = None
        for tc in tool_calls:
            name = tc["function"]["name"]
            raw_args = tc["function"].get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError as e:
                self._append_history("AI", f"[tool {name}] bad args: {e}")
                continue
            if not hasattr(self.parent_window, "pj"):
                self._append_history("AI", f"[tool {name}] no project loaded.")
                continue
            result = _exec_tool(name, args, self.parent_window.pj)
            self._append_history("AI", f"[tool {name}] → {result}")
            # 3. feed the tool result back so the model can confirm
            self.messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": result,
            })
            # If we just added an observation with a media file, remember its id
            if name == "add_observation" and "with media" in result:
                added_obs_with_media = args.get("observation_id")
        # 4. if there were tool calls, ask the model to write a confirmation summary
        if tool_calls:
            self.status_label.setText("Applying changes...")
            self.pending_worker = ChatWorker(list(self.messages))
            self.pending_worker.finished.connect(self._on_followup)
            self.pending_worker.failed.connect(self._on_error)
            self.pending_worker.start()
        else:
            self._set_busy(False)
            self.status_label.setText(f"Model: {OPENROUTER_MODEL}")

        # 5. refresh the project in the GUI (re-load ethogram / subjects / obs list
        #    AND make the ethogram + subjects docks visible so the user can SEE the
        #    changes automatically — no need for them to ask).
        if tool_calls:
            self._show_project_in_gui()
            # 6. If we just added an observation with a media file, automatically
            #    open BORIS's "New observation" dialog with the obs id pre-filled
            #    so the user just has to click Save to start playing the video.
            if added_obs_with_media:
                self._auto_open_observation(added_obs_with_media)

    def _auto_open_observation(self, obs_id: str):
        """Open BORIS's New observation dialog with the obs id pre-filled,
        so the user just clicks Save to start playing the video.

        IMPORTANT: use mode=cfg.EDIT (not cfg.NEW) when the observation
        already exists in pj. The cfg.NEW branch in observation_operations
        would overwrite the observation with an empty dict and wipe out
        the media file we just attached.
        """
        w = self.parent_window
        try:
            from . import observation_operations
            from . import config as cfg
            # If the obs already exists (which it does — we just added it),
            # use EDIT mode so the existing media file is preserved.
            mode = cfg.EDIT if obs_id in w.pj.get(cfg.OBSERVATIONS, {}) else cfg.NEW
            observation_operations.new_observation(w, mode=mode, obsId=obs_id)
            self._append_history(
                "AI",
                f"▶ Opened the observation dialog for '{obs_id}'. "
                f"Click **Save** in the dialog to start playing the video."
            )
        except Exception as e:
            self._append_history("AI", f"[auto-open warning] {e}")

    def _on_followup(self, assistant_message: dict):
        self.messages.append(assistant_message)
        text = assistant_message.get("content") or ""
        if text:
            self._append_history("AI", text)
        self._set_busy(False)
        self.status_label.setText(f"Model: {OPENROUTER_MODEL} — click File → Save to persist changes")

    def _on_error(self, err: str):
        self._append_history("AI", f"[error] {err}")
        self._set_busy(False)
        self.status_label.setText(f"Model: {OPENROUTER_MODEL} — last call failed")

    def _show_project_in_gui(self):
        """Automatically show the project in the BORIS main window after any
        tool call. Refreshes ethogram + subjects tables, makes the relevant
        docks visible, and brings the main window to the front."""
        w = self.parent_window
        try:
            n_behaviors = len(w.pj[cfg.ETHOGRAM]) if hasattr(w, "pj") and w.pj else 0
            n_subjects  = len(w.pj[cfg.SUBJECTS])  if hasattr(w, "pj") and w.pj else 0
            n_obs       = len(w.pj[cfg.OBSERVATIONS]) if hasattr(w, "pj") and w.pj else 0
        except Exception:
            n_behaviors = n_subjects = n_obs = 0

        try:
            # 1. Refresh table contents
            if hasattr(w, "load_behaviors_in_twEthogram") and hasattr(w, "pj"):
                behaviors = [w.pj[cfg.ETHOGRAM][k][cfg.BEHAVIOR_CODE] for k in w.pj[cfg.ETHOGRAM]]
                w.load_behaviors_in_twEthogram(behaviors)
            if hasattr(w, "load_subjects_in_twSubjects") and hasattr(w, "pj"):
                subjects = [w.pj[cfg.SUBJECTS][k][cfg.SUBJECT_NAME] for k in w.pj[cfg.SUBJECTS]]
                w.load_subjects_in_twSubjects(subjects)

            # 2. Make the ethogram + subjects docks visible (they're hidden by default)
            for dock_name in ("dwEthogram", "dwSubjects"):
                dock = getattr(w, dock_name, None)
                if dock is not None:
                    dock.setVisible(True)
                    dock.raise_()

            # 2b. Hide the central BORIS logo so the docks are clearly visible
            w_logo = getattr(w, "w_logo", None)
            if w_logo is not None:
                w_logo.setVisible(False)

            # 3. Bring the main window to the front
            if hasattr(w, "raise_"):
                w.raise_()
            if hasattr(w, "activateWindow"):
                w.activateWindow()

            # 4. Mark the project as changed so BORIS prompts to save
            if hasattr(w, "projectChanged"):
                w.projectChanged = True

            # 4b. BORIS gates the whole Observations menu on self.project, which is
            # only set True by load_project() / the Project dialog. When the AI
            # mutates pj directly that flag is still False, so every observation
            # action stays greyed out. Adopt the in-memory project as "open" and
            # re-run update_menu() to unlock New/Start observation, the obs list,
            # export, etc.
            if not w.project and w.pj:
                w.project = True
            menu_options.update_menu(w)
        except Exception as e:
            self._append_history("AI", f"[gui refresh warning] {e}")
            return

        # 5. Tell the user what just appeared in the main window
        self._append_history(
            "AI",
            f"📂 Showing in BORIS: {n_behaviors} behavior(s), "
            f"{n_subjects} subject(s), {n_obs} observation(s) — "
            f"ethogram and subjects panels are now visible in the main window."
        )


# ---------------------------------------------------------------------------
# Dock-widget factory used by core.py
# ---------------------------------------------------------------------------
def make_ai_dock(parent_window) -> QDockWidget:
    panel = AIChatPanel(parent_window)
    dock = QDockWidget("AI Assistant", parent_window)
    dock.setObjectName("dock_ai_assistant")
    dock.setWidget(panel)
    dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea)
    # Default: hidden — user opens it from Help menu
    dock.setVisible(False)
    return dock
