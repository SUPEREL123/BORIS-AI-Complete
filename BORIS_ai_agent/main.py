#!/usr/bin/env python3
import json
import os
import re
import urllib.parse
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
BORIS_OUTPUT_FILE = ROOT / "AI_agent.boris"
TENCENT_HY3_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

HTML_PAGE = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>BORIS AI Setup Converter</title>
    <style>
      :root { color-scheme: dark; }
      body {
        font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        margin: 0;
        background: #0f172a;
        color: #e2e8f0;
        line-height: 1.5;
      }
      .wrap {
        max-width: 1100px;
        margin: 0 auto;
        padding: 24px;
      }
      .card {
        background: #111827;
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 12px 32px rgba(0,0,0,0.2);
      }
      textarea {
        width: 100%;
        min-height: 140px;
        border-radius: 12px;
        border: 1px solid #475569;
        padding: 12px;
        background: #020617;
        color: #f8fafc;
        font-size: 15px;
        resize: vertical;
      }
      button {
        margin-top: 12px;
        border: none;
        border-radius: 999px;
        padding: 10px 16px;
        background: linear-gradient(135deg, #38bdf8, #6366f1);
        color: white;
        cursor: pointer;
        font-weight: 600;
      }
      pre {
        white-space: pre-wrap;
        word-break: break-word;
        background: #020617;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 14px;
        margin-top: 16px;
        min-height: 220px;
      }
      .hint {
        color: #94a3b8;
        font-size: 14px;
        margin-top: 8px;
      }
      .tips {
        margin-top: 10px;
        padding: 10px 12px;
        border-radius: 10px;
        background: #1e293b;
        border: 1px solid #334155;
        color: #cbd5e1;
        font-size: 14px;
      }
    </style>
  </head>
  <body>
    <div class="wrap">
      <div class="card">
        <h1>BORIS AI Setup Converter</h1>
        <p>Describe your observation setup in plain English, and this agent will turn it into a BORIS-ready structure.</p>
        <form id="setup-form">
          <textarea id="prompt" name="prompt" placeholder="Example: Create a study for rabbits eating and sleeping. There are two rabbits, and I want to log eating and resting behavior."></textarea>
          <div class="tips">
            <strong>Helpful input hints:</strong><br />
            Create a project named [Project Name] to observe [Animal/Subject]. The subject's key is [Key Letter]. I want to track behaviors like [Behavior Name] using the shortcut key [Key Letter]. The time format should be [hh:mm:ss / seconds].
          </div>
          <input id="api_key" name="api_key" type="password" placeholder="Optional: paste your Tencent/HY3 preview API key" style="width:100%;margin-top:12px;padding:10px;border-radius:10px;border:1px solid #475569;background:#020617;color:#f8fafc;" />
          <button type="submit">Generate BORIS setup</button>
        </form>
        <div class="hint">Tip: you can also set the TENCENT_API_KEY environment variable instead of typing the key here.</div>
        <div id="status" class="hint"></div>
        <pre id="output">Your generated BORIS structure will appear here.</pre>
      </div>
    </div>
    <script>
      const form = document.getElementById('setup-form');
      const output = document.getElementById('output');
      const status = document.getElementById('status');

      form.addEventListener('submit', async (event) => {
        event.preventDefault();
        const formData = new FormData(form);
        const apiKey = formData.get('api_key')?.toString().trim() || '';
        status.textContent = 'Generating...';
        output.textContent = 'Working...';

        try {
          const response = await fetch('/generate', {
            method: 'POST',
            headers: {
              'Content-Type': 'application/x-www-form-urlencoded',
              ...(apiKey ? { 'X-Tencent-Api-Key': apiKey } : {})
            },
            body: new URLSearchParams(formData).toString()
          });
          const data = await response.json();
          if (!response.ok) {
            throw new Error(data.error || 'Generation failed');
          }
          output.textContent = JSON.stringify(data.boris);
          status.textContent = `Mode: ${data.mode}. Saved to ${data.saved_to}. ${data.note || ''}`;
        } catch (error) {
          output.textContent = `Error: ${error.message}`;
          status.textContent = 'Generation failed.';
        }
      });
    </script>
  </body>
</html>
"""


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]+", "_", value).strip("_") or "project"


def infer_project_name(prompt: str) -> str:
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
    if not isinstance(data, dict):
        data = {}

    subjects = infer_subjects(prompt)
    normalized_subjects = {}
    for index, subject in enumerate(subjects):
        normalized_subjects[str(index)] = {
            "key": str(subject.get("key") or "e"),
            "name": str(subject.get("name") or "Rabbit_01"),
            "description": str(subject.get("description") or "")
        }

    return {
        "time_format": "hh:mm:ss",
        "project_date": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "project_name": infer_project_name(prompt),
        "project_description": "",
        "project_format_version": "7.0",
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


def normalize_boris_output(data: Optional[Dict[str, Any]], prompt: str) -> Dict[str, Any]:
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


def call_tencent_hy3_preview(prompt: str, api_key: Optional[str] = None) -> Optional[str]:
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


class BORISHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send_text(HTML_PAGE, "text/html; charset=utf-8")
        elif self.path == "/health":
            self._send_json({"ok": True})
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/generate":
            self._send_json({"error": "not found"}, 404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8")
        form_data = urllib.parse.parse_qs(raw_body)
        prompt = form_data.get("prompt", [""])[0].strip()

        if not prompt:
            self._send_json({"error": "Please describe the setup in plain English."}, 400)
            return

        api_key = self.headers.get("X-Tencent-Api-Key")
        boris_json, mode = generate_boris_setup(prompt, api_key)
        output_text = json.dumps(boris_json, ensure_ascii=False)

        with BORIS_OUTPUT_FILE.open("w", encoding="utf-8") as handle:
            handle.write(output_text)

        note = "Using Tencent HY3-preview when configured." if mode == "ai" else "Falling back to local BORIS template generation."
        self._send_json({
            "boris": boris_json,
            "mode": mode,
            "note": note,
            "saved_to": str(BORIS_OUTPUT_FILE)
        })

    def log_message(self, format, *args):
        return

    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, payload, content_type):
        body = payload.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    port = int(os.getenv("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), BORISHandler)
    print(f"BORIS AI app is running at http://127.0.0.1:{port}")
    print(f"Generated BORIS files are saved to {BORIS_OUTPUT_FILE}")
    server.serve_forever()


if __name__ == "__main__":
    main()
