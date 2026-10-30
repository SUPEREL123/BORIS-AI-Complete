# BORIS AI chat

This implementation lives in `BORIS-master/`; `boris/` is an older, separate
snapshot with a setup generator, not this conversational assistant.

Open **Help > AI Assistant**. Choose **OpenRouter**, enter a tool-capable model
ID (default `minimax/minimax-m3`) and your own API key. The key is held only for
the app session; alternatively export `OPENROUTER_API_KEY` before launching.
The repository's `.env` file is not automatically loaded by this desktop panel.

Try:

> Create a project named Elephant study with subjects E1 and E2. Add walking
> and resting as state behaviors, with keys w and r.

Then:

> What subjects and behaviors are in this project?

Chat text and project setup are sent to OpenRouter. Attaching media sends its
local path, not its bytes; the chatbot does not watch or analyze the video.
Provider charges apply. Save project changes through **Project > Save**.

The assistant supports conversational replies, project creation when blank,
adding behaviors and subjects, creating media observations, and explicitly
requested event logging. Existing projects cannot be replaced through chat,
and behaviors referenced by recorded events cannot be removed. Close an active
observation before editing through chat. Open playback using BORIS's menus.
The local Ollama option needs a running server and a tool-capable installed
model; change the model field to match its installed name.

Network requests run in background threads. Every tool call receives a result,
including invalid calls, and the model can continue through up to eight tool
rounds. Project edits are validated on a copy before being applied. If the
project changes during a request, its tool calls are rejected. Wait for the
current request (60-second network timeout) before closing the app.

Validation:

```sh
QT_QPA_PLATFORM=offscreen PYTHONPATH=BORIS-master python -m pytest BORIS-master/tests/test_ai_assistant.py -q
```

The automated tests use a local mock provider. MiniMax M3 through OpenRouter
was also verified live in the Mac desktop app: project creation with two subjects
and two state behaviors, followed by a Chinese-language project edit. Previously committed shared keys must be revoked
by their owner; removing them from the current source does not revoke them or
remove them from Git history.
