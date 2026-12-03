from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, BinaryIO, Dict, List
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))  # phase2 imports live_copilot from this folder

PHASE2_PATH = HERE / "phase2_live_copilot.py"
spec = importlib.util.spec_from_file_location("phase2_live_copilot", PHASE2_PATH)
module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
sys.modules[spec.name] = module
spec.loader.exec_module(module)

LiveMeetingCopilot = module.LiveMeetingCopilot

# The dashboard has no authentication, so it is local-only: bind to loopback
# (enforced in __main__) and reject requests whose Host header is not local,
# which also blocks DNS-rebinding attacks from web pages in the browser.
# IPv6 is not offered: TrustedHostMiddleware cannot match "[::1]:port" Host headers.
LOCAL_HOSTS = ["127.0.0.1", "localhost"]
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
# Multipart framing and form fields on top of the file itself.
MULTIPART_OVERHEAD_BYTES = 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
# State-changing requests must carry this header. A cross-origin page cannot
# add a custom header without a CORS preflight, which this app never grants.
CSRF_HEADER = "x-copilot-request"


class _BodyTooLarge(Exception):
    pass


def _json_response_messages(status: int, error: str) -> List[Dict[str, Any]]:
    body = json.dumps({"error": error}).encode()
    return [
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        },
        {"type": "http.response.body", "body": body},
    ]


class RequestGuardMiddleware:
    """Rejects cross-site POSTs and caps the request body while it is received.

    The cap runs before FastAPI parses (and spools to disk) a multipart body, so
    an oversized upload is cut off instead of being stored and then rejected.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD", "OPTIONS"):
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}

        async def reject(status: int, error: str) -> None:
            for message in _json_response_messages(status, error):
                await send(message)

        origin = headers.get("origin")
        if headers.get(CSRF_HEADER) != "1" or (origin is not None and urlsplit(origin).netloc != headers.get("host")):
            await reject(403, "cross-site request rejected")
            return

        limit = MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES
        declared = headers.get("content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > limit):
            await reject(413, "upload too large")
            return

        received = 0
        exceeded = False
        response_started = False

        async def limited_receive() -> Dict[str, Any]:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    exceeded = True
                    raise _BodyTooLarge()
            return message

        async def guarded_send(message: Dict[str, Any]) -> None:
            nonlocal response_started
            if exceeded:
                return  # drop whatever error the app produced; we answer 413
            response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except _BodyTooLarge:
            pass
        if exceeded and not response_started:
            await reject(413, "upload too large")


app = FastAPI(title="Live Meeting Copilot Dashboard")
app.add_middleware(RequestGuardMiddleware)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)
copilot = LiveMeetingCopilot(my_names=["alex", "team"], model_name="small", language="de")


def state_payload() -> Dict[str, Any]:
    return copilot.snapshot(recent=12)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!doctype html>
<html lang='de'>
<head>
  <meta charset='utf-8'>
  <meta name='viewport' content='width=device-width, initial-scale=1'>
  <title>Live Meeting Copilot</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b1020;
      --panel: #131a2d;
      --panel-2: #1a2340;
      --text: #e8eefc;
      --muted: #97a7d1;
      --accent: #7aa2ff;
      --ok: #7fe29b;
      --warn: #ffd166;
      --danger: #ff7b7b;
      --border: #2d3b65;
    }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, sans-serif;
      background: linear-gradient(180deg, #09101d 0%, #0f1830 100%);
      color: var(--text);
    }
    .wrap {
      max-width: 1100px;
      margin: 0 auto;
      padding: 24px;
    }
    h1 { margin: 0 0 8px; font-size: 28px; }
    .sub { color: var(--muted); margin-bottom: 18px; }
    .grid {
      display: grid;
      grid-template-columns: 1.2fr 1fr;
      gap: 16px;
    }
    .panel {
      background: rgba(19, 26, 45, 0.95);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 16px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.25);
    }
    .label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .08em; margin-bottom: 8px; }
    .big { font-size: 20px; line-height: 1.4; min-height: 56px; }
    .actions { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; }
    button {
      background: var(--accent);
      color: #08101f;
      border: none;
      border-radius: 12px;
      padding: 10px 14px;
      font-weight: 700;
      cursor: pointer;
    }
    button.secondary { background: var(--panel-2); color: var(--text); border: 1px solid var(--border); }
    button.warn { background: var(--warn); }
    input, textarea {
      width: 100%; box-sizing: border-box; background: #0e1528; color: var(--text);
      border: 1px solid var(--border); border-radius: 12px; padding: 12px; font: inherit;
    }
    textarea { min-height: 120px; resize: vertical; }
    .row { display: grid; grid-template-columns: 1fr auto; gap: 10px; align-items: end; }
    .recent { display: flex; flex-direction: column; gap: 10px; max-height: 520px; overflow: auto; }
    .item { background: #0d1528; border: 1px solid #243150; border-radius: 12px; padding: 12px; }
    .meta { color: var(--muted); font-size: 12px; margin-bottom: 6px; display:flex; justify-content:space-between; gap:8px; }
    .badge { border-radius: 999px; padding: 2px 8px; font-size: 11px; font-weight: 700; }
    .question { background: rgba(122,162,255,.18); color: #abc3ff; }
    .task { background: rgba(127,226,155,.16); color: var(--ok); }
    .context { background: rgba(255,209,102,.12); color: var(--warn); }
    .irrelevant { background: rgba(255,123,123,.12); color: var(--danger); }
    .status { color: var(--muted); font-size: 13px; margin-top: 10px; min-height: 18px; }
    @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <div class='wrap'>
    <h1>Live Meeting Copilot</h1>
    <div class='sub'>Phase 3 dashboard: transcript state, quick actions, manual inject, and WAV upload.</div>

    <div class='grid'>
      <div style='display:flex; flex-direction:column; gap:16px;'>
        <div class='panel'>
          <div class='label'>Letzte Frage</div>
          <div class='big' id='last-question'>—</div>
          <div class='actions'>
            <button onclick='refreshAnswer()'>Antwort holen</button>
            <button class='secondary' onclick='refreshState()'>Aktualisieren</button>
          </div>
        </div>

        <div class='panel'>
          <div class='label'>Letzte Aufgabe für mich</div>
          <div class='big' id='last-task'>—</div>
          <div class='actions'>
            <button class='warn' onclick='refreshTask()'>Aufgabe zeigen</button>
          </div>
        </div>

        <div class='panel'>
          <div class='label'>Manuell Text injizieren</div>
          <textarea id='inject-text' placeholder='z. B. Nico, kannst du das morgen an den Kunden schicken?'></textarea>
          <div class='row'>
            <input id='speaker' value='manual' placeholder='Sprecher'>
            <button onclick='injectText()'>Hinzufügen</button>
          </div>
        </div>

        <div class='panel'>
          <div class='label'>Custom Search / Nachfrage</div>
          <div class='row'>
            <input id='ask-text' placeholder='Was muss ich als Nächstes beantworten?'>
            <button class='secondary' onclick='askCustom()'>Suchen</button>
          </div>
          <div class='big' id='ask-result' style='font-size:16px; margin-top:12px;'>—</div>
        </div>

        <div class='panel'>
          <div class='label'>WAV hochladen und transkribieren</div>
          <div class='row'>
            <input id='wav-file' type='file' accept='.wav,audio/wav'>
            <button class='secondary' onclick='uploadWav()'>Upload</button>
          </div>
          <div class='status' id='status'>Bereit.</div>
        </div>
      </div>

      <div class='panel'>
        <div class='label'>Letzte Einträge</div>
        <div id='count' class='sub' style='margin:0 0 10px;'>0 Einträge</div>
        <div class='recent' id='recent'></div>
      </div>
    </div>
  </div>

<script>
async function api(url, options = {}) {
  const headers = Object.assign({'X-Copilot-Request': '1'}, options.headers || {});
  const res = await fetch(url, Object.assign({}, options, {headers}));
  if (!res.ok) throw new Error(await res.text());
  return await res.json();
}

const KINDS = new Set(['question', 'task', 'context', 'irrelevant']);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// Transcript text and speaker names are untrusted: only ever set via textContent.
function renderItem(item) {
  const c = item.classification || {};
  const kind = KINDS.has(c.kind) ? c.kind : 'context';
  const root = el('div', 'item');
  const meta = el('div', 'meta');
  meta.append(el('span', '', `${item.timestamp} · ${item.speaker}`));
  meta.append(el('span', `badge ${kind}`, String(c.kind)));
  root.append(meta);
  root.append(el('div', '', item.text));
  const detail = el('div', 'meta', `${c.reason} · confidence ${Number(c.confidence).toFixed(2)}`);
  detail.style.marginTop = '8px';
  detail.style.display = 'block';
  root.append(detail);
  return root;
}

async function refreshState() {
  const data = await api('/api/state');
  document.getElementById('last-question').textContent = data.last_question || '—';
  document.getElementById('last-task').textContent = data.last_task || '—';
  document.getElementById('count').textContent = `${data.count} Einträge`;
  document.getElementById('recent').replaceChildren(...data.recent.slice().reverse().map(renderItem));
}

async function refreshAnswer() {
  const data = await api('/api/answer');
  document.getElementById('last-question').textContent = data.result || '—';
}

async function refreshTask() {
  const data = await api('/api/task');
  document.getElementById('last-task').textContent = data.result || '—';
}

async function injectText() {
  const text = document.getElementById('inject-text').value.trim();
  const speaker = document.getElementById('speaker').value.trim() || 'manual';
  if (!text) return;
  await api('/api/inject', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text, speaker})
  });
  document.getElementById('inject-text').value = '';
  document.getElementById('status').textContent = 'Text übernommen.';
  await refreshState();
}

async function askCustom() {
  const prompt = document.getElementById('ask-text').value.trim();
  if (!prompt) return;
  const data = await api('/api/ask', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({prompt})
  });
  document.getElementById('ask-result').textContent = data.result || '—';
}

async function uploadWav() {
  const input = document.getElementById('wav-file');
  if (!input.files.length) return;
  const formData = new FormData();
  formData.append('file', input.files[0]);
  formData.append('speaker', 'upload');
  const status = document.getElementById('status');
  status.textContent = 'Transkribiere...';
  try {
    const data = await api('/api/upload-wav', { method: 'POST', body: formData });
    status.textContent = data.message || 'Fertig.';
  } catch (err) {
    status.textContent = `Upload fehlgeschlagen: ${err.message || err}`;
  }
  await refreshState();
}

refreshState();
setInterval(refreshState, 3000);
</script>
</body>
</html>"""


@app.get("/api/state")
def api_state() -> Dict[str, Any]:
    return state_payload()


@app.get("/api/answer")
def api_answer() -> Dict[str, Any]:
    return {"result": copilot.state.answer_last_question()}


@app.get("/api/task")
def api_task() -> Dict[str, Any]:
    return {"result": copilot.state.show_last_task_for_me()}


@app.post("/api/inject")
def api_inject(payload: Dict[str, str]) -> Dict[str, Any]:
    text = (payload.get("text") or "").strip()
    speaker = (payload.get("speaker") or "manual").strip() or "manual"
    if not text:
        return JSONResponse(status_code=400, content={"error": "text required"})
    classification = copilot.process_text(text, speaker=speaker)
    return {"ok": True, "classification": classification.__dict__}


@app.post("/api/ask")
def api_ask(payload: Dict[str, str]) -> Dict[str, Any]:
    prompt = (payload.get("prompt") or "").strip()
    if not prompt:
        return JSONResponse(status_code=400, content={"error": "prompt required"})
    return {"result": copilot.state.search_custom(prompt)}


class UploadRejected(Exception):
    def __init__(self, status: int, error: str) -> None:
        super().__init__(error)
        self.status = status
        self.error = error


def save_wav_upload(src: BinaryIO, fd: int) -> None:
    """Copy an upload to ``fd`` (bounded) and check it is a RIFF/WAVE file. Blocking."""
    header = src.read(12)
    if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        os.close(fd)
        raise UploadRejected(400, "not a WAV file")
    size = len(header)
    with os.fdopen(fd, "wb") as tmp:
        tmp.write(header)
        while chunk := src.read(UPLOAD_CHUNK_BYTES):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise UploadRejected(413, "upload too large")
            tmp.write(chunk)


@app.post("/api/upload-wav")
async def api_upload_wav(file: UploadFile = File(...), speaker: str = Form("upload")) -> Any:
    # Fixed suffix: the client filename is never used on disk.
    fd, name = tempfile.mkstemp(suffix=".wav", prefix="copilot_upload_")
    temp_path = Path(name)
    try:
        # Disk copy and transcription both block; keep them off the event loop.
        await run_in_threadpool(save_wav_upload, file.file, fd)
        try:
            texts: List[str] = await run_in_threadpool(copilot.process_wav_file, str(temp_path), speaker)
        except ValueError as exc:  # corrupt audio (PyAV's InvalidDataError is a ValueError)
            raise UploadRejected(422, f"could not decode WAV: {exc}") from exc
    except UploadRejected as exc:
        return JSONResponse(status_code=exc.status, content={"error": exc.error})
    finally:
        temp_path.unlink(missing_ok=True)
    return {"ok": True, "segments": texts, "message": f"{len(texts)} Segment(e) verarbeitet."}


@app.get("/api/export-log")
def api_export_log() -> Dict[str, Any]:
    with copilot.lock:
        return {"entries": list(copilot.log)}


def build_parser() -> Any:
    import argparse

    parser = argparse.ArgumentParser(description="Phase 3 dashboard for the live meeting copilot")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8877)
    return parser


def is_loopback(host: str) -> bool:
    """Only bind addresses whose Host header the TrustedHostMiddleware accepts."""
    return host in LOCAL_HOSTS


if __name__ == "__main__":
    import uvicorn

    args = build_parser().parse_args()
    if not is_loopback(args.host):
        raise SystemExit(
            f"Refusing to bind to {args.host}: the dashboard has no authentication and exposes the "
            f"full transcript. Supported hosts: {', '.join(LOCAL_HOSTS)}. Bind to 127.0.0.1 and use an SSH tunnel (ssh -L 8877:127.0.0.1:8877 host) "
            "for remote access."
        )
    uvicorn.run(app, host=args.host, port=args.port)
