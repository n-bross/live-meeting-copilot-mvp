"""Dashboard tests with Whisper and audio stubbed out (no model download needed)."""
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class FakeWhisperModel:
    def __init__(self, *args, **kwargs):
        pass

    def transcribe(self, path, **kwargs):
        time.sleep(0.3)
        return iter([types.SimpleNamespace(text="Alex, prüf den Vertrag!")]), None


sys.modules.setdefault("faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisperModel))
sys.modules.setdefault("sounddevice", None)
sys.modules.setdefault("pynput", None)

from fastapi.testclient import TestClient  # noqa: E402

import phase3_dashboard  # noqa: E402


@pytest.fixture()
def client():
    phase3_dashboard.copilot.log.clear()
    return TestClient(phase3_dashboard.app, base_url="http://127.0.0.1")


def test_rejects_non_local_host_header(client):
    assert client.get("/api/state", headers={"host": "evil.example"}).status_code == 400


def test_is_loopback():
    assert phase3_dashboard.is_loopback("127.0.0.1")
    assert phase3_dashboard.is_loopback("::1")
    assert phase3_dashboard.is_loopback("localhost")
    assert not phase3_dashboard.is_loopback("0.0.0.0")
    assert not phase3_dashboard.is_loopback("192.168.1.10")


def test_page_does_not_render_untrusted_fields_as_html(client):
    html = client.get("/").text
    assert "innerHTML" not in html
    assert "textContent" in html


def test_upload_cleans_up_and_does_not_block_loop(client, monkeypatch, tmp_path):
    monkeypatch.setattr(phase3_dashboard.tempfile, "tempdir", str(tmp_path))
    result = {}

    def upload():
        result["r"] = client.post(
            "/api/upload-wav", files={"file": ("a.wav", b"RIFF0000", "audio/wav")}, data={"speaker": "u"}
        )

    t = threading.Thread(target=upload)
    t.start()
    time.sleep(0.1)
    start = time.monotonic()
    assert client.get("/api/state").status_code == 200
    assert time.monotonic() - start < 0.25, "state polling blocked by transcription"
    t.join()
    assert result["r"].json()["segments"] == ["Alex, prüf den Vertrag!"]
    assert list(tmp_path.iterdir()) == []


def test_upload_size_limit(client, monkeypatch, tmp_path):
    monkeypatch.setattr(phase3_dashboard.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(phase3_dashboard, "MAX_UPLOAD_BYTES", 10)
    r = client.post("/api/upload-wav", files={"file": ("a.wav", b"x" * 100, "audio/wav")})
    assert r.status_code == 413
    assert list(tmp_path.iterdir()) == []


def test_inject_and_state_snapshot(client):
    assert client.post("/api/inject", json={"text": "Alex, schick das Angebot!", "speaker": "<b>x</b>"}).status_code == 200
    data = client.get("/api/state").json()
    assert data["count"] == 1 and data["last_task"].endswith("schick das Angebot!")


def test_write_log_utf8(tmp_path):
    out = tmp_path / "logs" / "s.json"
    phase3_dashboard.copilot.process_text("Grüße — ✓", speaker="t")
    phase3_dashboard.copilot.write_log(str(out))
    assert "Grüße — ✓" in out.read_text(encoding="utf-8")


def test_chunk_seconds_validation():
    import argparse
    import phase2_live_copilot as p2

    for bad in ["nan", "inf", "0", "-1", "0.00001"]:
        with pytest.raises((argparse.ArgumentTypeError, ValueError)):
            p2.chunk_seconds_arg(bad)
    assert p2.chunk_seconds_arg("2.5") == 2.5
