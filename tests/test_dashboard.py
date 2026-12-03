"""Dashboard tests with Whisper and audio stubbed out (no model download needed)."""
import io
import sys
import threading
import time
import types
import wave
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
    return TestClient(phase3_dashboard.app, base_url="http://127.0.0.1", headers={"X-Copilot-Request": "1"})


def make_wav(frames: int = 160) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * frames)
    return buf.getvalue()


def test_rejects_non_local_host_header(client):
    assert client.get("/api/state", headers={"host": "evil.example"}).status_code == 400


def test_is_loopback():
    assert phase3_dashboard.is_loopback("127.0.0.1")
    assert phase3_dashboard.is_loopback("localhost")
    # Not accepted by the Host allowlist, so not offered as bind addresses.
    assert not phase3_dashboard.is_loopback("::1")
    assert not phase3_dashboard.is_loopback("127.0.0.2")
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
            "/api/upload-wav", files={"file": ("a.wav", make_wav(), "audio/wav")}, data={"speaker": "u"}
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
    monkeypatch.setattr(phase3_dashboard, "MAX_UPLOAD_BYTES", 100)
    r = client.post("/api/upload-wav", files={"file": ("a.wav", make_wav(500), "audio/wav")})
    assert r.status_code == 413
    assert list(tmp_path.iterdir()) == []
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


def test_post_without_csrf_header_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(phase3_dashboard.tempfile, "tempdir", str(tmp_path))
    bare = TestClient(phase3_dashboard.app, base_url="http://127.0.0.1")
    before = len(phase3_dashboard.copilot.log)
    r = bare.post("/api/upload-wav", files={"file": ("a.wav", make_wav(), "audio/wav")})
    assert r.status_code == 403
    assert len(phase3_dashboard.copilot.log) == before
    assert list(tmp_path.iterdir()) == []


def test_cross_origin_post_is_rejected(client):
    r = client.post("/api/inject", json={"text": "x"}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    ok = client.post("/api/inject", json={"text": "Hallo zusammen hier"}, headers={"Origin": "http://127.0.0.1"})
    assert ok.status_code == 200


def test_request_body_limit_applies_before_multipart_parsing(client, monkeypatch):
    monkeypatch.setattr(phase3_dashboard, "MAX_UPLOAD_BYTES", 10)
    monkeypatch.setattr(phase3_dashboard, "MULTIPART_OVERHEAD_BYTES", 10)
    parsed = []
    monkeypatch.setattr(phase3_dashboard, "save_wav_upload", lambda *a: parsed.append(a))
    r = client.post("/api/upload-wav", files={"file": ("a.wav", b"x" * 1000, "audio/wav")})
    assert r.status_code == 413
    assert parsed == []

    def chunked():
        for _ in range(10):
            yield b"x" * 100

    r = client.post(
        "/api/upload-wav",
        content=chunked(),
        headers={"Content-Type": "multipart/form-data; boundary=b"},
    )
    assert r.status_code == 413
    assert parsed == []


@pytest.mark.parametrize("body", [b"", b"not a wav at all", b"RIFF0000"])
def test_invalid_wav_returns_400(client, monkeypatch, tmp_path, body):
    monkeypatch.setattr(phase3_dashboard.tempfile, "tempdir", str(tmp_path))
    r = client.post("/api/upload-wav", files={"file": ("../evil.exe", body, "audio/wav")})
    assert r.status_code == 400
    assert list(tmp_path.iterdir()) == []


def test_undecodable_wav_returns_422(client, monkeypatch, tmp_path):
    monkeypatch.setattr(phase3_dashboard.tempfile, "tempdir", str(tmp_path))

    def broken(*a, **k):
        raise ValueError("Invalid data found when processing input")

    monkeypatch.setattr(phase3_dashboard.copilot, "process_wav_file", broken)
    r = client.post("/api/upload-wav", files={"file": ("a.wav", make_wav(), "audio/wav")})
    assert r.status_code == 422
    assert list(tmp_path.iterdir()) == []


def test_snapshot_recent_zero_and_negative():
    phase3_dashboard.copilot.log.clear()
    phase3_dashboard.copilot.process_text("Hallo zusammen hier", speaker="x")
    assert phase3_dashboard.copilot.snapshot(recent=0)["recent"] == []
    assert len(phase3_dashboard.copilot.snapshot(recent=1)["recent"]) == 1
    with pytest.raises(ValueError):
        phase3_dashboard.copilot.snapshot(recent=-1)
