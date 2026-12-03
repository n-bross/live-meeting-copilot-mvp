from __future__ import annotations

import argparse
import json
import math
import os
import queue
import re
import sys
import tempfile
import threading
import time
import wave
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from faster_whisper import WhisperModel

from live_copilot import (
    NAME_HINTS_DEFAULT,
    Classification,
    LiveCopilotState,
    Utterance,
)

try:
    import sounddevice as sd
except Exception as exc:  # pragma: no cover - import fallback for degraded environments
    sd = None
    SOUNDDEVICE_IMPORT_ERROR = exc
else:
    SOUNDDEVICE_IMPORT_ERROR = None

try:
    from pynput import keyboard as pynput_keyboard
except Exception:
    pynput_keyboard = None

MAX_QUEUED_CHUNKS = 8
SAMPLERATE = 16000
MAX_CHUNK_SECONDS = 300.0


class WhisperTranscriber:
    def __init__(self, model_name: str = "tiny", language: str = "de") -> None:
        self.model_name = model_name
        self.language = language
        self.model = WhisperModel(model_name, device="cpu", compute_type="int8")
        # One transcription at a time (live worker and dashboard uploads share the model).
        self._lock = threading.Lock()

    def transcribe_segments(self, wav_path: str) -> List[str]:
        with self._lock:
            segments, _ = self.model.transcribe(
                wav_path,
                language=self.language,
                vad_filter=True,
                beam_size=1,
                best_of=1,
                condition_on_previous_text=False,
            )
            # Segments are a lazy generator; consume it while holding the lock.
            return [normalize_spacing(segment.text) for segment in segments if segment.text and segment.text.strip()]

    def transcribe_wav(self, wav_path: str) -> str:
        return normalize_spacing(" ".join(self.transcribe_segments(wav_path)))


class AudioRecorder:
    def __init__(self, samplerate: int = SAMPLERATE, channels: int = 1, chunk_seconds: float = 4.0) -> None:
        self.samplerate = samplerate
        self.channels = channels
        self.chunk_seconds = chunk_seconds
        # Bounded: if transcription falls behind, drop audio instead of growing
        # memory and latency without limit.
        self.audio_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=MAX_QUEUED_CHUNKS)
        self.dropped_chunks = 0
        self.stream = None

    def available(self) -> Tuple[bool, str]:
        if sd is None:
            return False, f"sounddevice unavailable: {SOUNDDEVICE_IMPORT_ERROR}"
        try:
            devices = sd.query_devices()
            default_in, _ = sd.default.device
            if default_in is None or int(default_in) < 0:
                return False, "no default input device"
            if len(devices) == 0:
                return False, "no audio devices found"
            return True, "ok"
        except Exception as exc:
            return False, str(exc)

    def start(self) -> None:
        ok, reason = self.available()
        if not ok:
            raise RuntimeError(f"Audio unavailable: {reason}")

        blocksize = int(self.samplerate * self.chunk_seconds)

        def callback(indata, frames, time_info, status):
            if status:
                print(f"[audio-status] {status}", file=sys.stderr)
            try:
                self.audio_queue.put_nowait(indata.copy())
            except queue.Full:
                self.dropped_chunks += 1
                print(f"[audio] transcription is behind; dropped chunk ({self.dropped_chunks} total)", file=sys.stderr)

        self.stream = sd.InputStream(
            samplerate=self.samplerate,
            channels=self.channels,
            dtype="float32",
            blocksize=blocksize,
            callback=callback,
        )
        self.stream.start()

    def stop(self) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None


def normalize_spacing(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


class LiveMeetingCopilot:
    def __init__(self, my_names: List[str], model_name: str = "tiny", language: str = "de") -> None:
        self.state = LiveCopilotState(my_names=my_names)
        self.transcriber = WhisperTranscriber(model_name=model_name, language=language)
        self.log: List[dict] = []
        # Serializes ingest + log append so state, history and log agree on order.
        self.lock = threading.RLock()

    def process_text(self, text: str, speaker: str = "speaker") -> Classification:
        with self.lock:
            utterance = Utterance(speaker=speaker, text=text, timestamp=time.strftime("%H:%M:%S"))
            classification = self.state.ingest(utterance)
            entry = {
                "timestamp": utterance.timestamp,
                "speaker": speaker,
                "text": text,
                "classification": asdict(classification),
            }
            self.log.append(entry)
        print(f"[{utterance.timestamp}] [{speaker}] {text}")
        print(f"  -> kind={classification.kind} confidence={classification.confidence:.2f} mentions_me={classification.mentions_me} directed_to_me={classification.directed_to_me}")
        print(f"  -> reason={classification.reason}")
        return classification

    def process_wav_file(self, wav_path: str, speaker: str = "speaker") -> List[str]:
        texts = self.transcriber.transcribe_segments(wav_path)
        if not texts:
            print(f"[skip] no speech detected in {wav_path}")
            return []
        for text in texts:
            self.process_text(text, speaker=speaker)
        return texts

    def snapshot(self, recent: int = 12) -> Dict[str, Any]:
        """Consistent view of question/task/log, taken under the ingest lock."""
        if recent < 0:
            raise ValueError("recent must be >= 0")
        with self.lock:
            return {
                "last_question": self.state.answer_last_question(),
                "last_task": self.state.show_last_task_for_me(),
                "recent": list(self.log[-recent:]) if recent else [],
                "count": len(self.log),
            }

    def write_log(self, path: str) -> None:
        with self.lock:
            data = json.dumps(self.log, indent=2, ensure_ascii=False)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(data, encoding="utf-8")


def write_temp_wav(samples: np.ndarray, samplerate: int) -> str:
    samples = np.clip(samples, -1.0, 1.0)
    pcm = (samples * 32767).astype(np.int16)
    if pcm.ndim == 1:
        pcm = pcm[:, None]

    fd, path = tempfile.mkstemp(suffix=".wav", prefix="copilot_chunk_")
    try:
        with os.fdopen(fd, "wb") as fh, wave.open(fh, "wb") as wf:
            wf.setnchannels(pcm.shape[1])
            wf.setsampwidth(2)
            wf.setframerate(samplerate)
            wf.writeframes(pcm.tobytes())
    except BaseException:
        # The caller never sees this path, so remove the partial file here.
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    return path


def start_hotkeys(copilot: LiveMeetingCopilot) -> Optional[object]:
    # Only the X11 backend (Linux) needs DISPLAY; macOS and Windows do not.
    x11_without_display = sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
    if pynput_keyboard is None or x11_without_display:
        print("[hotkeys] global hotkeys unavailable; using stdin commands")
        return None

    # GlobalHotKeys canonicalizes keys, so left and right Cmd/Shift both work.
    hotkeys = {
        "<cmd>+<shift>+a": lambda: print(copilot.state.answer_last_question() or "LAST_QUESTION: none"),
        "<cmd>+<shift>+t": lambda: print(copilot.state.show_last_task_for_me() or "LAST_TASK_FOR_ME: none"),
    }
    try:
        listener = pynput_keyboard.GlobalHotKeys(hotkeys)
        listener.start()
    except Exception as exc:
        print(f"[hotkeys] global hotkeys unavailable ({exc!r}); using stdin commands")
        return None
    print("[hotkeys] Cmd+Shift+A => last question, Cmd+Shift+T => last task")
    return listener


def run_file_mode(args: argparse.Namespace) -> int:
    copilot = LiveMeetingCopilot(my_names=args.names, model_name=args.model, language=args.language)
    for wav_path in args.wav:
        copilot.process_wav_file(wav_path, speaker=args.speaker)
    if args.log_json:
        copilot.write_log(args.log_json)
    print(copilot.state.answer_last_question() or "LAST_QUESTION: none")
    print(copilot.state.show_last_task_for_me() or "LAST_TASK_FOR_ME: none")
    return 0


def run_live_mode(args: argparse.Namespace) -> int:
    recorder = AudioRecorder(chunk_seconds=args.chunk_seconds)
    ok, reason = recorder.available()
    if not ok:
        print(f"Microphone mode unavailable: {reason}")
        print("Use --wav file1.wav [file2.wav ...] for verification in this environment.")
        return 2

    copilot = LiveMeetingCopilot(my_names=args.names, model_name=args.model, language=args.language)
    hotkey_listener = start_hotkeys(copilot)
    recorder.start()
    print("Live mode started.")
    print("Type /answer, /task, /ask <prompt>, /quit in stdin fallback mode.")

    stop_event = threading.Event()

    def worker() -> None:
        while not stop_event.is_set():
            try:
                chunk = recorder.audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            wav_path: Optional[str] = None
            try:
                wav_path = write_temp_wav(chunk, recorder.samplerate)
                copilot.process_wav_file(wav_path)
            except Exception as exc:  # keep the only worker alive; skip this chunk
                print(f"[worker] chunk failed, skipping: {exc!r}", file=sys.stderr)
            finally:
                if wav_path is not None:
                    try:
                        Path(wav_path).unlink(missing_ok=True)
                    except OSError as exc:  # must not kill the only worker
                        print(f"[worker] could not remove {wav_path}: {exc!r}", file=sys.stderr)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    try:
        while True:
            try:
                command = input().strip()
            except (EOFError, KeyboardInterrupt):  # Ctrl+D / Ctrl+C => quit
                break
            if command == "/quit":
                break
            if command == "/answer":
                print(copilot.state.answer_last_question() or "LAST_QUESTION: none")
            elif command == "/task":
                print(copilot.state.show_last_task_for_me() or "LAST_TASK_FOR_ME: none")
            elif command.startswith("/ask "):
                print(copilot.state.search_custom(command[5:]))
            elif command.startswith("/inject "):
                copilot.process_text(command[8:], speaker="manual")
            elif command:
                print("Unknown command. Use /answer /task /ask <prompt> /inject <text> /quit")
    finally:
        try:
            recorder.stop()
        finally:
            # A device error on stop must not lose the transcript.
            stop_event.set()
            # Let the worker finish its current chunk so its temp WAV gets removed.
            thread.join()
            try:
                if hotkey_listener is not None:
                    hotkey_listener.stop()
            finally:
                if args.log_json:
                    copilot.write_log(args.log_json)
    return 0


def chunk_seconds_arg(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from None
    if not math.isfinite(seconds) or not 0 < seconds <= MAX_CHUNK_SECONDS or int(SAMPLERATE * seconds) < 1:
        raise argparse.ArgumentTypeError(
            f"must be a positive duration of at most {MAX_CHUNK_SECONDS:g} seconds (at least one audio frame)"
        )
    return seconds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 2 live meeting copilot: mic + whisper + hotkey/stdin actions")
    parser.add_argument("--wav", nargs="*", default=[], help="Transcribe one or more WAV files instead of using the microphone")
    parser.add_argument("--speaker", default="speaker", help="Speaker label for file mode")
    parser.add_argument("--model", default="tiny", help="faster-whisper model name")
    parser.add_argument("--language", default="de", help="language hint for whisper")
    parser.add_argument("--chunk-seconds", type=chunk_seconds_arg, default=4.0, help="microphone chunk length")
    parser.add_argument("--names", nargs="+", default=NAME_HINTS_DEFAULT.copy(), help="names that count as me")
    parser.add_argument("--log-json", default="", help="optional JSON log output path")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.wav:
        return run_file_mode(args)
    return run_live_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
