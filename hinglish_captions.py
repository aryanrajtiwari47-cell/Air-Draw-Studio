"""
Live Romanized Hinglish Closed-Captions (CC) Module (hinglish_captions.py)
-------------------------------------------------------------------------
- Offline Hinglish speech-to-text using `abhishekgautamm/whisper-base-hinglish` via `faster-whisper`.
- Downloads CTranslate2 int8 weights from the required `ct2/int8/*` subfolder via `huggingface_hub.snapshot_download`.
- Runs mono 16 kHz audio capture (`sounddevice`) and STT inference on a background `daemon=True` thread
  so the main OpenCV + MediaPipe video loop never blocks or stutters.
- Includes an amplitude silence gate (`np.abs(audio).mean() < 0.008`), thread-safe caption storage,
  4-second stale-caption auto-clear, and a semi-transparent wrapped subtitle bar overlay.
"""

import os
import threading
import time
import cv2
import numpy as np

try:
    import sounddevice as sd
    SD_AVAILABLE = True
except ImportError:
    sd = None
    SD_AVAILABLE = False

try:
    from huggingface_hub import snapshot_download
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except ImportError:
    snapshot_download = None
    WhisperModel = None
    WHISPER_AVAILABLE = False


class HinglishCaptioner:
    """Thread-safe offline Romanized Hinglish closed-caption engine."""

    SAMPLE_RATE = 16000
    CHUNK_SECONDS = 2.8
    SILENCE_THRESHOLD = 0.008
    STALE_CLEAR_SECONDS = 4.0

    def __init__(self, repo_id="abhishekgautamm/whisper-base-hinglish"):
        self.repo_id = repo_id
        self.enabled = False
        self._running = False
        self._worker_thread = None

        self._lock = threading.Lock()
        self._caption_text = ""
        self._last_speech_time = 0.0
        self._status_text = ""

        self._model = None
        self._model_lock = threading.Lock()

    def is_available(self):
        return SD_AVAILABLE and WHISPER_AVAILABLE

    def _load_model(self):
        with self._model_lock:
            if self._model is not None:
                return self._model
            if not WHISPER_AVAILABLE:
                with self._lock:
                    self._status_text = "Install faster-whisper & huggingface-hub to enable CC"
                return None

            with self._lock:
                self._status_text = "Loading Hinglish CC model (ct2/int8)..."

            repo_dir = snapshot_download(
                repo_id=self.repo_id,
                allow_patterns=["ct2/int8/*"],
            )
            model_path = os.path.join(repo_dir, "ct2", "int8")
            self._model = WhisperModel(model_path, device="cpu", compute_type="int8")

            with self._lock:
                self._status_text = ""
            return self._model

    def toggle(self):
        if self.enabled:
            self.stop()
            return False, "Closed Captions (CC): OFF"
        return self.start()

    def start(self):
        if self.enabled:
            return True, "Closed Captions (CC): ON"
        if not SD_AVAILABLE:
            return False, "CC unavailable: sounddevice not installed"
        if not WHISPER_AVAILABLE:
            return False, "CC unavailable: run pip install faster-whisper huggingface-hub"

        self.enabled = True
        self._running = True
        with self._lock:
            self._caption_text = ""
            self._last_speech_time = 0.0
        self._worker_thread = threading.Thread(target=self._capture_and_transcribe_loop, daemon=True)
        self._worker_thread.start()
        return True, "Closed Captions (CC): ON (Hinglish)"

    def stop(self):
        self.enabled = False
        self._running = False
        with self._lock:
            self._caption_text = ""
            self._status_text = ""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=0.4)
        self._worker_thread = None

    def _capture_and_transcribe_loop(self):
        try:
            model = self._load_model()
        except Exception as exc:
            with self._lock:
                self._status_text = f"CC model load error: {str(exc)[:60]}"
            self.enabled = False
            self._running = False
            return

        if model is None:
            self.enabled = False
            self._running = False
            return

        chunk_samples = int(self.SAMPLE_RATE * self.CHUNK_SECONDS)
        audio_lock = threading.Lock()
        ring_buf = np.zeros(0, dtype=np.float32)

        def audio_callback(indata, frames, time_info, status):
            nonlocal ring_buf
            if not self._running:
                return
            mono = indata[:, 0].astype(np.float32, copy=False)
            with audio_lock:
                ring_buf = np.concatenate((ring_buf, mono))

        try:
            with sd.InputStream(
                samplerate=self.SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=audio_callback,
            ):
                while self._running and self.enabled:
                    time.sleep(0.12)
                    audio_chunk = None
                    with audio_lock:
                        if len(ring_buf) >= chunk_samples:
                            audio_chunk = ring_buf[:chunk_samples].copy()
                            ring_buf = ring_buf[chunk_samples:]

                    if audio_chunk is None:
                        continue

                    # Silence gate to skip inference and save CPU
                    if float(np.abs(audio_chunk).mean()) < self.SILENCE_THRESHOLD:
                        continue

                    segments, _ = model.transcribe(
                        audio_chunk,
                        language="en",
                        task="transcribe",
                        repetition_penalty=1.1,
                        no_repeat_ngram_size=3,
                    )
                    text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
                    if text:
                        with self._lock:
                            self._caption_text = text
                            self._last_speech_time = time.time()
        except Exception as exc:
            with self._lock:
                self._status_text = f"Mic/CC error: {str(exc)[:60]}"
            self.enabled = False
            self._running = False

    def get_caption(self):
        if not self.enabled:
            return ""
        now = time.time()
        with self._lock:
            if self._status_text:
                return self._status_text
            if self._caption_text and (now - self._last_speech_time) > self.STALE_CLEAR_SECONDS:
                self._caption_text = ""
            return self._caption_text

    @staticmethod
    def _wrap_text(text, max_width_px, font_scale=0.68, thickness=2):
        words = text.split()
        if not words:
            return []
        lines = []
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            (tw, _), _ = cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            if tw <= max_width_px:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
        return lines[-2:]  # Keep at most 2 clean subtitle lines

    def draw_overlay(self, out):
        """
        Renders a semi-transparent dark subtitle bar at the bottom of the un-mirrored output frame
        with wrapped white Romanized Hinglish text.
        """
        caption = self.get_caption()
        if not caption:
            return

        h, w = out.shape[:2]
        font_scale = 0.68
        thickness = 2
        lines = self._wrap_text(caption, max_width_px=w - 120, font_scale=font_scale, thickness=thickness)
        if not lines:
            return

        line_h = 30
        pad_y = 14
        bar_h = len(lines) * line_h + pad_y * 2
        y1 = h - 48
        y0 = max(96, y1 - bar_h)
        x0, x1 = 44, w - 44

        # Fast ROI alpha blend for semi-transparent dark subtitle bar
        roi = out[y0:y1, x0:x1]
        dark = np.zeros_like(roi)
        dark[:] = (16, 18, 24)
        cv2.addWeighted(dark, 0.72, roi, 0.28, 0.0, roi)
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 210, 255), 1, cv2.LINE_AA)

        for idx, line in enumerate(lines):
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            tx = (w - tw) // 2
            ty = y0 + pad_y + (idx + 1) * line_h - 6
            cv2.putText(out, line, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
            cv2.putText(out, line, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
