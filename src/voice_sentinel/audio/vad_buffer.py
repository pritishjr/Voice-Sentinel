"""Silero VAD speech gating and ephemeral RAM sliding ring buffer."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from voice_sentinel.audio.dsp import TARGET_SR, ensure_mono_float32


@dataclass
class VADResult:
    voiced_audio: np.ndarray
    voiced_duration_ms: int
    total_duration_ms: int
    speech_onset_ms: float | None
    segments_ms: list[tuple[int, int]]


class SileroVADGate:
    """Strips leading/trailing silence before CM inference to prevent silence-padding shortcuts."""

    def __init__(self, threshold: float = 0.42) -> None:
        self.threshold = threshold
        self._model = load_silero_vad()
        self._lock = threading.Lock()

    def extract_voiced(self, audio: np.ndarray, sr: int = TARGET_SR) -> VADResult:
        arr = ensure_mono_float32(audio)
        total_ms = int(round(arr.size * 1000.0 / sr))
        if arr.size < 512:
            return VADResult(
                voiced_audio=np.zeros(0, dtype=np.float32),
                voiced_duration_ms=0,
                total_duration_ms=total_ms,
                speech_onset_ms=None,
                segments_ms=[],
            )

        tensor = torch.from_numpy(arr)
        with self._lock:
            timestamps = get_speech_timestamps(
                tensor,
                self._model,
                sampling_rate=sr,
                threshold=self.threshold,
                min_speech_duration_ms=120,
                min_silence_duration_ms=100,
                speech_pad_ms=200,
            )
        if not timestamps:
            # Energy fallback for heavily degraded/very soft signals
            rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
            if rms > 0.015:
                return VADResult(
                    voiced_audio=arr.copy(),
                    voiced_duration_ms=total_ms,
                    total_duration_ms=total_ms,
                    speech_onset_ms=0.0,
                    segments_ms=[(0, total_ms)],
                )
            return VADResult(
                voiced_audio=np.zeros(0, dtype=np.float32),
                voiced_duration_ms=0,
                total_duration_ms=total_ms,
                speech_onset_ms=None,
                segments_ms=[],
            )

        # Trim leading/trailing silence without hard-splicing internal pauses (which creates phase clicks)
        first_start = int(timestamps[0]["start"])
        last_end = int(timestamps[-1]["end"])
        trimmed = arr[first_start:last_end].copy().astype(np.float32)
        segments_ms = [
            (int(round(seg["start"] * 1000.0 / sr)), int(round(seg["end"] * 1000.0 / sr)))
            for seg in timestamps
        ]
        onset_ms = float(segments_ms[0][0])
        voiced_samples = sum(int(seg["end"]) - int(seg["start"]) for seg in timestamps)
        voiced_ms = int(round(voiced_samples * 1000.0 / sr))
        return VADResult(
            voiced_audio=trimmed,
            voiced_duration_ms=voiced_ms,
            total_duration_ms=total_ms,
            speech_onset_ms=onset_ms,
            segments_ms=segments_ms,
        )


class EphemeralRingBuffer:
    """Bounded RAM audio ring buffer with 500ms hop stride and explicit zeroization."""

    def __init__(
        self,
        sr: int = TARGET_SR,
        window_seconds: float = 3.0,
        min_voiced_seconds: float = 2.0,
        hop_seconds: float = 0.5,
    ) -> None:
        self.sr = sr
        self.max_samples = int(window_seconds * sr)
        self.min_samples = int(min_voiced_seconds * sr)
        self.hop_samples = int(hop_seconds * sr)
        self._buf = np.zeros(0, dtype=np.float32)
        self._since_hop = 0
        self.hop_index = 0

    def append(self, samples: np.ndarray) -> bool:
        """Append audio samples; returns True when a new sliding hop window is ready."""
        arr = ensure_mono_float32(samples)
        if arr.size == 0:
            return False
        combined = np.concatenate([self._buf, arr])
        if combined.size > self.max_samples:
            # Wipe evicted memory before dropping reference
            evicted = combined[: combined.size - self.max_samples]
            evicted.fill(0.0)
            combined = combined[-self.max_samples :].copy()
        self._buf = combined
        self._since_hop += arr.size
        if self._buf.size >= self.min_samples and self._since_hop >= self.hop_samples:
            self._since_hop = 0
            self.hop_index += 1
            return True
        return False

    def snapshot(self) -> np.ndarray:
        return self._buf.copy()

    @property
    def duration_ms(self) -> int:
        return int(round(self._buf.size * 1000.0 / self.sr))

    def zeroize(self) -> None:
        """Overwrite RAM audio buffer with zeros (ephemeral privacy default)."""
        if self._buf.size:
            self._buf.fill(0.0)
        self._buf = np.zeros(0, dtype=np.float32)
        self._since_hop = 0
