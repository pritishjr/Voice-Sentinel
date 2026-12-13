"""Frozen heterogeneous FP16 model runner (CM1 XLS-R, CM2 Wav2Vec2, ASV WavLM-SV, Whisper ASR)."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    AutoModelForAudioXVector,
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
)

from voice_sentinel.audio.dsp import TARGET_SR, _ulaw_compand, ensure_mono_float32, rms_normalize

logger = logging.getLogger(__name__)

CM1_MODEL_ID = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
CM2_MODEL_ID = "mo-thecreator/Deepfake-audio-detection"
ASV_MODEL_ID = "microsoft/wavlm-base-plus-sv"
ASR_MODEL_ID = "openai/whisper-base.en"

BONAFIDE_TOKENS = ("bonafide", "bona_fide", "real", "human", "genuine", "authentic")
SPOOF_TOKENS = ("spoof", "fake", "deepfake", "synthetic", "ai", "clone")


@dataclass
class CMInferenceOutput:
    cm1_margin: float
    cm1_bonafide_prob: float
    cm2_margin: float
    cm2_bonafide_prob: float
    ssl_embedding: np.ndarray


class ModelBackend(Protocol):
    @property
    def device_name(self) -> str: ...

    @property
    def model_versions(self) -> dict[str, str]: ...

    def infer_cm(self, audio: np.ndarray, sr: int = TARGET_SR) -> CMInferenceOutput: ...

    def infer_purification_delta(
        self, audio: np.ndarray, raw_cm1_margin: float, sr: int = TARGET_SR
    ) -> tuple[float, float]: ...

    def extract_speaker_embedding(self, audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray: ...

    def transcribe(self, audio: np.ndarray, sr: int = TARGET_SR) -> str: ...


def resolve_bonafide_spoof_indices(id2label: dict[int, str] | dict[str, str]) -> tuple[int, int]:
    """Safely determine (bonafide_idx, spoof_idx) from Hugging Face config.id2label."""
    normalized = {int(k): str(v).lower().strip() for k, v in id2label.items()}
    bonafide_idx: int | None = None
    spoof_idx: int | None = None

    for idx, label in normalized.items():
        if any(tok in label for tok in BONAFIDE_TOKENS):
            bonafide_idx = idx
        if any(tok in label for tok in SPOOF_TOKENS):
            spoof_idx = idx

    if bonafide_idx is not None and spoof_idx is not None and bonafide_idx != spoof_idx:
        return bonafide_idx, spoof_idx
    if bonafide_idx is not None:
        other = [i for i in normalized if i != bonafide_idx]
        return bonafide_idx, (other[0] if other else 1 - bonafide_idx)
    if spoof_idx is not None:
        other = [i for i in normalized if i != spoof_idx]
        return (other[0] if other else 1 - spoof_idx), spoof_idx
    return 0, 1


def make_purified_views(audio: np.ndarray, sr: int = TARGET_SR) -> tuple[np.ndarray, np.ndarray]:
    """Generate two lightweight test-time purified views to disrupt gradient perturbations."""
    arr = ensure_mono_float32(audio)
    rng = np.random.default_rng(1337)

    # View A: -42 dBFS Gaussian noise + 0.5% speed jitter (breaks phase-locked perturbations)
    noise = rng.standard_normal(arr.size).astype(np.float32) * 0.008
    jittered = signal.resample_poly(arr + noise, 201, 200).astype(np.float32)
    if jittered.size >= arr.size:
        view_a = jittered[: arr.size]
    else:
        view_a = np.pad(jittered, (0, arr.size - jittered.size))
    view_a = np.clip(view_a, -0.98, 0.98).astype(np.float32)

    # View B: Mild low-pass (4.2 kHz) + mu-law companding bottleneck (strips high-freq noise)
    sos = signal.butter(4, 4200.0, btype="lowpass", fs=sr, output="sos")
    view_b = _ulaw_compand(signal.sosfilt(sos, arr).astype(np.float32))
    return view_a, view_b


class FrozenModelEngine:
    """Thread-safe FP16 GPU model host for Voice Sentinel Live Demo."""

    def __init__(
        self,
        cm1_id: str = CM1_MODEL_ID,
        cm2_id: str = CM2_MODEL_ID,
        asv_id: str = ASV_MODEL_ID,
        asr_id: str = ASR_MODEL_ID,
        device: str | None = None,
    ) -> None:
        self.cm1_id = cm1_id
        self.cm2_id = cm2_id
        self.asv_id = asv_id
        self.asr_id = asr_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._lock = threading.Lock()
        self._loaded = False

        self._cm1_fe = None
        self._cm1_model = None
        self._cm1_idx = (0, 1)

        self._cm2_fe = None
        self._cm2_model = None
        self._cm2_idx = (0, 1)

        self._asv_fe = None
        self._asv_model = None

        self._asr_proc = None
        self._asr_model = None

    @property
    def device_name(self) -> str:
        if self.device.startswith("cuda") and torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        return "CPU"

    @property
    def model_versions(self) -> dict[str, str]:
        return {
            "cm1": f"{self.cm1_id} ({'fp16' if self.dtype == torch.float16 else 'fp32'})",
            "cm2": f"{self.cm2_id} ({'fp16' if self.dtype == torch.float16 else 'fp32'})",
            "asv": f"{self.asv_id} ({'fp16' if self.dtype == torch.float16 else 'fp32'})",
            "asr": f"{self.asr_id} ({'fp16' if self.dtype == torch.float16 else 'fp32'})",
            "replay": "deterministic-dsp-v1.0",
        }

    @staticmethod
    def _load_hf(loader, model_id: str, **kwargs):
        try:
            return loader.from_pretrained(model_id, local_files_only=True, **kwargs)
        except Exception:
            return loader.from_pretrained(model_id, **kwargs)

    def preload(self) -> None:
        with self._lock:
            if self._loaded:
                return
            logger.info(
                "Loading frozen Voice Sentinel models onto %s (%s)...", self.device_name, self.dtype
            )

            # 1. Primary CM1 (XLS-R 300M)
            self._cm1_fe = self._load_hf(AutoFeatureExtractor, self.cm1_id)
            self._cm1_model = (
                self._load_hf(AutoModelForAudioClassification, self.cm1_id, dtype=self.dtype)
                .to(self.device)
                .eval()
            )
            self._cm1_idx = resolve_bonafide_spoof_indices(self._cm1_model.config.id2label)
            logger.info(
                "CM1 loaded: %s labels=%s -> bonafide=%d spoof=%d",
                self.cm1_id,
                self._cm1_model.config.id2label,
                *self._cm1_idx,
            )

            # 2. Secondary CM2 (Wav2Vec2-Base)
            self._cm2_fe = self._load_hf(AutoFeatureExtractor, self.cm2_id)
            self._cm2_model = (
                self._load_hf(AutoModelForAudioClassification, self.cm2_id, dtype=self.dtype)
                .to(self.device)
                .eval()
            )
            self._cm2_idx = resolve_bonafide_spoof_indices(self._cm2_model.config.id2label)
            logger.info(
                "CM2 loaded: %s labels=%s -> bonafide=%d spoof=%d",
                self.cm2_id,
                self._cm2_model.config.id2label,
                *self._cm2_idx,
            )

            # 3. Frozen ASV (WavLM-Base+ SV)
            self._asv_fe = self._load_hf(AutoFeatureExtractor, self.asv_id)
            self._asv_model = (
                self._load_hf(AutoModelForAudioXVector, self.asv_id, dtype=self.dtype)
                .to(self.device)
                .eval()
            )
            logger.info("ASV loaded: %s", self.asv_id)

            # 4. Active Liveness ASR (Whisper-Base.en)
            self._asr_proc = self._load_hf(AutoProcessor, self.asr_id)
            self._asr_model = (
                self._load_hf(AutoModelForSpeechSeq2Seq, self.asr_id, dtype=self.dtype)
                .to(self.device)
                .eval()
            )
            logger.info("ASR loaded: %s", self.asr_id)

            self._loaded = True

        # Single-pass GPU kernel warmup so the very first live request runs at steady-state <100ms
        dummy = np.zeros(TARGET_SR * 2, dtype=np.float32)
        self.infer_cm(dummy, sr=TARGET_SR)
        self.extract_speaker_embedding(dummy, sr=TARGET_SR)

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.preload()

    def _prep_audio(self, audio: np.ndarray, max_seconds: float = 6.0) -> np.ndarray:
        arr = rms_normalize(ensure_mono_float32(audio), target_rms=0.08)
        max_len = int(max_seconds * TARGET_SR)
        if arr.size > max_len:
            arr = arr[-max_len:]
        return arr

    @torch.inference_mode()
    def infer_cm(self, audio: np.ndarray, sr: int = TARGET_SR) -> CMInferenceOutput:
        self._ensure_loaded()
        arr = self._prep_audio(audio)

        with self._lock:
            # CM1 (XLS-R 300M) + penultimate hidden state tap for OOD distance
            in1 = self._cm1_fe(arr, sampling_rate=sr, return_tensors="pt", padding=True)
            in1 = {
                k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else None)
                for k, v in in1.items()
            }
            out1 = self._cm1_model(**in1, output_hidden_states=True)
            logits1 = out1.logits[0].float()
            probs1 = F.softmax(logits1, dim=-1)
            b1, s1 = self._cm1_idx
            cm1_margin = float((logits1[b1] - logits1[s1]).item())
            cm1_prob = float(probs1[b1].item())
            ssl_emb = out1.hidden_states[-1].float().mean(dim=1)[0]
            ssl_emb = F.normalize(ssl_emb, dim=-1).cpu().numpy().astype(np.float32)

            # CM2 (Wav2Vec2-Base complementary branch)
            in2 = self._cm2_fe(arr, sampling_rate=sr, return_tensors="pt", padding=True)
            in2 = {
                k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else None)
                for k, v in in2.items()
            }
            out2 = self._cm2_model(**in2)
            logits2 = out2.logits[0].float()
            probs2 = F.softmax(logits2, dim=-1)
            b2, s2 = self._cm2_idx
            cm2_margin = float((logits2[b2] - logits2[s2]).item())
            cm2_prob = float(probs2[b2].item())

        return CMInferenceOutput(
            cm1_margin=cm1_margin,
            cm1_bonafide_prob=cm1_prob,
            cm2_margin=cm2_margin,
            cm2_bonafide_prob=cm2_prob,
            ssl_embedding=ssl_emb,
        )

    @torch.inference_mode()
    def infer_purification_delta(
        self, audio: np.ndarray, raw_cm1_margin: float, sr: int = TARGET_SR
    ) -> tuple[float, float]:
        """Run CM1 on both purified views in one GPU micro-batch; return (delta, mean_purified_margin)."""
        self._ensure_loaded()
        arr = self._prep_audio(audio)
        view_a, view_b = make_purified_views(arr, sr=sr)

        with self._lock:
            batch = self._cm1_fe(
                [view_a, view_b], sampling_rate=sr, return_tensors="pt", padding=True
            )
            batch = {
                k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else None)
                for k, v in batch.items()
            }
            logits = self._cm1_model(**batch).logits.float()
            b1, s1 = self._cm1_idx
            margins = (logits[:, b1] - logits[:, s1]).cpu().numpy()

        mean_purified = float(np.mean(margins))
        delta = abs(raw_cm1_margin - mean_purified)
        return round(delta, 3), round(mean_purified, 3)

    @torch.inference_mode()
    def extract_speaker_embedding(self, audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
        self._ensure_loaded()
        arr = self._prep_audio(audio, max_seconds=8.0)

        with self._lock:
            inp = self._asv_fe(arr, sampling_rate=sr, return_tensors="pt")
            inp = {
                k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else None)
                for k, v in inp.items()
            }
            emb = self._asv_model(**inp).embeddings.float()
            emb = F.normalize(emb, dim=-1)[0].cpu().numpy().astype(np.float32)
        return emb

    @torch.inference_mode()
    def transcribe(self, audio: np.ndarray, sr: int = TARGET_SR) -> str:
        self._ensure_loaded()
        arr = self._prep_audio(audio, max_seconds=12.0)

        with self._lock:
            inputs = self._asr_proc(arr, sampling_rate=sr, return_tensors="pt")
            feats = inputs.input_features.to(self.device, dtype=self.dtype)
            generated = self._asr_model.generate(feats, max_new_tokens=48)
            text = self._asr_proc.batch_decode(generated, skip_special_tokens=True)[0]
        return text.strip()
