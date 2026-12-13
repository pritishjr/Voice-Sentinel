"""CM-gated in-memory speaker enrollment (blocks voiceprint poisoning)."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from voice_sentinel.audio.dsp import TARGET_SR, estimate_bandwidth_and_snr
from voice_sentinel.audio.replay_analyzer import PhysicalReplayAnalyzer
from voice_sentinel.audio.vad_buffer import SileroVADGate
from voice_sentinel.contracts import EnrollmentResult
from voice_sentinel.decision.fusion import CALIBRATION_TABLES, DecisionEngine, score_cm_llrs
from voice_sentinel.models.engine import ModelBackend

logger = logging.getLogger(__name__)


@dataclass
class SpeakerRecord:
    speaker_id: str
    samples_required: int = 3
    embeddings: list[np.ndarray] = field(default_factory=list)
    centroid: np.ndarray | None = None
    # Held in RAM solely for the live demo's one-click "Replay of MY Voice" simulation
    demo_reference_audio: np.ndarray | None = None


class EnrollmentService:
    """Requires multiple varied samples, each passing a strict CM + Replay anti-poisoning gate."""

    def __init__(
        self,
        backend: ModelBackend,
        decision_engine: DecisionEngine,
        vad: SileroVADGate | None = None,
        replay_analyzer: PhysicalReplayAnalyzer | None = None,
        samples_required: int = 3,
        store_path: Path | None = None,
    ) -> None:
        self.backend = backend
        self.decision_engine = decision_engine
        self.vad = vad
        self.replay_analyzer = replay_analyzer or PhysicalReplayAnalyzer()
        self.samples_required = samples_required
        # shortcut: unencrypted local .npz for demo restarts only; replace with AES-256-GCM DB before production
        self.store_path = store_path
        self._records: dict[str, SpeakerRecord] = {}
        self._load_store()

    def _load_store(self) -> None:
        if self.store_path is None or not self.store_path.exists():
            return
        try:
            with np.load(self.store_path, allow_pickle=False) as data:
                speakers = (
                    [str(s) for s in data["speaker_ids"].tolist()] if "speaker_ids" in data else []
                )
                for idx, sid in enumerate(speakers):
                    embs = [e.astype(np.float32) for e in data[f"emb_{idx}"]]
                    req = int(data[f"req_{idx}"])
                    ref = data[f"ref_{idx}"].astype(np.float32) if f"ref_{idx}" in data else None
                    rec = SpeakerRecord(
                        speaker_id=sid,
                        samples_required=req,
                        embeddings=embs,
                        demo_reference_audio=ref,
                    )
                    if self._is_enrolled(rec):
                        c = np.mean(rec.embeddings, axis=0)
                        rec.centroid = (c / float(np.linalg.norm(c) + 1e-8)).astype(np.float32)
                    self._records[sid] = rec
            if self._records:
                logger.info(
                    "Restored %d enrolled demo speaker(s) from %s",
                    len(self._records),
                    self.store_path,
                )
        except Exception as exc:
            logger.warning(
                "Could not load speaker store %s (%s); starting empty.", self.store_path, exc
            )

    def _save_store(self) -> None:
        if self.store_path is None:
            return
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "speaker_ids": np.array(list(self._records.keys()), dtype=str)
        }
        for idx, rec in enumerate(self._records.values()):
            payload[f"emb_{idx}"] = (
                np.stack(rec.embeddings, axis=0)
                if rec.embeddings
                else np.zeros((0, 0), dtype=np.float32)
            )
            payload[f"req_{idx}"] = np.array(rec.samples_required, dtype=np.int32)
            if rec.demo_reference_audio is not None:
                payload[f"ref_{idx}"] = rec.demo_reference_audio
        tmp = self.store_path.with_suffix(".tmp.npz")
        np.savez(tmp, **payload)
        os.replace(tmp, self.store_path)

    @staticmethod
    def _is_enrolled(rec: SpeakerRecord) -> bool:
        return len(rec.embeddings) >= rec.samples_required

    def enroll_sample(self, speaker_id: str, audio: np.ndarray) -> EnrollmentResult:
        t0 = time.perf_counter()
        sid = speaker_id.strip() or "demo_user"
        rec = self._records.setdefault(
            sid, SpeakerRecord(speaker_id=sid, samples_required=self.samples_required)
        )

        voiced = self.vad.extract_voiced(audio, sr=TARGET_SR).voiced_audio if self.vad else audio
        voiced_ms = int(round(voiced.size * 1000.0 / TARGET_SR))
        if voiced_ms < 1000:
            return EnrollmentResult(
                speaker_id=sid,
                accepted=False,
                samples_collected=len(rec.embeddings),
                samples_required=rec.samples_required,
                enrolled=self._is_enrolled(rec),
                reason_codes=["INSUFFICIENT_VOICED_AUDIO"],
                message="Please speak at least 1.5–3 seconds clearly for enrollment.",
                spoof_llr=0.0,
                replay_llr=0.0,
                cm1_bonafide_prob=0.5,
                cm2_bonafide_prob=0.5,
                processing_latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        _, _, ch = estimate_bandwidth_and_snr(voiced, sr=TARGET_SR)
        cal = CALIBRATION_TABLES[ch]
        replay_llr, replay_cues = self.replay_analyzer.analyze(voiced, ch, sr=TARGET_SR)
        cm_out = self.backend.infer_cm(voiced, sr=TARGET_SR)
        cm1_llr, cm2_llr, _, spoof_llr = score_cm_llrs(cm_out.cm1_margin, cm_out.cm2_margin, cal)
        logger.info(
            "ENROLL [%s] ch=%s cm1=%+.2f cm2=%+.2f spoof=%+.2f rep=%+.2f (tilt=%.1f sub=%.1f comb=%.2f thd=%+.3f)",
            sid,
            ch.value,
            cm1_llr,
            cm2_llr,
            spoof_llr,
            replay_llr,
            replay_cues.spectral_tilt_db,
            replay_cues.sub_bass_ratio_db,
            replay_cues.comb_reflection_ratio,
            replay_cues.thd_peak_delta,
        )

        # Mandatory Anti-Poisoning Gate
        reasons: list[str] = []
        if spoof_llr < 0.0:
            reasons.append("ENROLLMENT_SPOOF_BLOCKED")
        if replay_llr < cal.tau_replay_deny:
            reasons.append("ENROLLMENT_REPLAY_BLOCKED")

        if reasons:
            return EnrollmentResult(
                speaker_id=sid,
                accepted=False,
                samples_collected=len(rec.embeddings),
                samples_required=rec.samples_required,
                enrolled=self._is_enrolled(rec),
                reason_codes=reasons,
                message=f"Anti-poisoning gate rejected sample ({', '.join(reasons)}).",
                spoof_llr=spoof_llr,
                replay_llr=replay_llr,
                cm1_bonafide_prob=round(cm_out.cm1_bonafide_prob, 4),
                cm2_bonafide_prob=round(cm_out.cm2_bonafide_prob, 4),
                processing_latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        emb = self.backend.extract_speaker_embedding(voiced, sr=TARGET_SR)

        # Intra-speaker consistency check against prior samples
        intra_cos: float | None = None
        if rec.embeddings:
            mean_prev = np.mean(rec.embeddings, axis=0)
            mean_prev = mean_prev / float(np.linalg.norm(mean_prev) + 1e-8)
            intra_cos = round(float(np.dot(emb, mean_prev)), 4)
            if intra_cos < 0.62:
                return EnrollmentResult(
                    speaker_id=sid,
                    accepted=False,
                    samples_collected=len(rec.embeddings),
                    samples_required=rec.samples_required,
                    enrolled=self._is_enrolled(rec),
                    reason_codes=["INTRA_SPEAKER_MISMATCH"],
                    message=f"Speaker voice did not match previous enrollment samples (cos={intra_cos:.2f}).",
                    spoof_llr=spoof_llr,
                    replay_llr=replay_llr,
                    cm1_bonafide_prob=round(cm_out.cm1_bonafide_prob, 4),
                    cm2_bonafide_prob=round(cm_out.cm2_bonafide_prob, 4),
                    intra_speaker_cosine=intra_cos,
                    processing_latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                )

        rec.embeddings.append(emb)
        if rec.demo_reference_audio is None or voiced.size > rec.demo_reference_audio.size:
            rec.demo_reference_audio = voiced.copy()

        # Update bonafide SSL OOD reference manifold
        self.decision_engine.update_bonafide_ssl_reference(cm_out.ssl_embedding)

        enrolled = self._is_enrolled(rec)
        if enrolled:
            centroid = np.mean(rec.embeddings, axis=0)
            rec.centroid = (centroid / float(np.linalg.norm(centroid) + 1e-8)).astype(np.float32)
        self._save_store()
        msg = (
            f"Enrollment complete for '{sid}' ({len(rec.embeddings)}/{rec.samples_required} verified samples)."
            if enrolled
            else f"Sample {len(rec.embeddings)}/{rec.samples_required} verified & accepted."
        )
        return EnrollmentResult(
            speaker_id=sid,
            accepted=True,
            samples_collected=len(rec.embeddings),
            samples_required=rec.samples_required,
            enrolled=enrolled,
            reason_codes=["ENROLLMENT_SAMPLE_VERIFIED"],
            message=msg,
            spoof_llr=spoof_llr,
            replay_llr=replay_llr,
            cm1_bonafide_prob=round(cm_out.cm1_bonafide_prob, 4),
            cm2_bonafide_prob=round(cm_out.cm2_bonafide_prob, 4),
            intra_speaker_cosine=intra_cos,
            processing_latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    def get_embedding(self, speaker_id: str) -> np.ndarray | None:
        rec = self._records.get(speaker_id)
        if rec is None or not self._is_enrolled(rec) or rec.centroid is None:
            return None
        return rec.centroid

    def get_demo_reference_audio(self, speaker_id: str) -> np.ndarray | None:
        rec = self._records.get(speaker_id)
        return None if rec is None else rec.demo_reference_audio

    def list_speakers(self) -> list[dict]:
        return [
            {
                "speaker_id": rec.speaker_id,
                "samples_collected": len(rec.embeddings),
                "samples_required": rec.samples_required,
                "enrolled": len(rec.embeddings) >= rec.samples_required,
                "has_reference_audio": rec.demo_reference_audio is not None,
            }
            for rec in self._records.values()
        ]

    def clear_speaker(self, speaker_id: str) -> bool:
        rec = self._records.pop(speaker_id, None)
        if rec and rec.demo_reference_audio is not None:
            rec.demo_reference_audio.fill(0.0)
        if rec is not None:
            self._save_store()
        return rec is not None
