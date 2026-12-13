"""Channel-conditioned scalar LLR calibration, Hard Tandem Veto, and 4-state Decision Engine."""

from __future__ import annotations

import logging
import math
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from voice_sentinel.audio.dsp import (
    TARGET_SR,
    estimate_bandwidth_and_snr,
    render_spectrogram_b64,
    simulate_pstn_8khz,
)
from voice_sentinel.audio.replay_analyzer import PhysicalReplayAnalyzer
from voice_sentinel.audio.vad_buffer import SileroVADGate
from voice_sentinel.contracts import (
    AnomalyWindow,
    AuthDecision,
    AuthMode,
    ChannelClass,
    ChannelMeta,
    DecisionEnum,
    ExplainabilityPayload,
    ReplayCues,
    ScoreBreakdown,
    StepUpChallenge,
    WindowMeta,
)
from voice_sentinel.models.engine import ModelBackend

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChannelCalibration:
    # Scalar LLR calibration: llr = alpha * raw + beta
    cm1_alpha: float
    cm1_beta: float
    cm2_alpha: float
    cm2_beta: float
    asv_alpha: float
    asv_beta: float
    # Ensemble weights
    w_cm1: float
    w_cm2: float
    w_replay: float
    disagree_delta: float
    disagree_gamma: float
    # Decision thresholds
    tau_spoof_deny: float
    tau_spoof_allow: float
    tau_replay_deny: float
    tau_asv_deny: float
    tau_asv_allow: float
    min_snr_allow: float


CALIBRATION_TABLES: dict[ChannelClass, ChannelCalibration] = {
    ChannelClass.WB_16K: ChannelCalibration(
        cm1_alpha=0.85,
        cm1_beta=0.0,
        cm2_alpha=0.75,
        cm2_beta=0.0,
        asv_alpha=12.0,
        asv_beta=-8.4,  # cosine 0.70 -> LLR 0.0, cosine 0.85 -> LLR +1.8
        w_cm1=0.60,
        w_cm2=0.40,
        w_replay=0.15,
        disagree_delta=2.4,
        disagree_gamma=0.45,
        tau_spoof_deny=-0.35,
        tau_spoof_allow=0.75,
        tau_replay_deny=-0.35,
        tau_asv_deny=-0.50,
        tau_asv_allow=0.35,
        min_snr_allow=8.0,
    ),
    ChannelClass.NB_8K: ChannelCalibration(
        cm1_alpha=0.75,
        cm1_beta=0.10,
        cm2_alpha=0.60,
        cm2_beta=0.15,
        asv_alpha=11.0,
        asv_beta=-7.2,  # slightly more tolerant cosine on 8 kHz PSTN
        w_cm1=0.78,  # XLS-R 300M generalizes much better to 8 kHz PSTN than Wav2Vec2-Base
        w_cm2=0.22,
        w_replay=0.12,
        disagree_delta=2.0,
        disagree_gamma=0.20,
        tau_spoof_deny=-1.05,
        tau_spoof_allow=1.60,  # wide gray zone on 8 kHz -> escalates degraded phone lines to STEP_UP_LIVENESS
        tau_replay_deny=-0.65,
        tau_asv_deny=-0.75,
        tau_asv_allow=0.45,
        min_snr_allow=16.0,
    ),
}


def _soft_cap_margin(margin: float, scale: float = 3.5) -> float:
    """Smoothly saturate extreme raw logits so one overconfident branch cannot drown out the other."""
    return scale * math.tanh(margin / scale)


def score_cm_llrs(
    cm1_margin: float, cm2_margin: float, cal: ChannelCalibration
) -> tuple[float, float, float, float]:
    """Single source of truth for capped CM1/CM2 LLR calibration and disagreement penalty."""
    cm1_llr = round(cal.cm1_alpha * _soft_cap_margin(cm1_margin) + cal.cm1_beta, 3)
    cm2_llr = round(cal.cm2_alpha * _soft_cap_margin(cm2_margin) + cal.cm2_beta, 3)
    # True ensemble disagreement occurs only when CM1 and CM2 predict opposite classes
    disagreement = abs(cm1_llr - cm2_llr) if (cm1_llr * cm2_llr < 0.0) else 0.0
    disagree_penalty = cal.disagree_gamma * max(0.0, disagreement - cal.disagree_delta)
    synth_llr = round(cal.w_cm1 * cm1_llr + cal.w_cm2 * cm2_llr - disagree_penalty, 3)
    return cm1_llr, cm2_llr, disagreement, synth_llr


def _sigmoid(x: float) -> float:
    x_c = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x_c))


def _locate_anomaly_windows(
    audio: np.ndarray, decision: DecisionEnum, reason_codes: list[str], sr: int = TARGET_SR
) -> list[AnomalyWindow]:
    if decision == DecisionEnum.ALLOW or audio.size < 1600:
        return []
    # Find the 2 highest-energy 450ms frames to highlight on the forensic spectrogram
    win_len = int(0.45 * sr)
    hop = int(0.25 * sr)
    scores: list[tuple[float, int, int]] = []
    for start in range(0, max(1, audio.size - win_len + 1), hop):
        seg = audio[start : start + win_len]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        scores.append((rms, int(start * 1000 / sr), int((start + seg.size) * 1000 / sr)))
    scores.sort(key=lambda t: t[0], reverse=True)
    signal_name = reason_codes[0] if reason_codes else "SUSPICIOUS_SEGMENT"
    return [AnomalyWindow(start_ms=s, end_ms=e, signal=signal_name) for _, s, e in scores[:2]]


class DecisionEngine:
    """Orchestrates VAD, bandwidth detection, DSP replay, frozen GPU ensemble, and 4-state policy."""

    def __init__(
        self,
        backend: ModelBackend,
        vad: SileroVADGate | None = None,
        replay_analyzer: PhysicalReplayAnalyzer | None = None,
    ) -> None:
        self.backend = backend
        self.vad = vad
        self.replay_analyzer = replay_analyzer or PhysicalReplayAnalyzer()
        self._bonafide_ssl_centroid: np.ndarray | None = None
        self._bonafide_ssl_count = 0

    def update_bonafide_ssl_reference(self, ssl_emb: np.ndarray) -> None:
        """Track running bonafide SSL centroid for lightweight cosine OOD drift detection."""
        norm = float(np.linalg.norm(ssl_emb) + 1e-8)
        unit = (ssl_emb / norm).astype(np.float32)
        if self._bonafide_ssl_centroid is None:
            self._bonafide_ssl_centroid = unit
            self._bonafide_ssl_count = 1
        else:
            n = self._bonafide_ssl_count
            updated = (self._bonafide_ssl_centroid * n + unit) / (n + 1)
            self._bonafide_ssl_centroid = updated / float(np.linalg.norm(updated) + 1e-8)
            self._bonafide_ssl_count += 1

    def compute_ood_distance(self, ssl_emb: np.ndarray) -> float:
        if self._bonafide_ssl_centroid is None:
            return 0.0
        cos = float(np.dot(ssl_emb, self._bonafide_ssl_centroid))
        return round(max(0.0, 1.0 - cos), 4)

    def evaluate(
        self,
        audio: np.ndarray,
        *,
        session_id: str,
        mode: AuthMode = AuthMode.CM_ONLY,
        speaker_id: str | None = None,
        enrolled_embedding: np.ndarray | None = None,
        simulate_pstn: bool = False,
        force_purification: bool = False,
        hop_index: int = 1,
        native_sr: int = TARGET_SR,
        codec: str = "pcm_f32",
        render_spec: bool = True,
        demo_label: str | None = None,
        step_up_factory=None,
    ) -> tuple[AuthDecision, np.ndarray | None]:
        """Evaluate an audio window and return (AuthDecision, speaker_embedding_or_None)."""
        t0 = time.perf_counter()
        work_audio = audio.copy()
        eff_codec = codec
        eff_pl = 0.0

        if simulate_pstn:
            work_audio = simulate_pstn_8khz(
                work_audio, sr=TARGET_SR, packet_loss_pct=4.0, snr_db=11.0
            )
            eff_codec = "g711_ulaw_sim"
            eff_pl = max(eff_pl, 4.0)

        # 1. Silero VAD trimming (eliminates leading-silence CM shortcuts)
        total_ms = int(round(work_audio.size * 1000.0 / TARGET_SR))
        if self.vad is not None:
            vad_res = self.vad.extract_voiced(work_audio, sr=TARGET_SR)
            voiced_audio = vad_res.voiced_audio
            voiced_ms = vad_res.voiced_duration_ms
        else:
            voiced_audio = work_audio
            voiced_ms = total_ms

        # 2. Effective bandwidth (f99) & SNR channel classification
        bw_audio = voiced_audio if voiced_audio.size >= 512 else work_audio
        f99_hz, snr_db, channel_class = estimate_bandwidth_and_snr(bw_audio, sr=TARGET_SR)
        if simulate_pstn:
            channel_class = ChannelClass.NB_8K

        channel_meta = ChannelMeta(
            channel_class=channel_class,
            codec=eff_codec,
            native_sr=8000 if channel_class == ChannelClass.NB_8K else native_sr,
            effective_bandwidth_hz=f99_hz,
            snr_db=snr_db,
            packet_loss_pct=eff_pl,
            simulated_pstn=simulate_pstn,
        )

        # 3. Insufficient voiced audio or extreme packet loss -> INDETERMINATE_RETRY
        if voiced_ms < 1200 or eff_pl > 15.0:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            reasons = []
            if voiced_ms < 1200:
                reasons.append("INSUFFICIENT_VOICED_AUDIO")
            if eff_pl > 15.0:
                reasons.append("EXCESSIVE_PACKET_LOSS")
            decision = AuthDecision(
                decision_id=f"dec_{uuid.uuid4().hex[:12]}",
                session_id=session_id,
                timestamp_utc=datetime.now(UTC).isoformat(),
                speaker_id=speaker_id,
                mode=mode,
                channel=channel_meta,
                window=WindowMeta(
                    voiced_duration_ms=voiced_ms,
                    total_duration_ms=total_ms,
                    hop_index=hop_index,
                    processing_latency_ms=latency_ms,
                ),
                decision=DecisionEnum.INDETERMINATE_RETRY,
                confidence=0.0,
                scores=ScoreBreakdown(
                    spoof_llr=0.0,
                    cm1_xlsr_llr=0.0,
                    cm2_secondary_llr=0.0,
                    replay_llr=0.0,
                    cm1_bonafide_prob=0.5,
                    cm2_bonafide_prob=0.5,
                    replay_cues=ReplayCues(
                        spectral_tilt_db=0.0,
                        comb_reflection_ratio=0.0,
                        thd_peak_delta=0.0,
                        sub_bass_ratio_db=0.0,
                        raw_replay_score=0.0,
                    ),
                ),
                explainability=ExplainabilityPayload(
                    reason_codes=reasons,
                    model_versions=self.backend.model_versions,
                    summary="Insufficient voiced audio or extreme packet loss; prompt caller to speak clearly.",
                ),
                demo_label=demo_label,
            )
            return decision, None

        # 4. Run Deterministic Physical Replay DSP + Frozen CM Ensemble (+ ASV if enrolled)
        cal = CALIBRATION_TABLES[channel_class]
        replay_llr, replay_cues = self.replay_analyzer.analyze(
            voiced_audio, channel_class, sr=TARGET_SR
        )
        cm_out = self.backend.infer_cm(voiced_audio, sr=TARGET_SR)

        cm1_llr, cm2_llr, disagreement, synth_llr = score_cm_llrs(
            cm_out.cm1_margin, cm_out.cm2_margin, cal
        )
        spoof_llr = round(synth_llr + cal.w_replay * min(replay_llr, 1.5), 3)

        # Optional ASV speaker verification
        asv_emb: np.ndarray | None = None
        asv_cosine: float | None = None
        asv_llr: float | None = None
        if mode == AuthMode.ASV_PLUS_CM and enrolled_embedding is not None:
            asv_emb = self.backend.extract_speaker_embedding(voiced_audio, sr=TARGET_SR)
            asv_cosine = round(float(np.dot(asv_emb, enrolled_embedding)), 4)
            asv_llr = round(cal.asv_alpha * asv_cosine + cal.asv_beta, 3)

        ood_distance = self.compute_ood_distance(cm_out.ssl_embedding)

        # 5. Conditional Dual-View Test-Time Adversarial Purification
        in_gray_zone = cal.tau_spoof_deny <= spoof_llr < cal.tau_spoof_allow
        purification_delta: float | None = None
        purification_ran = False
        purified_mean: float | None = None
        if force_purification or in_gray_zone or disagreement > cal.disagree_delta:
            purification_delta, purified_mean = self.backend.infer_purification_delta(
                voiced_audio, cm_out.cm1_margin, sr=TARGET_SR
            )
            purification_ran = True

        # 6. 4-State Decision Engine with Hard Tandem Veto
        reasons: list[str] = []
        decision_enum = DecisionEnum.ALLOW

        if channel_class == ChannelClass.NB_8K:
            reasons.append("NARROWBAND_8KHZ_CHANNEL")
            if native_sr >= 16000 and not simulate_pstn:
                reasons.append("BANDWIDTH_DOWNGRADE_DETECTED")

        # Hard Tandem Veto checks (high ASV similarity NEVER overrides spoof/replay!)
        replay_failed = replay_llr < cal.tau_replay_deny
        synth_failed = synth_llr < cal.tau_spoof_deny or spoof_llr < cal.tau_spoof_deny
        asv_failed = asv_llr is not None and asv_llr < cal.tau_asv_deny
        adv_severe = (
            purification_delta is not None
            and purification_delta > 2.2
            and purified_mean is not None
            and purified_mean < 0.0
        )
        adv_warning = purification_delta is not None and purification_delta > 1.35

        if replay_failed:
            reasons.append("PHYSICAL_REPLAY_DETECTED")
        if synth_failed:
            reasons.append("SYNTHETIC_VOCODER_ARTIFACT")
        if adv_severe:
            reasons.append("ADVERSARIAL_PERTURBATION_SUSPECTED")
        elif adv_warning:
            reasons.append("PURIFICATION_SCORE_SHIFT_WARNING")
        if asv_failed:
            reasons.append("SPEAKER_IDENTITY_MISMATCH")
        if disagreement > cal.disagree_delta:
            reasons.append("ENSEMBLE_CM_DISAGREEMENT")
        if ood_distance > 0.32:
            reasons.append("SSL_OOD_DRIFT_ALERT")
        if snr_db < cal.min_snr_allow:
            reasons.append("LOW_SNR_DEGRADED_LINE")

        if replay_failed or synth_failed or adv_severe or asv_failed:
            decision_enum = DecisionEnum.DENY
            if (
                asv_llr is not None
                and asv_llr >= cal.tau_asv_allow
                and (synth_failed or replay_failed)
            ):
                reasons.append("HARD_TANDEM_VETO_ASV_OVERRIDDEN")
        elif (
            in_gray_zone
            or disagreement > cal.disagree_delta
            or adv_warning
            or ood_distance > 0.32
            or (asv_llr is not None and asv_llr < cal.tau_asv_allow)
            or (
                channel_class == ChannelClass.NB_8K
                and (snr_db < cal.min_snr_allow or simulate_pstn)
            )
        ):
            decision_enum = DecisionEnum.STEP_UP_LIVENESS
        else:
            decision_enum = DecisionEnum.ALLOW
            reasons.append("PASSIVE_BIOMETRIC_VERIFIED")

        # Compute calibrated posterior confidence
        p_spoof = _sigmoid(spoof_llr)
        p_asv = _sigmoid(asv_llr) if asv_llr is not None else 1.0
        if decision_enum == DecisionEnum.ALLOW:
            confidence = round(min(0.99, p_spoof * p_asv), 3)
        elif decision_enum == DecisionEnum.DENY:
            confidence = round(
                min(0.99, max(1.0 - p_spoof, 1.0 - _sigmoid(replay_llr), 1.0 - p_asv)), 3
            )
        else:
            confidence = round(max(0.35, min(0.75, p_spoof * p_asv)), 3)

        step_up = StepUpChallenge(required=False)
        if decision_enum == DecisionEnum.STEP_UP_LIVENESS and step_up_factory is not None:
            step_up = step_up_factory(
                session_id=session_id, speaker_id=speaker_id, passive_emb=asv_emb
            )

        anomaly_windows = _locate_anomaly_windows(
            voiced_audio, decision_enum, reasons, sr=TARGET_SR
        )
        # Measure core ML + DSP + Decision Engine hot-path latency before optional UI PNG rendering
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        spec_b64 = (
            render_spectrogram_b64(voiced_audio, sr=TARGET_SR, anomaly_windows=anomaly_windows)
            if render_spec
            else None
        )

        summary = _build_summary(
            decision_enum, reasons, spoof_llr, replay_llr, asv_cosine, channel_class
        )

        # Ephemeral RAM wipe of working copy
        work_audio.fill(0.0)

        decision = AuthDecision(
            decision_id=f"dec_{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            timestamp_utc=datetime.now(UTC).isoformat(),
            speaker_id=speaker_id,
            mode=mode,
            channel=channel_meta,
            window=WindowMeta(
                voiced_duration_ms=voiced_ms,
                total_duration_ms=total_ms,
                hop_index=hop_index,
                processing_latency_ms=latency_ms,
            ),
            decision=decision_enum,
            confidence=confidence,
            scores=ScoreBreakdown(
                spoof_llr=spoof_llr,
                cm1_xlsr_llr=cm1_llr,
                cm2_secondary_llr=cm2_llr,
                replay_llr=replay_llr,
                asv_llr=asv_llr,
                asv_cosine=asv_cosine,
                cm1_bonafide_prob=round(cm_out.cm1_bonafide_prob, 4),
                cm2_bonafide_prob=round(cm_out.cm2_bonafide_prob, 4),
                ood_distance=ood_distance,
                purification_delta=purification_delta,
                purification_ran=purification_ran,
                replay_cues=replay_cues,
            ),
            explainability=ExplainabilityPayload(
                reason_codes=reasons,
                anomaly_windows_ms=anomaly_windows,
                model_versions=self.backend.model_versions,
                summary=summary,
            ),
            step_up=step_up,
            spectrogram_b64=spec_b64,
            demo_label=demo_label,
        )
        logger.info(
            "EVAL [%s] dec=%s ch=%s f99=%.0f snr=%.1f cm1=%+.2f cm2=%+.2f spoof=%+.2f rep=%+.2f (tilt=%.1f sub=%.1f comb=%.2f thd=%+.3f) asv=%s lat=%.1fms %s",
            session_id,
            decision_enum.value,
            channel_class.value,
            f99_hz,
            snr_db,
            cm1_llr,
            cm2_llr,
            spoof_llr,
            replay_llr,
            replay_cues.spectral_tilt_db,
            replay_cues.sub_bass_ratio_db,
            replay_cues.comb_reflection_ratio,
            replay_cues.thd_peak_delta,
            f"{asv_cosine:.3f}" if asv_cosine is not None else "n/a",
            latency_ms,
            reasons,
        )
        return decision, asv_emb


def _build_summary(
    decision: DecisionEnum,
    reasons: list[str],
    spoof_llr: float,
    replay_llr: float,
    asv_cosine: float | None,
    channel_class: ChannelClass,
) -> str:
    if decision == DecisionEnum.ALLOW:
        asv_txt = f" ASV speaker match {asv_cosine:.2f}." if asv_cosine is not None else ""
        return (
            f"Verified genuine live human speech on {channel_class.value} "
            f"(spoof LLR {spoof_llr:+.2f}, replay LLR {replay_llr:+.2f}).{asv_txt}"
        )
    if decision == DecisionEnum.DENY:
        if "HARD_TANDEM_VETO_ASV_OVERRIDDEN" in reasons:
            return (
                f"HARD TANDEM VETO: Voice matched enrolled identity (cosine {asv_cosine:.2f}), "
                f"but anti-spoofing/replay gate rejected the audio ({', '.join(reasons[:2])})."
            )
        if "PHYSICAL_REPLAY_DETECTED" in reasons:
            return (
                f"Blocked physical loudspeaker replay attack (replay LLR {replay_llr:+.2f}); "
                "acoustic room/cabinet/sub-bass cues indicate playback through a speaker."
            )
        if "SYNTHETIC_VOCODER_ARTIFACT" in reasons:
            return (
                f"Blocked AI synthetic / cloned voice (spoof LLR {spoof_llr:+.2f}); "
                "frozen SSL ensemble detected neural vocoder artifacts."
            )
        if "SPEAKER_IDENTITY_MISMATCH" in reasons:
            return (
                f"Blocked speaker identity mismatch (ASV cosine {asv_cosine:.2f} below threshold)."
            )
        return f"Denied authentication due to: {', '.join(reasons)}."
    if decision == DecisionEnum.STEP_UP_LIVENESS:
        return (
            f"Escalated to Step-Up Active Liveness on {channel_class.value} "
            f"due to {', '.join(reasons)}; issue live spoken challenge."
        )
    return "Insufficient audio quality; request caller retry."
