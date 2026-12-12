"""Canonical data contracts for Voice Sentinel."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class DecisionEnum(StrEnum):
    ALLOW = "ALLOW"
    STEP_UP_LIVENESS = "STEP_UP_LIVENESS"
    DENY = "DENY"
    INDETERMINATE_RETRY = "INDETERMINATE_RETRY"


class AuthMode(StrEnum):
    ASV_PLUS_CM = "ASV_PLUS_CM"
    CM_ONLY = "CM_ONLY"


class ChannelClass(StrEnum):
    WB_16K = "WB_16k"
    NB_8K = "NB_8k"


class ChannelMeta(BaseModel):
    channel_class: ChannelClass = Field(alias="class")
    codec: str = "pcm_f32"
    native_sr: int = 16000
    effective_bandwidth_hz: float
    snr_db: float
    packet_loss_pct: float = 0.0
    simulated_pstn: bool = False

    model_config = {"populate_by_name": True}


class WindowMeta(BaseModel):
    voiced_duration_ms: int
    total_duration_ms: int
    hop_index: int = 1
    processing_latency_ms: float


class ReplayCues(BaseModel):
    spectral_tilt_db: float
    comb_reflection_ratio: float
    thd_peak_delta: float
    sub_bass_ratio_db: float
    raw_replay_score: float


class ScoreBreakdown(BaseModel):
    spoof_llr: float
    cm1_xlsr_llr: float
    cm2_secondary_llr: float
    replay_llr: float
    asv_llr: float | None = None
    asv_cosine: float | None = None
    cm1_bonafide_prob: float
    cm2_bonafide_prob: float
    ood_distance: float = 0.0
    purification_delta: float | None = None
    purification_ran: bool = False
    replay_cues: ReplayCues


class AnomalyWindow(BaseModel):
    start_ms: int
    end_ms: int
    signal: str


class ExplainabilityPayload(BaseModel):
    reason_codes: list[str]
    anomaly_windows_ms: list[AnomalyWindow] = Field(default_factory=list)
    model_versions: dict[str, str] = Field(default_factory=dict)
    summary: str = ""


class StepUpChallenge(BaseModel):
    required: bool = False
    challenge_id: str | None = None
    prompt_text: str | None = None
    expires_in_ms: int = 10000


class AuthDecision(BaseModel):
    decision_id: str
    session_id: str
    timestamp_utc: str
    speaker_id: str | None = None
    mode: AuthMode
    channel: ChannelMeta
    window: WindowMeta
    decision: DecisionEnum
    confidence: float
    scores: ScoreBreakdown
    explainability: ExplainabilityPayload
    step_up: StepUpChallenge = Field(default_factory=StepUpChallenge)
    spectrogram_b64: str | None = None
    demo_label: str | None = None


class EnrollmentResult(BaseModel):
    speaker_id: str
    accepted: bool
    samples_collected: int
    samples_required: int
    enrolled: bool
    reason_codes: list[str]
    message: str
    spoof_llr: float
    replay_llr: float
    cm1_bonafide_prob: float
    cm2_bonafide_prob: float
    intra_speaker_cosine: float | None = None
    processing_latency_ms: float


class LivenessVerifyResult(BaseModel):
    challenge_id: str
    passed: bool
    decision: DecisionEnum
    expected_phrase: str
    transcript: str
    word_error_rate: float
    onset_latency_ms: float
    cross_turn_asv_cosine: float | None = None
    spoof_llr: float
    replay_llr: float
    reason_codes: list[str]
    processing_latency_ms: float
    details: dict[str, Any] = Field(default_factory=dict)
