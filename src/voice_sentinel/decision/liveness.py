"""Risk-triggered Step-Up Active Liveness (random challenge + Whisper ASR + latency + ASV continuity)."""

from __future__ import annotations

import re
import secrets
import time
import uuid
from dataclasses import dataclass

import numpy as np

from voice_sentinel.audio.dsp import TARGET_SR, estimate_bandwidth_and_snr
from voice_sentinel.audio.replay_analyzer import PhysicalReplayAnalyzer
from voice_sentinel.audio.vad_buffer import SileroVADGate
from voice_sentinel.contracts import DecisionEnum, LivenessVerifyResult, StepUpChallenge
from voice_sentinel.decision.fusion import CALIBRATION_TABLES, score_cm_llrs
from voice_sentinel.models.engine import ModelBackend

PLOSIVE_WORDS = [
    "copper",
    "cobalt",
    "purple",
    "velvet",
    "timber",
    "packet",
    "quartz",
    "beacon",
    "pepper",
    "falcon",
    "socket",
    "target",
]
DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}


@dataclass
class ActiveChallengeState:
    challenge_id: str
    session_id: str
    speaker_id: str | None
    expected_tokens: list[str]
    prompt_text: str
    issued_at_monotonic: float
    expires_in_ms: int
    passive_embedding: np.ndarray | None = None


def normalize_tokens(text: str) -> list[str]:
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    out: list[str] = []
    for tok in clean.split():
        if tok in DIGIT_WORDS:
            out.append(DIGIT_WORDS[tok])
        elif tok.isdigit():
            out.extend(DIGIT_WORDS[ch] for ch in tok if ch in DIGIT_WORDS)
        else:
            out.append(tok)
    return out


def compute_token_error_rate(expected: list[str], actual: list[str]) -> float:
    """Levenshtein word error rate over normalized challenge tokens."""
    n = len(expected)
    m = len(actual)
    if n == 0:
        return 0.0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if expected[i - 1] == actual[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return round(dp[n][m] / n, 3)


class ActiveLivenessController:
    """Issues unpredictable plosive/digit challenges and verifies lexical + timing + ASV continuity."""

    def __init__(
        self,
        backend: ModelBackend,
        vad: SileroVADGate | None = None,
        replay_analyzer: PhysicalReplayAnalyzer | None = None,
        ttl_ms: int = 15000,
    ) -> None:
        self.backend = backend
        self.vad = vad
        self.replay_analyzer = replay_analyzer or PhysicalReplayAnalyzer()
        self.ttl_ms = ttl_ms
        self._challenges: dict[str, ActiveChallengeState] = {}

    def _prune_expired(self, now: float) -> None:
        expired = [
            cid
            for cid, st in self._challenges.items()
            if (now - st.issued_at_monotonic) * 1000.0 > st.expires_in_ms
        ]
        for cid in expired:
            self._challenges.pop(cid, None)

    def issue_challenge(
        self,
        *,
        session_id: str,
        speaker_id: str | None = None,
        passive_emb: np.ndarray | None = None,
    ) -> StepUpChallenge:
        now = time.monotonic()
        self._prune_expired(now)
        w1 = secrets.choice(PLOSIVE_WORDS)
        w2 = secrets.choice([w for w in PLOSIVE_WORDS if w != w1])
        d1 = secrets.choice(list(DIGIT_WORDS.values()))
        d2 = secrets.choice(list(DIGIT_WORDS.values()))
        d3 = secrets.choice(list(DIGIT_WORDS.values()))
        tokens = [w1, d1, d2, w2, d3]
        phrase = f"{w1}, {d1}, {d2}, {w2}, {d3}"
        cid = f"chl_{uuid.uuid4().hex[:10]}"

        self._challenges[cid] = ActiveChallengeState(
            challenge_id=cid,
            session_id=session_id,
            speaker_id=speaker_id,
            expected_tokens=tokens,
            prompt_text=f"Please say clearly: {phrase}",
            issued_at_monotonic=now,
            expires_in_ms=self.ttl_ms,
            passive_embedding=passive_emb,
        )
        return StepUpChallenge(
            required=True,
            challenge_id=cid,
            prompt_text=f"Please say clearly: {phrase}",
            expires_in_ms=self.ttl_ms,
        )

    def verify_response(
        self,
        challenge_id: str,
        audio: np.ndarray,
        *,
        enrolled_embedding: np.ndarray | None = None,
        client_onset_ms: float | None = None,
    ) -> LivenessVerifyResult:
        t0 = time.perf_counter()
        now = time.monotonic()
        state = self._challenges.pop(challenge_id, None)
        if state is None or (now - state.issued_at_monotonic) * 1000.0 > state.expires_in_ms:
            return LivenessVerifyResult(
                challenge_id=challenge_id,
                passed=False,
                decision=DecisionEnum.DENY,
                expected_phrase="",
                transcript="",
                word_error_rate=1.0,
                onset_latency_ms=0.0,
                spoof_llr=-5.0,
                replay_llr=-5.0,
                reason_codes=["CHALLENGE_EXPIRED_OR_UNKNOWN"],
                processing_latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        # 1. VAD & onset timing (combine client prompt-to-record delay + in-clip speech onset)
        if self.vad is not None:
            vad_res = self.vad.extract_voiced(audio, sr=TARGET_SR)
            voiced = vad_res.voiced_audio
            clip_onset = vad_res.speech_onset_ms or 0.0
            onset_ms = (client_onset_ms + clip_onset) if client_onset_ms is not None else clip_onset
        else:
            voiced = audio
            onset_ms = client_onset_ms if client_onset_ms is not None else 450.0

        # 2. Whisper lexical verification
        transcript = self.backend.transcribe(audio, sr=TARGET_SR)
        actual_tokens = normalize_tokens(transcript)
        wer = compute_token_error_rate(state.expected_tokens, actual_tokens)

        # 3. Passive CM + Replay re-check on challenge audio (uses same capped LLR helper as fusion.py)
        check_audio = voiced if voiced.size >= 1600 else audio
        _, _, ch = estimate_bandwidth_and_snr(check_audio, sr=TARGET_SR)
        cal = CALIBRATION_TABLES[ch]
        replay_llr, _ = self.replay_analyzer.analyze(check_audio, ch, sr=TARGET_SR)
        cm_out = self.backend.infer_cm(check_audio, sr=TARGET_SR)
        _, _, _, spoof_llr = score_cm_llrs(cm_out.cm1_margin, cm_out.cm2_margin, cal)

        # 4. Cross-turn ASV identity continuity (blocks bait-and-switch)
        ref_emb = enrolled_embedding if enrolled_embedding is not None else state.passive_embedding
        cross_cos: float | None = None
        if ref_emb is not None and check_audio.size >= 1600:
            chal_emb = self.backend.extract_speaker_embedding(check_audio, sr=TARGET_SR)
            cross_cos = round(float(np.dot(chal_emb, ref_emb)), 4)

        reasons: list[str] = []
        if wer > 0.25:
            reasons.append("CHALLENGE_LEXICAL_MISMATCH")
        if onset_ms > 5500.0:
            reasons.append("RESPONSE_LATENCY_TTS_SUSPECTED")
        if spoof_llr < cal.tau_spoof_deny:
            reasons.append("CHALLENGE_SYNTHETIC_DETECTED")
        if replay_llr < cal.tau_replay_deny:
            reasons.append("CHALLENGE_PHYSICAL_REPLAY_DETECTED")
        if cross_cos is not None and cross_cos < 0.65:
            reasons.append("CROSS_TURN_SPEAKER_BAIT_AND_SWITCH")

        passed = len(reasons) == 0
        if passed:
            reasons.append("ACTIVE_LIVENESS_VERIFIED")

        return LivenessVerifyResult(
            challenge_id=challenge_id,
            passed=passed,
            decision=DecisionEnum.ALLOW if passed else DecisionEnum.DENY,
            expected_phrase=" ".join(state.expected_tokens),
            transcript=transcript,
            word_error_rate=wer,
            onset_latency_ms=round(onset_ms, 1),
            cross_turn_asv_cosine=cross_cos,
            spoof_llr=spoof_llr,
            replay_llr=replay_llr,
            reason_codes=reasons,
            processing_latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            details={"expected_tokens": state.expected_tokens, "actual_tokens": actual_tokens},
        )
