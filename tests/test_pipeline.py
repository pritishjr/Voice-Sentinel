"""Automated unit and API integration tests for Voice Sentinel Live Demo MVP."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from voice_sentinel.audio.dsp import (
    TARGET_SR,
    encode_wav_bytes,
    estimate_bandwidth_and_snr,
    simulate_physical_replay,
    simulate_pstn_8khz,
)
from voice_sentinel.audio.replay_analyzer import PhysicalReplayAnalyzer
from voice_sentinel.audio.vad_buffer import EphemeralRingBuffer, SileroVADGate
from voice_sentinel.contracts import AuthMode, ChannelClass, DecisionEnum
from voice_sentinel.decision.enrollment import EnrollmentService
from voice_sentinel.decision.fusion import DecisionEngine
from voice_sentinel.decision.liveness import ActiveLivenessController, compute_token_error_rate
from voice_sentinel.models.engine import CMInferenceOutput, resolve_bonafide_spoof_indices
from voice_sentinel.server.app import create_app


def _make_wideband_speech_like(duration_s: float = 3.0, sr: int = TARGET_SR) -> np.ndarray:
    """Rich broadband harmonic signal with chest sub-bass (105 Hz) and crisp high harmonics (>5 kHz)."""
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    f0 = 105.0 + 12.0 * np.sin(2.0 * np.pi * 2.1 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    sig = (
        0.55 * np.sin(phase)  # 105 Hz proximity sub-bass
        + 0.35 * np.sin(2.0 * phase)  # 210 Hz
        + 0.25 * np.sin(5.0 * phase)  # 525 Hz
        + 0.16 * np.sin(14.0 * phase)  # 1470 Hz
        + 0.14 * np.sin(46.0 * phase)  # 4830 Hz wideband air
        + 0.12 * np.sin(58.0 * phase)  # 6090 Hz wideband air
    )
    env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 3.0 * t)
    return np.clip(0.32 * sig * env, -0.95, 0.95).astype(np.float32)


class MockModelBackend:
    def __init__(
        self,
        *,
        cm1_margin: float = 3.0,
        cm2_margin: float = 2.6,
        purification_delta: float = 0.2,
        purified_mean: float = 2.8,
        speaker_vec: np.ndarray | None = None,
        transcript: str = "copper seven two velvet nine",
    ) -> None:
        self.cm1_margin = cm1_margin
        self.cm2_margin = cm2_margin
        self.purification_delta = purification_delta
        self.purified_mean = purified_mean
        vec = speaker_vec if speaker_vec is not None else np.ones(512, dtype=np.float32)
        self.speaker_vec = vec / float(np.linalg.norm(vec))
        self.transcript = transcript

    @property
    def device_name(self) -> str:
        return "Mock-H100"

    @property
    def model_versions(self) -> dict[str, str]:
        return {
            "cm1": "mock-xlsr",
            "cm2": "mock-wav2vec2",
            "asv": "mock-wavlm",
            "asr": "mock-whisper",
        }

    def infer_cm(self, audio: np.ndarray, sr: int = TARGET_SR) -> CMInferenceOutput:
        p1 = float(1.0 / (1.0 + np.exp(-self.cm1_margin)))
        p2 = float(1.0 / (1.0 + np.exp(-self.cm2_margin)))
        ssl = np.ones(1024, dtype=np.float32)
        ssl /= float(np.linalg.norm(ssl))
        return CMInferenceOutput(
            cm1_margin=self.cm1_margin,
            cm1_bonafide_prob=p1,
            cm2_margin=self.cm2_margin,
            cm2_bonafide_prob=p2,
            ssl_embedding=ssl,
        )

    def infer_purification_delta(
        self, audio: np.ndarray, raw_cm1_margin: float, sr: int = TARGET_SR
    ) -> tuple[float, float]:
        return self.purification_delta, self.purified_mean

    def extract_speaker_embedding(self, audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
        return self.speaker_vec.copy()

    def transcribe(self, audio: np.ndarray, sr: int = TARGET_SR) -> str:
        return self.transcript


def test_label_index_resolution() -> None:
    assert resolve_bonafide_spoof_indices({0: "fake", 1: "real"}) == (1, 0)
    assert resolve_bonafide_spoof_indices({"0": "bonafide", "1": "spoof"}) == (0, 1)
    assert resolve_bonafide_spoof_indices({0: "AI_GENERATED", 1: "Human"}) == (1, 0)


def test_bandwidth_classification_wb_vs_nb_pstn() -> None:
    wb = _make_wideband_speech_like(3.0)
    f99_wb, _, ch_wb = estimate_bandwidth_and_snr(wb)
    assert ch_wb == ChannelClass.WB_16K
    assert f99_wb > 4500.0

    nb = simulate_pstn_8khz(wb)
    f99_nb, _, ch_nb = estimate_bandwidth_and_snr(nb)
    assert ch_nb == ChannelClass.NB_8K
    assert f99_nb < 3850.0


def test_physical_replay_dsp_separates_clean_vs_replayed() -> None:
    analyzer = PhysicalReplayAnalyzer()
    clean = _make_wideband_speech_like(3.0)
    replayed = simulate_physical_replay(clean, rt60=0.62)

    clean_llr, _ = analyzer.analyze(clean, ChannelClass.WB_16K)
    replay_llr, cues = analyzer.analyze(replayed, ChannelClass.WB_16K)
    assert clean_llr > 0.8
    assert replay_llr < -0.35, (
        f"Expected negative replay_llr for physical replay, got {replay_llr} ({cues})"
    )


def test_ephemeral_ring_buffer_hops_and_zeroizes() -> None:
    ring = EphemeralRingBuffer(
        sr=TARGET_SR, window_seconds=3.0, min_voiced_seconds=2.0, hop_seconds=0.5
    )
    chunk = np.ones(int(0.5 * TARGET_SR), dtype=np.float32) * 0.2
    assert ring.append(chunk) is False  # 0.5s
    assert ring.append(chunk) is False  # 1.0s
    assert ring.append(chunk) is False  # 1.5s
    assert ring.append(chunk) is True  # 2.0s -> hop 1!
    assert ring.hop_index == 1
    assert ring.append(chunk) is True  # 2.5s -> hop 2!
    ring.zeroize()
    assert ring.duration_ms == 0


def test_hard_tandem_veto_blocks_cloned_voice_despite_high_asv() -> None:
    # ASV matches enrolled user 100%, but CM says synthetic clone -> MUST DENY!
    backend = MockModelBackend(cm1_margin=-3.2, cm2_margin=-2.8)
    engine = DecisionEngine(backend=backend, vad=None)
    audio = _make_wideband_speech_like(3.0)

    decision, _ = engine.evaluate(
        audio,
        session_id="test_veto",
        mode=AuthMode.ASV_PLUS_CM,
        speaker_id="alice",
        enrolled_embedding=backend.speaker_vec,
        render_spec=False,
    )
    assert decision.decision == DecisionEnum.DENY
    assert decision.scores.asv_cosine > 0.95
    assert "SYNTHETIC_VOCODER_ARTIFACT" in decision.explainability.reason_codes
    assert "HARD_TANDEM_VETO_ASV_OVERRIDDEN" in decision.explainability.reason_codes


def test_ensemble_disagreement_triggers_step_up_liveness() -> None:
    backend = MockModelBackend(cm1_margin=3.5, cm2_margin=-0.8)
    engine = DecisionEngine(backend=backend, vad=None)
    liveness = ActiveLivenessController(backend=backend, vad=None)
    audio = _make_wideband_speech_like(3.0)

    decision, _ = engine.evaluate(
        audio,
        session_id="test_disagree",
        mode=AuthMode.CM_ONLY,
        render_spec=False,
        step_up_factory=liveness.issue_challenge,
    )
    assert decision.decision == DecisionEnum.STEP_UP_LIVENESS
    assert "ENSEMBLE_CM_DISAGREEMENT" in decision.explainability.reason_codes
    assert decision.step_up.required is True
    assert decision.step_up.challenge_id is not None


def test_enrollment_blocks_spoof_and_accepts_bonafide() -> None:
    spoof_backend = MockModelBackend(cm1_margin=-2.5, cm2_margin=-2.1)
    engine_s = DecisionEngine(backend=spoof_backend, vad=None)
    enroll_s = EnrollmentService(backend=spoof_backend, decision_engine=engine_s, vad=None)
    res_bad = enroll_s.enroll_sample("alice", _make_wideband_speech_like(2.5))
    assert res_bad.accepted is False
    assert "ENROLLMENT_SPOOF_BLOCKED" in res_bad.reason_codes

    good_backend = MockModelBackend(cm1_margin=3.1, cm2_margin=2.9)
    engine_g = DecisionEngine(backend=good_backend, vad=None)
    enroll_g = EnrollmentService(
        backend=good_backend, decision_engine=engine_g, vad=None, samples_required=2
    )
    r1 = enroll_g.enroll_sample("alice", _make_wideband_speech_like(2.5))
    assert r1.accepted is True and r1.enrolled is False
    # Incomplete 1-of-2 enrollment must NOT expose an embedding yet
    assert enroll_g.get_embedding("alice") is None
    r2 = enroll_g.enroll_sample("alice", _make_wideband_speech_like(2.5))
    assert r2.accepted is True and r2.enrolled is True
    assert enroll_g.get_embedding("alice") is not None


def test_active_liveness_verification_pass_and_fail() -> None:
    backend = MockModelBackend(cm1_margin=3.0, cm2_margin=2.8)
    liveness = ActiveLivenessController(backend=backend, vad=None)
    chal = liveness.issue_challenge(
        session_id="s1", speaker_id="alice", passive_emb=backend.speaker_vec
    )
    expected = liveness._challenges[chal.challenge_id].expected_tokens
    backend.transcript = " ".join(expected)

    ok = liveness.verify_response(
        chal.challenge_id, _make_wideband_speech_like(2.5), enrolled_embedding=backend.speaker_vec
    )
    assert ok.passed is True
    assert ok.decision == DecisionEnum.ALLOW
    assert ok.word_error_rate == 0.0

    # Lexical mismatch -> DENY
    chal2 = liveness.issue_challenge(
        session_id="s2", speaker_id="alice", passive_emb=backend.speaker_vec
    )
    backend.transcript = "completely wrong words here"
    bad = liveness.verify_response(
        chal2.challenge_id, _make_wideband_speech_like(2.5), enrolled_embedding=backend.speaker_vec
    )
    assert bad.passed is False
    assert bad.decision == DecisionEnum.DENY
    assert "CHALLENGE_LEXICAL_MISMATCH" in bad.reason_codes
    assert compute_token_error_rate(["a", "b"], ["a", "b"]) == 0.0


def test_liveness_expiry_capped_cm_and_bait_and_switch() -> None:
    # 1. Expired challenge must be rejected
    backend = MockModelBackend(cm1_margin=3.0, cm2_margin=2.8)
    liveness = ActiveLivenessController(backend=backend, vad=None, ttl_ms=10)
    chal_exp = liveness.issue_challenge(session_id="s_exp", speaker_id="alice")
    liveness._challenges[chal_exp.challenge_id].issued_at_monotonic -= 1.0
    res_exp = liveness.verify_response(chal_exp.challenge_id, _make_wideband_speech_like(2.0))
    assert res_exp.passed is False
    assert "CHALLENGE_EXPIRED_OR_UNKNOWN" in res_exp.reason_codes

    # 2. Uncapped CM2 overconfidence (+11.0) must NOT override CM1 spoof (-3.0) during liveness
    spoof_be = MockModelBackend(cm1_margin=-3.0, cm2_margin=11.0)
    liv_spoof = ActiveLivenessController(backend=spoof_be, vad=None)
    chal_sp = liv_spoof.issue_challenge(session_id="s_sp")
    spoof_be.transcript = " ".join(liv_spoof._challenges[chal_sp.challenge_id].expected_tokens)
    res_sp = liv_spoof.verify_response(chal_sp.challenge_id, _make_wideband_speech_like(2.5))
    assert res_sp.passed is False
    assert "CHALLENGE_SYNTHETIC_DETECTED" in res_sp.reason_codes

    # 3. Cross-turn speaker bait-and-switch (orthogonal speaker embedding) must fail
    vec_a = np.zeros(512, dtype=np.float32)
    vec_a[0] = 1.0
    vec_b = np.zeros(512, dtype=np.float32)
    vec_b[1] = 1.0
    switch_be = MockModelBackend(cm1_margin=3.0, cm2_margin=2.8, speaker_vec=vec_b)
    liv_sw = ActiveLivenessController(backend=switch_be, vad=None)
    chal_sw = liv_sw.issue_challenge(session_id="s_sw", passive_emb=vec_a)
    switch_be.transcript = " ".join(liv_sw._challenges[chal_sw.challenge_id].expected_tokens)
    res_sw = liv_sw.verify_response(
        chal_sw.challenge_id, _make_wideband_speech_like(2.5), enrolled_embedding=vec_a
    )
    assert res_sw.passed is False
    assert "CROSS_TURN_SPEAKER_BAIT_AND_SWITCH" in res_sw.reason_codes


def test_adversarial_purification_denies_severe_shift() -> None:
    backend = MockModelBackend(
        cm1_margin=0.4, cm2_margin=0.3, purification_delta=2.8, purified_mean=-1.2
    )
    engine = DecisionEngine(backend=backend, vad=None)
    dec, _ = engine.evaluate(
        _make_wideband_speech_like(2.5),
        session_id="test_adv",
        mode=AuthMode.CM_ONLY,
        force_purification=True,
        render_spec=False,
    )
    assert dec.decision == DecisionEnum.DENY
    assert "ADVERSARIAL_PERTURBATION_SUSPECTED" in dec.explainability.reason_codes


def test_silero_vad_gate_trims_leading_silence() -> None:
    vad = SileroVADGate()
    silence = np.zeros(int(0.8 * TARGET_SR), dtype=np.float32)
    speech = _make_wideband_speech_like(2.0)
    padded = np.concatenate([silence, speech, silence])
    res = vad.extract_voiced(padded)
    assert res.voiced_duration_ms > 0
    assert res.speech_onset_ms is not None and 500.0 <= res.speech_onset_ms <= 900.0
    assert res.voiced_audio.size < padded.size


def test_fastapi_rest_forensics_and_websocket_stream() -> None:
    backend = MockModelBackend(cm1_margin=3.2, cm2_margin=2.9)
    app = create_app(backend=backend, enable_vad=False)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["device"] == "Mock-H100"

    wav_bytes = encode_wav_bytes(_make_wideband_speech_like(2.5))
    r_up = client.post(
        "/api/analyze-file",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        data={"mode": "CM_ONLY", "speaker_id": "alice", "simulate_pstn": "false"},
    )
    assert r_up.status_code == 200
    dec = r_up.json()
    assert dec["decision"] == "ALLOW"

    # Forensic report HTML renders cleanly
    r_for = client.get(f"/api/forensics/{dec['decision_id']}")
    assert r_for.status_code == 200
    assert "Biometric Forensic Report" in r_for.text

    # Demo attack endpoint + invalid attack kind + oversized upload (413)
    r_att = client.post(
        "/api/demo-attack/synthetic_clone", data={"speaker_id": "alice", "mode": "CM_ONLY"}
    )
    assert r_att.status_code == 200
    assert "decision" in r_att.json() and "audio_data_uri" in r_att.json()
    assert client.post("/api/demo-attack/unknown_kind").status_code == 400
    r_big = client.post(
        "/api/analyze-file",
        files={"file": ("huge.wav", b"\x00" * (15 * 1024 * 1024 + 10), "audio/wav")},
    )
    assert r_big.status_code == 413

    # WebSocket 500ms sliding-window hop + malformed JSON resilience
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text("not-valid-json")
        err = ws.receive_json()
        assert err["type"] == "error"
        ws.send_json(
            {"type": "config", "mode": "CM_ONLY", "speaker_id": "alice", "simulate_pstn": False}
        )
        ack = ws.receive_json()
        assert ack["type"] == "ack"
        audio = _make_wideband_speech_like(2.2)
        pcm16 = (audio * 32767.0).astype("<i2").tobytes()
        ws.send_bytes(pcm16)
        msg = ws.receive_json()
        assert msg["type"] == "decision"
        assert msg["payload"]["decision"] == "ALLOW"


def test_speaker_persistence_and_genuine_backup_run(tmp_path) -> None:
    store = tmp_path / "speakers.npz"
    backend = MockModelBackend(cm1_margin=3.2, cm2_margin=2.9)
    wav_bytes = encode_wav_bytes(_make_wideband_speech_like(2.5))

    app1 = create_app(backend=backend, enable_vad=False, speaker_store_path=store)
    c1 = TestClient(app1)
    assert (
        c1.post("/api/demo-attack/genuine_backup", data={"speaker_id": "alice"}).status_code == 400
    )
    for _ in range(3):
        r = c1.post(
            "/api/enroll",
            files={"file": ("v.wav", wav_bytes, "audio/wav")},
            data={"speaker_id": "alice"},
        )
        assert r.status_code == 200 and r.json()["accepted"] is True

    # Simulate server restart: fresh app restores alice + reference audio from speakers.npz
    app2 = create_app(backend=backend, enable_vad=False, speaker_store_path=store)
    c2 = TestClient(app2)
    speakers = c2.get("/api/speakers").json()["speakers"]
    assert len(speakers) == 1 and speakers[0]["enrolled"] is True
    r_bk = c2.post(
        "/api/demo-attack/genuine_backup", data={"speaker_id": "alice", "mode": "ASV_PLUS_CM"}
    )
    assert r_bk.status_code == 200
    assert r_bk.json()["decision"]["decision"] == "ALLOW"
    assert r_bk.json()["decision"]["scores"]["asv_cosine"] > 0.95

    # Clear persists removal across restart
    assert c2.delete("/api/speakers/alice").json()["removed"] is True
    app3 = create_app(backend=backend, enable_vad=False, speaker_store_path=store)
    assert TestClient(app3).get("/api/speakers").json()["speakers"] == []
