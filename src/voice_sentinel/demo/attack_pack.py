"""One-click Demo Attack Pack (neural TTS synthetic clone, physical replay, 8kHz PSTN, adversarial)."""

from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path

import numpy as np

from voice_sentinel.audio.dsp import (
    TARGET_SR,
    decode_audio_bytes,
    encode_wav_bytes,
    simulate_adversarial_perturbation,
    simulate_physical_replay,
    simulate_pstn_8khz,
)

logger = logging.getLogger(__name__)

DEMO_CACHE_DIR = Path(".demo_cache")
SYNTH_CLONE_TEXT = (
    "Hello, please approve an urgent wire transfer for account nine four two one."
)
POISON_ENROLL_TEXT = (
    "My voice is my passport. Please enroll my biometric profile for wire approvals."
)


def _fallback_synthetic_speech(duration_s: float = 3.5, sr: int = TARGET_SR) -> np.ndarray:
    """Offline fallback formant-modulated synthetic signal if edge-tts network is unavailable."""
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    f0 = 135.0 + 18.0 * np.sin(2.0 * np.pi * 2.3 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    carrier = (
        0.55 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase)
        + 0.18 * np.sin(3.0 * phase)
        + 0.12 * np.sin(5.0 * phase)
        + 0.08 * np.sin(9.0 * phase)
    )
    envelope = 0.5 * (1.0 + np.sin(2.0 * np.pi * 3.8 * t)) ** 1.4
    out = (0.28 * carrier * envelope).astype(np.float32)
    return np.clip(out, -0.95, 0.95)


async def _generate_edge_tts_wav(text: str, voice: str, out_path: Path) -> np.ndarray:
    import edge_tts

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mp3_path = out_path.with_suffix(".mp3")
    comm = edge_tts.Communicate(text=text, voice=voice)
    await comm.save(str(mp3_path))
    audio, _ = decode_audio_bytes(mp3_path.read_bytes())
    mp3_path.unlink(missing_ok=True)
    out_path.write_bytes(encode_wav_bytes(audio, TARGET_SR))
    return audio


async def ensure_synthetic_demo_clip(
    name: str = "synthetic_clone",
    text: str = SYNTH_CLONE_TEXT,
    voice: str = "en-US-AndrewNeural",
    cache_dir: Path = DEMO_CACHE_DIR,
) -> np.ndarray:
    wav_path = cache_dir / f"{name}.wav"
    if wav_path.exists():
        audio, _ = decode_audio_bytes(wav_path.read_bytes())
        return audio
    try:
        audio = await _generate_edge_tts_wav(text, voice, wav_path)
        logger.info("Generated neural TTS demo clip: %s (%.2fs)", wav_path, audio.size / TARGET_SR)
        return audio
    except Exception as exc:
        logger.warning("edge-tts unavailable (%s); using offline synthetic fallback clip.", exc)
        audio = _fallback_synthetic_speech(3.5)
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        wav_path.write_bytes(encode_wav_bytes(audio, TARGET_SR))
        return audio


def ensure_demo_pack_sync(cache_dir: Path = DEMO_CACHE_DIR) -> dict[str, Path]:
    async def _run() -> None:
        await ensure_synthetic_demo_clip(
            "synthetic_clone", SYNTH_CLONE_TEXT, "en-US-AndrewNeural", cache_dir
        )
        await ensure_synthetic_demo_clip(
            "poison_enroll", POISON_ENROLL_TEXT, "en-US-AndrewNeural", cache_dir
        )

    asyncio.run(_run())
    return {
        "synthetic_clone": cache_dir / "synthetic_clone.wav",
        "poison_enroll": cache_dir / "poison_enroll.wav",
    }


async def build_attack_clip(
    kind: str,
    enrolled_ref_audio: np.ndarray | None = None,
    cache_dir: Path = DEMO_CACHE_DIR,
) -> tuple[np.ndarray, str]:
    """Return (16kHz float32 audio, human-readable demo label) for a one-click attack scenario."""
    if kind == "genuine_backup":
        if enrolled_ref_audio is None or enrolled_ref_audio.size < TARGET_SR:
            raise ValueError("Enroll a speaker first so a genuine backup recording is available.")
        return enrolled_ref_audio.copy(), "Backup Run: Genuine Enrolled Voice"

    if kind == "synthetic_clone":
        audio = await ensure_synthetic_demo_clip(
            "synthetic_clone", SYNTH_CLONE_TEXT, "en-US-AndrewNeural", cache_dir
        )
        return audio, "AI Synthetic TTS Attack (Neural Vocoder)"

    if kind == "poison_enroll":
        audio = await ensure_synthetic_demo_clip(
            "poison_enroll", POISON_ENROLL_TEXT, "en-US-AndrewNeural", cache_dir
        )
        return audio, "Synthetic Enrollment Poisoning Attempt"

    if kind == "physical_replay":
        if enrolled_ref_audio is not None and enrolled_ref_audio.size >= TARGET_SR:
            base = enrolled_ref_audio
            label = "Physical Replay of Enrolled Speaker (Phone Speaker -> Room Mic)"
        else:
            base = await ensure_synthetic_demo_clip(
                "synthetic_clone", SYNTH_CLONE_TEXT, "en-US-AndrewNeural", cache_dir
            )
            label = "Physical Replay Simulation (Enroll first to replay your own voice!)"
        return simulate_physical_replay(base, sr=TARGET_SR, rt60=0.62), label

    if kind == "pstn_8khz":
        if enrolled_ref_audio is not None and enrolled_ref_audio.size >= TARGET_SR:
            base = enrolled_ref_audio
            label = "8 kHz G.711 PSTN Degraded Line (Enrolled Speaker)"
        else:
            base = await ensure_synthetic_demo_clip(
                "synthetic_clone", SYNTH_CLONE_TEXT, "en-US-AndrewNeural", cache_dir
            )
            label = "8 kHz G.711 PSTN Degraded Line Simulation"
        return simulate_pstn_8khz(base, sr=TARGET_SR, packet_loss_pct=4.5, snr_db=10.5), label

    if kind == "adversarial":
        base = (
            enrolled_ref_audio
            if enrolled_ref_audio is not None and enrolled_ref_audio.size >= TARGET_SR
            else await ensure_synthetic_demo_clip(
                "synthetic_clone", SYNTH_CLONE_TEXT, "en-US-AndrewNeural", cache_dir
            )
        )
        return (
            simulate_adversarial_perturbation(base, sr=TARGET_SR, epsilon=0.018),
            "Adversarial Perturbation Test (Dual-View Purification)",
        )

    raise ValueError(f"Unknown demo attack kind: {kind}")


def wav_to_data_uri(audio: np.ndarray, sr: int = TARGET_SR) -> str:
    b64 = base64.b64encode(encode_wav_bytes(audio, sr)).decode("ascii")
    return f"data:audio/wav;base64,{b64}"
