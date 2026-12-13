"""Pure-Python/SciPy audio decoding, bandwidth estimation, telephony simulation, and spectrograms."""

from __future__ import annotations

import base64
import io
import math
import struct
import zlib

import numpy as np
import soundfile as sf
from scipy import signal

from voice_sentinel.contracts import AnomalyWindow, ChannelClass

TARGET_SR = 16000


def ensure_mono_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    elif arr.ndim > 2:
        arr = arr.reshape(-1).astype(np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(arr, -1.0, 1.0).astype(np.float32)


def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    mono = ensure_mono_float32(audio)
    if mono.size == 0 or orig_sr == TARGET_SR:
        return mono
    g = math.gcd(int(orig_sr), TARGET_SR)
    up = TARGET_SR // g
    down = int(orig_sr) // g
    resampled = signal.resample_poly(mono, up, down).astype(np.float32)
    return np.clip(resampled, -1.0, 1.0)


def decode_audio_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV/MP3/OGG/FLAC bytes via libsndfile without requiring system ffmpeg."""
    with io.BytesIO(data) as buf:
        waveform, sr = sf.read(buf, dtype="float32", always_2d=False)
    return resample_to_16k(waveform, int(sr)), int(sr)


def encode_wav_bytes(audio: np.ndarray, sr: int = TARGET_SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, ensure_mono_float32(audio), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def pcm16_bytes_to_float32(data: bytes, sr: int = TARGET_SR) -> np.ndarray:
    if not data:
        return np.zeros(0, dtype=np.float32)
    usable = len(data) - (len(data) % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.frombuffer(data[:usable], dtype="<i2").astype(np.float32) / 32768.0
    return resample_to_16k(arr, sr)


def rms_normalize(audio: np.ndarray, target_rms: float = 0.08) -> np.ndarray:
    arr = ensure_mono_float32(audio)
    rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
    if rms < 1e-5:
        return arr
    gain = min(target_rms / rms, 12.0)
    return np.clip(arr * gain, -0.98, 0.98).astype(np.float32)


def estimate_bandwidth_and_snr(
    audio: np.ndarray, sr: int = TARGET_SR
) -> tuple[float, float, ChannelClass]:
    """Compute f99 effective spectral bandwidth (Hz) and active-frame SNR (dB)."""
    arr = ensure_mono_float32(audio)
    if arr.size < 512:
        return 0.0, 0.0, ChannelClass.NB_8K

    nperseg = min(1024, arr.size)
    freqs, psd = signal.welch(arr, fs=sr, nperseg=nperseg)
    psd = np.maximum(psd, 1e-15)
    # Ignore DC/rumble below 80 Hz when finding upper spectral roll-off
    valid = freqs >= 80.0
    f_v = freqs[valid]
    p_v = psd[valid]
    cum = np.cumsum(p_v)
    total = float(cum[-1]) if cum.size else 0.0
    if total <= 1e-14:
        f99 = 0.0
    else:
        idx = int(np.searchsorted(cum, 0.99 * total))
        idx = min(idx, len(f_v) - 1)
        f99 = float(f_v[idx])

    # Frame-level SNR from 20ms RMS distribution (90th pct speech vs 15th pct noise floor)
    frame_len = max(1, int(0.02 * sr))
    n_frames = arr.size // frame_len
    if n_frames < 3:
        snr_db = 15.0
    else:
        frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
        energies = np.mean(frames * frames, axis=1) + 1e-12
        sig_e = float(np.percentile(energies, 90))
        noise_e = float(np.percentile(energies, 15))
        snr_db = float(np.clip(10.0 * math.log10(sig_e / max(noise_e, 1e-12)), -5.0, 45.0))

    ch = ChannelClass.NB_8K if f99 < 3850.0 else ChannelClass.WB_16K
    return round(f99, 1), round(snr_db, 1), ch


def _ulaw_compand(x: np.ndarray, mu: float = 255.0) -> np.ndarray:
    """True ITU-T G.711 mu-law 8-bit quantization round-trip."""
    x_c = np.clip(x, -1.0, 1.0)
    encoded = np.sign(x_c) * np.log1p(mu * np.abs(x_c)) / math.log1p(mu)
    quantized = np.round((encoded + 1.0) * 127.5) / 127.5 - 1.0
    decoded = np.sign(quantized) * ((1.0 + mu) ** np.abs(quantized) - 1.0) / mu
    return decoded.astype(np.float32)


def simulate_pstn_8khz(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    packet_loss_pct: float = 4.0,
    snr_db: float = 11.0,
    seed: int = 42,
) -> np.ndarray:
    """Simulate harsh 8 kHz G.711 PSTN telephony + burst packet loss + noise."""
    arr = ensure_mono_float32(audio)
    if arr.size < 256:
        return arr

    rng = np.random.default_rng(seed)
    # 1. Telephony bandpass 300 - 3400 Hz
    sos = signal.butter(4, [300.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    band = signal.sosfilt(sos, arr).astype(np.float32)

    # 2. Downsample to 8 kHz -> G.711 mu-law -> upsample back to 16 kHz
    nb = signal.resample_poly(band, 1, 2).astype(np.float32)
    nb_ulaw = _ulaw_compand(nb)
    out = signal.resample_poly(nb_ulaw, 2, 1)[: arr.size].astype(np.float32)

    # 3. Gilbert-Elliott burst packet loss on 20ms frames
    if packet_loss_pct > 0.0:
        frame_len = int(0.02 * sr)
        n_frames = out.size // frame_len
        p_loss = min(max(packet_loss_pct / 100.0, 0.0), 0.35)
        in_burst = False
        for i in range(n_frames):
            if in_burst:
                in_burst = bool(rng.random() < 0.45)
            else:
                in_burst = bool(rng.random() < p_loss * 0.65)
            if in_burst:
                start = i * frame_len
                out[start : start + frame_len] *= 0.05

    # 4. Additive band-limited telephone line/babble noise
    sig_rms = float(np.sqrt(np.mean(out * out) + 1e-12))
    noise_raw = rng.standard_normal(out.size).astype(np.float32)
    noise_bp = signal.sosfilt(sos, noise_raw).astype(np.float32)
    noise_rms = float(np.sqrt(np.mean(noise_bp * noise_bp) + 1e-12))
    desired_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    out = out + noise_bp * (desired_noise_rms / noise_rms)
    return np.clip(out, -0.98, 0.98).astype(np.float32)


def simulate_physical_replay(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    rt60: float = 0.58,
    seed: int = 42,
) -> np.ndarray:
    """Simulate genuine speech replayed through a small phone/laptop speaker in a room."""
    arr = ensure_mono_float32(audio)
    if arr.size < 256:
        return arr

    rng = np.random.default_rng(seed)

    # 1. Small loudspeaker bandwidth (rolls off sub-bass <260 Hz & upper air >5600 Hz, stays WB)
    sos_spk = signal.butter(4, [260.0, 5600.0], btype="bandpass", fs=sr, output="sos")
    spk = signal.sosfilt(sos_spk, arr).astype(np.float32)

    # 2. Small enclosure cabinet resonance boost around 750 Hz
    b_res, a_res = signal.iirpeak(780.0 / (sr / 2.0), Q=2.2)
    spk = (spk + 0.65 * signal.lfilter(b_res, a_res, spk)).astype(np.float32)

    # 3. Miniature driver nonlinear harmonic distortion (envelope-dependent clipping)
    norm_spk = rms_normalize(spk, target_rms=0.14)
    distorted = np.tanh(2.4 * norm_spk) / math.tanh(2.4)
    distorted = distorted + 0.06 * (distorted * distorted)  # asymmetric 2nd harmonic

    # 4. Room impulse response with strong early comb reflections + RT60 diffuse tail
    ir_len = int(min(rt60 * 0.75, 0.45) * sr)
    t = np.arange(ir_len, dtype=np.float32) / sr
    decay = np.exp(-6.91 * t / max(rt60, 0.15))
    rir = rng.standard_normal(ir_len).astype(np.float32) * decay * 0.22
    rir[0] = 1.0
    # Deterministic early reflections creating physical comb filtering (2.5ms, 5.1ms, 8.4ms)
    for delay_ms, amp in ((2.5, 0.55), (5.1, -0.38), (8.4, 0.28), (11.2, 0.18)):
        idx = int(delay_ms * sr / 1000.0)
        if idx < ir_len:
            rir[idx] += amp
    rir /= float(np.sqrt(np.sum(rir * rir) + 1e-12))

    replayed = signal.fftconvolve(distorted, rir, mode="full")[: arr.size].astype(np.float32)

    # 5. Subtle room noise floor
    ambient = rng.standard_normal(arr.size).astype(np.float32) * 0.004
    replayed = rms_normalize(replayed + ambient, target_rms=0.09)
    return np.clip(replayed, -0.98, 0.98).astype(np.float32)


def simulate_adversarial_perturbation(
    audio: np.ndarray, sr: int = TARGET_SR, epsilon: float = 0.014, seed: int = 7
) -> np.ndarray:
    """Create a structured high-frequency perturbation clip to test dual-view purification."""
    arr = ensure_mono_float32(audio)
    if arr.size < 256:
        return arr
    rng = np.random.default_rng(seed)
    t = np.arange(arr.size, dtype=np.float32) / sr
    # High-frequency phase-locked chirps + uniform sign noise (fragile under speed jitter)
    pert = (
        0.55 * np.sign(rng.standard_normal(arr.size))
        + 0.45 * np.sin(2.0 * np.pi * (5900.0 * t + 400.0 * np.sin(2.0 * np.pi * 6.0 * t)))
    ).astype(np.float32)
    sos_hi = signal.butter(4, 4200.0, btype="highpass", fs=sr, output="sos")
    pert_hi = signal.sosfilt(sos_hi, pert).astype(np.float32)
    pert_hi /= float(np.max(np.abs(pert_hi)) + 1e-8)
    return np.clip(arr + epsilon * pert_hi, -0.98, 0.98).astype(np.float32)


def _encode_rgb_png(rgb: np.ndarray) -> bytes:
    """Minimal stdlib+NumPy PNG encoder (replaces matplotlib; ~2 ms per spectrogram)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )


def render_spectrogram_b64(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    anomaly_windows: list[AnomalyWindow] | None = None,
) -> str:
    """Render a compact dark-theme STFT log-power spectrogram PNG as a base64 data URI."""
    arr = ensure_mono_float32(audio)
    if arr.size < 256:
        return ""

    _, times, zxx = signal.stft(arr, fs=sr, nperseg=256, noverlap=192)
    mag_db = 20.0 * np.log10(np.abs(zxx) + 1e-6)
    vmax = float(np.percentile(mag_db, 99.5))
    vmin = max(vmax - 65.0, -90.0)
    norm = np.clip((mag_db - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    # Flip vertically so low frequencies sit at the bottom; magma-like dark palette
    img = norm[::-1, :]
    r = np.clip(img * 1.9 - 0.15, 0.0, 1.0)
    g = np.clip(img * 1.5 - 0.45, 0.0, 1.0) ** 1.2
    b = np.clip(np.sin(img * math.pi) * 0.85 + img * 0.35, 0.0, 1.0)
    rgb = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)

    if anomaly_windows and times.size > 0:
        for w in anomaly_windows:
            mask = (times >= w.start_ms / 1000.0) & (times <= w.end_ms / 1000.0)
            if np.any(mask):
                rgb[:, mask, 0] = np.minimum(255, rgb[:, mask, 0].astype(np.uint16) + 95).astype(
                    np.uint8
                )
                rgb[:, mask, 1] = (rgb[:, mask, 1] * 0.65).astype(np.uint8)

    encoded = base64.b64encode(_encode_rgb_png(rgb)).decode("ascii")
    return f"data:image/png;base64,{encoded}"
