"""Deterministic CPU DSP Physical Replay Analyzer (4 pitch- and VAD-invariant acoustic cues)."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

from voice_sentinel.audio.dsp import TARGET_SR, ensure_mono_float32
from voice_sentinel.contracts import ChannelClass, ReplayCues


class PhysicalReplayAnalyzer:
    """Detects physical loudspeaker-to-microphone replay attacks independent of synthetic CM."""

    def analyze(
        self, audio: np.ndarray, channel_class: ChannelClass, sr: int = TARGET_SR
    ) -> tuple[float, ReplayCues]:
        """Return (calibrated_replay_llr, ReplayCues).

        Positive replay_llr = genuine direct microphone.
        Negative replay_llr = physical loudspeaker replay detected.
        """
        arr = ensure_mono_float32(audio)
        if arr.size < 1024:
            cues = ReplayCues(
                spectral_tilt_db=0.0,
                comb_reflection_ratio=0.0,
                thd_peak_delta=0.0,
                sub_bass_ratio_db=0.0,
                raw_replay_score=0.0,
            )
            return 1.8, cues

        # 1. Double-channel spectral tilt & speaker cabinet resonance (450-1300 Hz vs 4200-7400 Hz)
        nperseg = min(1024, arr.size)
        freqs, psd = signal.welch(arr, fs=sr, nperseg=nperseg)
        psd = np.maximum(psd, 1e-15)

        def band_energy(lo: float, hi: float) -> float:
            mask = (freqs >= lo) & (freqs <= hi)
            if not np.any(mask):
                return 1e-15
            return float(np.mean(psd[mask]))

        e_sub = band_energy(45.0, 175.0)
        e_lowmid = band_energy(220.0, 650.0)
        e_cabinet = band_energy(450.0, 1300.0)
        e_high = band_energy(4200.0, 7400.0)

        # Positive tilt means cabinet energy strongly dominates upper air band
        spectral_tilt_db = 10.0 * math.log10((e_cabinet + 1e-15) / (e_high + 1e-15))
        # Strong negative ratio means missing <175 Hz direct-mic proximity energy
        sub_bass_ratio_db = 10.0 * math.log10((e_sub + 1e-15) / (e_lowmid + 1e-15))

        # 2. High-frequency log-PSD comb-filter ripple (1.2-4.2 kHz, independent of vocal F0 and VAD!)
        mid_mask = (freqs >= 1200.0) & (freqs <= 4200.0)
        log_mid = np.log10(psd[mid_mask] + 1e-15)
        if log_mid.size >= 16:
            ksize = min(9, (log_mid.size // 2) * 2 - 1)
            detrended = log_mid - signal.medfilt(log_mid, kernel_size=ksize)
            comb_reflection_ratio = float(np.std(detrended))
        else:
            comb_reflection_ratio = 0.0

        # 3. Envelope-correlated loudspeaker THD proxy: high-band spectral flatness jump on loud peaks
        frame_len = 512
        hop = 256
        n_frames = max(1, (arr.size - frame_len) // hop + 1)
        win = np.hanning(frame_len).astype(np.float32)
        rms_vals: list[float] = []
        flatness_vals: list[float] = []

        for i in range(min(n_frames, 160)):
            seg = arr[i * hop : i * hop + frame_len]
            if seg.size < frame_len:
                seg = np.pad(seg, (0, frame_len - seg.size))
            frame_rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            if frame_rms < 0.01:
                continue
            spec = np.abs(np.fft.rfft(seg * win)) + 1e-9
            hi_spec = spec[int(len(spec) * 0.25) : int(len(spec) * 0.65)]
            gmean = float(np.exp(np.mean(np.log(hi_spec + 1e-9))))
            amean = float(np.mean(hi_spec) + 1e-9)
            rms_vals.append(frame_rms)
            flatness_vals.append(gmean / amean)

        if len(rms_vals) >= 6:
            rms_arr = np.array(rms_vals)
            flat_arr = np.array(flatness_vals)
            loud_mask = rms_arr >= np.percentile(rms_arr, 80)
            mid_mask_f = (rms_arr >= np.percentile(rms_arr, 35)) & (
                rms_arr <= np.percentile(rms_arr, 65)
            )
            loud_flat = float(np.mean(flat_arr[loud_mask])) if np.any(loud_mask) else 0.0
            mid_flat = float(np.mean(flat_arr[mid_mask_f])) if np.any(mid_mask_f) else 0.0
            thd_peak_delta = float(loud_flat - mid_flat)
        else:
            thd_peak_delta = 0.0

        # 4. Channel-aware replay scoring (requires multi-cue corroboration on WB_16k)
        if channel_class == ChannelClass.WB_16K:
            tilt_excess = min(1.5, max(0.0, (spectral_tilt_db - 16.0) / 6.0))
            sub_bass_excess = min(1.5, max(0.0, (-14.0 - sub_bass_ratio_db) / 5.5))
            comb_excess = min(1.5, max(0.0, (comb_reflection_ratio - 0.18) / 0.22))
            thd_excess = min(1.5, max(0.0, (thd_peak_delta - 0.010) / 0.028))

            active_cues = sum(
                1 for v in (tilt_excess, sub_bass_excess, comb_excess, thd_excess) if v > 0.20
            )
            raw_replay_score = (
                0.32 * tilt_excess
                + 0.34 * sub_bass_excess
                + 0.14 * comb_excess
                + 0.20 * thd_excess
            )
            # Single-cue protection: damp isolated quirks unless >=2 acoustic cues agree
            if active_cues < 2:
                raw_replay_score *= 0.35
        else:
            # Narrowband PSTN (G.711 cuts <300 Hz and >3400 Hz) relies on comb ripple + THD only
            comb_excess = min(1.5, max(0.0, (comb_reflection_ratio - 0.45) / 0.30))
            thd_excess = min(1.5, max(0.0, (thd_peak_delta - 0.025) / 0.040))
            raw_replay_score = 0.55 * comb_excess + 0.45 * thd_excess

        # Calibrated LLR: clean direct mic sits around +1.4 to +2.2; physical replay drops < -0.6
        replay_llr = float(np.clip(2.2 - 5.2 * raw_replay_score, -6.0, 3.5))

        cues = ReplayCues(
            spectral_tilt_db=round(spectral_tilt_db, 2),
            comb_reflection_ratio=round(comb_reflection_ratio, 3),
            thd_peak_delta=round(thd_peak_delta, 4),
            sub_bass_ratio_db=round(sub_bass_ratio_db, 2),
            raw_replay_score=round(raw_replay_score, 3),
        )
        return round(replay_llr, 3), cues
