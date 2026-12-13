# Voice Sentinel

Real-time **Anti-Spoofing Voice Biometric Authenticator** (Live Demo MVP) built with frozen open-source speech models, zero model training, and no external paid APIs.

It protects high-risk voice flows against AI voice cloning, neural TTS, physical speaker replay, and adversarial audio perturbations—combining speaker verification (**ASV**), heterogeneous spoofing countermeasures (**CM**), deterministic physical-replay DSP, and risk-triggered **Active Liveness** over a FastAPI + WebSocket console.

## How It Works

1. **Channel-Aware Ingestion (`WB_16k` vs. `NB_8k`)**: Decodes audio via `soundfile`/`scipy` (no system `ffmpeg` needed), trims leading/trailing silence with thread-safe **Silero VAD**, estimates effective bandwidth ($f_{99}$) and SNR, and routes scores through separate wideband (16 kHz) and narrowband (8 kHz PSTN) calibration tables.
2. **Frozen FP16 Ensemble + Physical Replay DSP**:
   - **CM1 (Primary SSL Spoof Detector):** `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` (XLS-R 300M) + penultimate SSL embedding tap for OOD drift.
   - **CM2 (Complementary Spoof Detector):** `mo-thecreator/Deepfake-audio-detection` (Wav2Vec2-Base) for cross-architecture disagreement detection.
   - **ASV (Speaker Verification):** `microsoft/wavlm-base-plus-sv` (512-dim L2-normalized embeddings).
   - **Physical Replay Analyzer:** Deterministic CPU DSP extracting cabinet spectral tilt, sub-bass proximity roll-off, high-band comb ripple, and loudspeaker peak THD delta.
   - **Test-Time Adversarial Purification:** Conditional dual-view jitter + G.711 companding check on gray-zone or disagreement windows.
3. **4-State Decision Engine with Hard Tandem Veto**: Emits `ALLOW`, `STEP_UP_LIVENESS`, `DENY`, or `INDETERMINATE_RETRY` with structured reason codes. A high speaker-match score can never override a failed spoof or replay gate.
4. **Risk-Triggered Active Liveness**: On uncertain or degraded narrowband calls, issues an expiring randomized plosive/digit phrase verified via `openai/whisper-base.en` (WER, onset latency, passive CM/replay re-check, and cross-turn ASV continuity).
5. **Ephemeral Privacy & Forensics**: Streaming audio stays in zeroizable RAM ring buffers; enrolled demo speaker centroids persist across restarts in `.demo_cache/speakers.npz`; on-demand printable HTML forensic reports include calibrated LLR breakdowns and pure-NumPy/zlib PNG spectrograms.

Measured on an **NVIDIA H100 NVL**: `1.13–1.20 GB` VRAM, `71.6 ms` p95 CM-only / `88.5 ms` p95 enrolled `ASV+CM` (`<500 ms` SLA), `~3.6 GB` cached Hugging Face weights.

## Quickstart

Requires Python `>=3.13`, [`uv`](https://docs.astral.sh/uv/), and an NVIDIA GPU (CUDA 12.4 wheel pinned in `pyproject.toml`; falls back to CPU if no GPU is present).

```bash
# 1. Install dependencies
uv sync

# 2. Pre-download frozen checkpoints and generate Demo Attack Pack clips
uv run voice-sentinel prepare-demo

# 3. Launch the live security console
uv run voice-sentinel demo --host 127.0.0.1 --port 8000
```

If running on a remote GPU server, forward port `8000` from your laptop so Chrome/Firefox grants microphone access on `http://localhost:8000`:

```bash
ssh -L 8000:localhost:8000 <user>@<server>
```

Open **`http://localhost:8000`**.

## 5-Beat Live Demo Flow

1. **CM-Gated Enrollment:** Record 3 short voice samples (`3/3` verified); click **Poison w/ AI Clone** to confirm synthetic samples are blocked (`ENROLLMENT_SPOOF_BLOCKED`).
2. **Live Genuine Auth:** Click **Start Live Mic Stream** and speak (2s voiced window, 500 ms hops) to stream live `ALLOW` verdicts and scores.
3. **AI Synthetic Clone Attack:** Click **AI Synthetic Clone** (or upload a clone WAV) to trigger `DENY` (`SYNTHETIC_VOCODER_ARTIFACT`).
4. **Physical Replay Attack:** Click **Replay of Enrolled Voice** (or play your voice from a phone speaker into your mic) to see high ASV similarity overridden by `HARD_TANDEM_VETO_ASV_OVERRIDDEN` + `PHYSICAL_REPLAY_DETECTED`.
5. **8 kHz PSTN → Active Liveness & Forensics:** Toggle **Simulate 8 kHz Noisy Phone Line** (or click **8 kHz Degraded PSTN**) to trigger `STEP_UP_LIVENESS`, read the random phrase aloud into Whisper verification, and open the printable **Forensic Report**.

## Project Layout

```text
src/voice_sentinel/
├── __init__.py               # CLI entrypoints (`prepare-demo`, `demo`)
├── contracts.py              # Pydantic v2 AuthDecision, enrollment & liveness schemas
├── audio/
│   ├── dsp.py                # Audio decode, f99 bandwidth/SNR, PSTN/replay sims, PNG spectrogram
│   ├── vad_buffer.py         # Thread-safe Silero VAD gate & zeroizable sliding ring buffer
│   └── replay_analyzer.py    # 4-cue deterministic DSP physical replay analyzer
├── models/
│   └── engine.py             # Frozen FP16 XLS-R / Wav2Vec2 / WavLM-SV / Whisper runner
├── decision/
│   ├── fusion.py             # Channel-calibrated LLR SASV fusion & 4-state Hard Tandem Veto
│   ├── enrollment.py         # CM- and replay-gated 3-sample enrollment (persisted to .demo_cache/speakers.npz)
│   └── liveness.py           # Expiring Whisper Active Liveness & cross-turn ASV check
├── demo/
│   ├── attack_pack.py        # One-click neural TTS, replay, PSTN & adversarial clip generator
│   └── forensics.py          # Printable HTML forensic audit report renderer
└── server/
    ├── app.py                # FastAPI REST + `/ws/stream` WebSocket server (15 MB upload cap)
    └── static/index.html     # Dark-mode Live Security Console UI
tests/
└── test_pipeline.py          # Unit and FastAPI REST/WebSocket security tests
hf_space/
├── index.html                # Standalone static Hugging Face Space interactive showcase
├── demo_data.json            # Pre-computed H100 telemetry & audio bundle (1.4 MB)
└── README.md                 # Static Space metadata
```

## Tests & Lint

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -v
```

## Note on Scope & Model Provenance

This repository is a self-contained **live demo** (unencrypted local `.demo_cache/speakers.npz` for restart resilience and in-memory forensic cache; no database or always-on infrastructure). Before any commercial production deployment, replace local `.npz` storage with an AES-256-GCM database, verify explicit Apache-2.0/MIT training-data provenance for community Hugging Face anti-spoofing checkpoints, and fit channel LLR calibration tables on your target telephony distribution.
