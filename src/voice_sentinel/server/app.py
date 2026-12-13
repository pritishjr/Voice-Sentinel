"""FastAPI REST + WebSocket live server for Voice Sentinel Demo MVP."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from voice_sentinel.audio.dsp import TARGET_SR, decode_audio_bytes, pcm16_bytes_to_float32
from voice_sentinel.audio.replay_analyzer import PhysicalReplayAnalyzer
from voice_sentinel.audio.vad_buffer import EphemeralRingBuffer, SileroVADGate
from voice_sentinel.contracts import AuthDecision, AuthMode
from voice_sentinel.decision.enrollment import EnrollmentService
from voice_sentinel.decision.fusion import DecisionEngine
from voice_sentinel.decision.liveness import ActiveLivenessController
from voice_sentinel.demo.attack_pack import build_attack_clip, wav_to_data_uri
from voice_sentinel.demo.forensics import render_forensic_report_html
from voice_sentinel.models.engine import FrozenModelEngine, ModelBackend

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


async def _read_bounded_upload(file: UploadFile) -> bytes:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio upload exceeds 15 MB limit.")
    return data


class ForensicStore:
    """Bounded in-memory LRU cache (max 100 decisions; zero SSD growth)."""

    def __init__(self, max_entries: int = 100) -> None:
        self.max_entries = max_entries
        self._items: OrderedDict[str, AuthDecision] = OrderedDict()

    def put(self, decision: AuthDecision) -> None:
        self._items[decision.decision_id] = decision
        self._items.move_to_end(decision.decision_id)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)

    def get(self, decision_id: str) -> AuthDecision | None:
        return self._items.get(decision_id)


def create_app(
    *,
    backend: ModelBackend | None = None,
    vad: SileroVADGate | None = None,
    enable_vad: bool = True,
    speaker_store_path: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="Voice Sentinel — Live Demo", version="0.1.0")

    model_backend: ModelBackend = backend or FrozenModelEngine()
    vad_gate: SileroVADGate | None = (
        vad if vad is not None else (SileroVADGate() if enable_vad else None)
    )
    replay_analyzer = PhysicalReplayAnalyzer()
    decision_engine = DecisionEngine(
        backend=model_backend, vad=vad_gate, replay_analyzer=replay_analyzer
    )
    enrollment_svc = EnrollmentService(
        backend=model_backend,
        decision_engine=decision_engine,
        vad=vad_gate,
        replay_analyzer=replay_analyzer,
        samples_required=3,
        store_path=speaker_store_path,
    )
    liveness_ctrl = ActiveLivenessController(
        backend=model_backend, vad=vad_gate, replay_analyzer=replay_analyzer
    )
    forensics_store = ForensicStore(max_entries=100)

    app.state.backend = model_backend
    app.state.decision_engine = decision_engine
    app.state.enrollment = enrollment_svc
    app.state.liveness = liveness_ctrl
    app.state.forensics = forensics_store

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "device": model_backend.device_name,
            "models": model_backend.model_versions,
            "speakers": enrollment_svc.list_speakers(),
        }

    @app.get("/api/speakers")
    async def list_speakers() -> dict[str, Any]:
        return {"speakers": enrollment_svc.list_speakers()}

    @app.delete("/api/speakers/{speaker_id}")
    async def delete_speaker(speaker_id: str) -> dict[str, Any]:
        removed = enrollment_svc.clear_speaker(speaker_id)
        return {"speaker_id": speaker_id, "removed": removed}

    @app.post("/api/enroll")
    async def enroll_sample(
        file: UploadFile = File(...),
        speaker_id: str = Form("alice"),
    ) -> dict[str, Any]:
        raw = await _read_bounded_upload(file)
        try:
            audio, _ = decode_audio_bytes(raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}") from exc
        result = await asyncio.to_thread(enrollment_svc.enroll_sample, speaker_id, audio)
        return result.model_dump()

    @app.post("/api/analyze-file")
    async def analyze_file(
        file: UploadFile = File(...),
        mode: AuthMode = Form(AuthMode.ASV_PLUS_CM),
        speaker_id: str = Form("alice"),
        simulate_pstn: bool = Form(False),
        force_purification: bool = Form(False),
    ) -> dict[str, Any]:
        raw = await _read_bounded_upload(file)
        try:
            audio, native_sr = decode_audio_bytes(raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}") from exc

        emb = enrollment_svc.get_embedding(speaker_id) if mode == AuthMode.ASV_PLUS_CM else None
        eff_mode = mode if emb is not None else AuthMode.CM_ONLY
        decision, _ = await asyncio.to_thread(
            decision_engine.evaluate,
            audio,
            session_id=f"upload_{uuid.uuid4().hex[:8]}",
            mode=eff_mode,
            speaker_id=speaker_id if emb is not None else None,
            enrolled_embedding=emb,
            simulate_pstn=simulate_pstn,
            force_purification=force_purification,
            native_sr=native_sr,
            codec=file.content_type or "audio/wav",
            step_up_factory=liveness_ctrl.issue_challenge,
        )
        forensics_store.put(decision)
        return decision.model_dump(by_alias=True)

    @app.post("/api/demo-attack/{kind}")
    async def run_demo_attack(
        kind: str,
        speaker_id: str = Form("alice"),
        mode: AuthMode = Form(AuthMode.ASV_PLUS_CM),
    ) -> dict[str, Any]:
        ref_audio = enrollment_svc.get_demo_reference_audio(speaker_id)
        try:
            audio, label = await build_attack_clip(kind, enrolled_ref_audio=ref_audio)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        audio_uri = wav_to_data_uri(audio, TARGET_SR)

        if kind == "poison_enroll":
            res = await asyncio.to_thread(enrollment_svc.enroll_sample, speaker_id, audio)
            return {
                "kind": kind,
                "label": label,
                "audio_data_uri": audio_uri,
                "enrollment_result": res.model_dump(),
            }

        emb = enrollment_svc.get_embedding(speaker_id) if mode == AuthMode.ASV_PLUS_CM else None
        eff_mode = mode if emb is not None else AuthMode.CM_ONLY
        decision, _ = await asyncio.to_thread(
            decision_engine.evaluate,
            audio,
            session_id=f"demo_{kind}_{uuid.uuid4().hex[:6]}",
            mode=eff_mode,
            speaker_id=speaker_id if emb is not None else None,
            enrolled_embedding=emb,
            simulate_pstn=False,  # pstn_8khz clip is already PSTN-degraded once by build_attack_clip
            force_purification=(kind == "adversarial"),
            codec="g711_ulaw_sim" if kind == "pstn_8khz" else "demo_wav",
            demo_label=label,
            step_up_factory=liveness_ctrl.issue_challenge,
        )
        forensics_store.put(decision)
        return {
            "kind": kind,
            "label": label,
            "audio_data_uri": audio_uri,
            "decision": decision.model_dump(by_alias=True),
        }

    @app.post("/api/liveness/challenge")
    async def create_challenge(speaker_id: str | None = Form(None)) -> dict[str, Any]:
        chal = liveness_ctrl.issue_challenge(
            session_id=f"liveness_{uuid.uuid4().hex[:8]}",
            speaker_id=speaker_id,
        )
        return chal.model_dump()

    @app.post("/api/liveness/verify")
    async def verify_challenge(
        file: UploadFile = File(...),
        challenge_id: str = Form(...),
        speaker_id: str = Form("alice"),
        onset_ms: float | None = Form(None),
    ) -> dict[str, Any]:
        raw = await _read_bounded_upload(file)
        try:
            audio, _ = decode_audio_bytes(raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}") from exc
        emb = enrollment_svc.get_embedding(speaker_id)
        res = await asyncio.to_thread(
            liveness_ctrl.verify_response,
            challenge_id,
            audio,
            enrolled_embedding=emb,
            client_onset_ms=onset_ms,
        )
        return res.model_dump()

    @app.get("/api/forensics/{decision_id}", response_class=HTMLResponse)
    async def get_forensic_report(decision_id: str) -> HTMLResponse:
        decision = forensics_store.get(decision_id)
        if decision is None:
            raise HTTPException(status_code=404, detail="Decision ID not found in session memory.")
        return HTMLResponse(render_forensic_report_html(decision))

    @app.websocket("/ws/stream")
    async def ws_stream(ws: WebSocket) -> None:
        await ws.accept()
        session_id = f"ws_{uuid.uuid4().hex[:8]}"
        ring = EphemeralRingBuffer(
            sr=TARGET_SR, window_seconds=3.0, min_voiced_seconds=2.0, hop_seconds=0.5
        )
        cfg = {
            "mode": AuthMode.ASV_PLUS_CM,
            "speaker_id": "alice",
            "simulate_pstn": False,
            "sample_rate": TARGET_SR,
        }
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("text") is not None:
                    try:
                        data = json.loads(msg["text"])
                        if not isinstance(data, dict):
                            raise ValueError("Expected JSON object.")
                        if data.get("type") == "config":
                            if "mode" in data:
                                cfg["mode"] = AuthMode(data["mode"])
                            if "speaker_id" in data:
                                cfg["speaker_id"] = str(data["speaker_id"])
                            if "simulate_pstn" in data:
                                cfg["simulate_pstn"] = bool(data["simulate_pstn"])
                            if "sample_rate" in data:
                                sr_val = int(data["sample_rate"])
                                if not (8000 <= sr_val <= 96000):
                                    raise ValueError("sample_rate must be between 8000 and 96000.")
                                cfg["sample_rate"] = sr_val
                            await ws.send_json({"type": "ack", "session_id": session_id})
                        elif data.get("type") == "reset":
                            ring.zeroize()
                    except (json.JSONDecodeError, ValueError, TypeError) as exc:
                        await ws.send_json({"type": "error", "detail": str(exc)})
                elif msg.get("bytes") is not None:
                    chunk = pcm16_bytes_to_float32(msg["bytes"], sr=cfg["sample_rate"])
                    ready = ring.append(chunk)
                    if ready:
                        win = ring.snapshot()
                        sid = cfg["speaker_id"]
                        emb = (
                            enrollment_svc.get_embedding(sid)
                            if cfg["mode"] == AuthMode.ASV_PLUS_CM
                            else None
                        )
                        eff_mode = cfg["mode"] if emb is not None else AuthMode.CM_ONLY
                        decision, _ = await asyncio.to_thread(
                            decision_engine.evaluate,
                            win,
                            session_id=session_id,
                            mode=eff_mode,
                            speaker_id=sid if emb is not None else None,
                            enrolled_embedding=emb,
                            simulate_pstn=cfg["simulate_pstn"],
                            hop_index=ring.hop_index,
                            codec="pcm_i16_ws",
                            step_up_factory=liveness_ctrl.issue_challenge,
                        )
                        win.fill(0.0)
                        forensics_store.put(decision)
                        await ws.send_json(
                            {"type": "decision", "payload": decision.model_dump(by_alias=True)}
                        )
        except WebSocketDisconnect:
            pass
        finally:
            ring.zeroize()

    return app
