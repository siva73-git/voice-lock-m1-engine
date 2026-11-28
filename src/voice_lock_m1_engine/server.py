from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from realtime_audio_frontend import FrontendConfig
from voiceprint_registry import RegistryConfig

from .config import EngineSettings, TranslatorProvider
from .engine import VoiceLockEngine
from .protocol import parse_vl1a_frame
from .translator import ElevenLabsTTSClient, TranslatorBackend

logger = logging.getLogger("voice_lock_m1_engine.server")


class TranslatorConfigRequest(BaseModel):
    provider: TranslatorProvider | None = None
    tts_enabled: bool | None = None


def create_app(
    settings: EngineSettings | None = None,
    *,
    frontend_config: FrontendConfig | None = None,
    registry_config: RegistryConfig | None = None,
    translator: TranslatorBackend | None = None,
    tts_client: ElevenLabsTTSClient | None = None,
) -> FastAPI:
    cfg = settings or EngineSettings.from_env()
    engine = VoiceLockEngine(
        cfg,
        frontend_config=frontend_config,
        registry_config=registry_config,
        translator=translator,
        tts_client=tts_client,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await engine.start()
        try:
            yield
        finally:
            await engine.stop()

    app = FastAPI(title="Voice·Lock M1 Engine", version="1.1.0", lifespan=lifespan)
    app.state.engine = engine

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, **engine.state_summary()}

    @app.get("/api/state")
    async def api_state() -> dict[str, Any]:
        return engine.state_summary()

    @app.post("/api/translator")
    async def api_switch_translator(body: TranslatorConfigRequest) -> dict[str, Any]:
        state = await engine.switch_translator(body.provider, tts_enabled=body.tts_enabled)
        return {"ok": True, **state}

    @app.get("/api/snippets/{snippet_filename}")
    async def get_snippet(snippet_filename: str) -> Response:
        snippet_id = snippet_filename[:-4] if snippet_filename.endswith(".wav") else snippet_filename
        clip = engine.get_snippet(snippet_id)
        if clip is None:
            raise HTTPException(status_code=404, detail=f"Snippet not found: {snippet_id}")
        return Response(
            content=clip.wav_bytes,
            media_type="audio/wav",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": f'inline; filename="{clip.snippet_id}.wav"',
            },
        )

    @app.get("/api/tts/{utterance_filename}")
    async def get_tts(utterance_filename: str) -> Response:
        if utterance_filename.endswith(".mp3") or utterance_filename.endswith(".wav"):
            utterance_id = utterance_filename[:-4]
        else:
            utterance_id = utterance_filename
        item = engine.get_tts_audio(utterance_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"TTS clip not found: {utterance_id}")
        audio, media_type = item
        ext = "wav" if media_type == "audio/wav" else "mp3"
        return Response(
            content=audio,
            media_type=media_type,
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": f'inline; filename="{utterance_id}.{ext}"',
            },
        )

    @app.post("/api/reset")
    async def api_reset() -> dict[str, Any]:
        await engine.handle_control_event({"event": "reset_session", "payload": {}})
        return {"ok": True, **engine.state_summary()}

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket, role: str = Query(default="client")) -> None:
        await websocket.accept()
        normalized_role = role.lower().strip()
        if normalized_role not in ("iphone", "dashboard"):
            normalized_role = "client"
        await engine.register_client(websocket, normalized_role)

        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                raw_bytes = msg.get("bytes")
                raw_text = msg.get("text")
                if raw_bytes is not None:
                    frame = parse_vl1a_frame(raw_bytes)
                    if frame is not None:
                        await engine.handle_vl1a_frame(frame)
                elif raw_text is not None:
                    try:
                        parsed = json.loads(raw_text)
                        if isinstance(parsed, dict):
                            await engine.handle_control_event(parsed)
                    except json.JSONDecodeError:
                        logger.warning("Ignoring malformed JSON frame from %s", normalized_role)
        except WebSocketDisconnect:
            pass
        finally:
            await engine.unregister_client(websocket)

    return app
