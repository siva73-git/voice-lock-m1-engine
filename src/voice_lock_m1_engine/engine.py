from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from fastapi import WebSocket
from realtime_audio_frontend import AudioFrontend, FrontendConfig, SpeechSegment
from voiceprint_registry import AudioSegmentInput, RegistryConfig, SnippetClip, VoicebookStore, VoiceprintRegistry

from .config import EngineSettings, TranslatorProvider
from .protocol import VL1AFrame, make_envelope, now_ms
from .realtime_stream import (
    BaseContinuousStream,
    ContinuousGPTLiveStream,
    ContinuousRealtimeTranslateStream,
    StreamCaptionEvent,
)
from .translator import (
    ElevenLabsTTSClient,
    ElevenLabsTranslator,
    GPTLiveTranslator,
    MockTranslator,
    OpenAIRealtimeTranslator,
    TranslatorBackend,
)

logger = logging.getLogger("voice_lock_m1_engine.engine")


@dataclass(slots=True)
class ConnectedClient:
    ws: WebSocket
    role: str  # "iphone" | "dashboard" | "client"


@dataclass(slots=True)
class PriorityJob:
    utterance_id: str
    speaker_id: str
    speaker_name: str
    pcm16: bytes
    sample_rate: int
    enqueued_at: float


@dataclass(slots=True)
class BackgroundJob:
    utterance_id: str
    speaker_id: str
    speaker_name: str
    pcm16: bytes
    sample_rate: int
    enqueued_at: float
    ready_at: float


class VoiceLockEngine:
    """
    M1 Pro v1.0/v1.5 Local Split-Compute Orchestrator:
      iPhone VL1A PCM16 -> AudioFrontend (GTCRN + Silero + Pyannote 3.0)
                        -> VoiceprintRegistry (3D-Speaker CAM++ + Voicebook + Snippets)
                        -> Priority Lane (OpenAI GPT Realtime OR ElevenLabs Scribe + LLM + optional ElevenLabs TTS)
                        -> Background Lane (delayed non-locked speaker updates)
                        -> Broadcasts v1.0 protocol events to iPhone & Lovable Dashboard
    """

    def __init__(
        self,
        settings: EngineSettings,
        *,
        frontend_config: FrontendConfig | None = None,
        registry_config: RegistryConfig | None = None,
        translator: TranslatorBackend | None = None,
        tts_client: ElevenLabsTTSClient | None = None,
    ) -> None:
        self.settings = settings
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = f"sess_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        self.frontend = AudioFrontend(
            frontend_config
            or FrontendConfig(
                # Tighter foreground gate rejects music bed from bridging/segmenting as speech
                foreground_gate_ratio=0.22,
                min_speech_ms=550,
                min_silence_ms=350,
            )
        )
        self.voicebook = VoicebookStore(self.settings.voicebook_path)
        self.registry = VoiceprintRegistry(registry_config or RegistryConfig(), voicebook=self.voicebook)

        self.tts_client = tts_client or ElevenLabsTTSClient(
            api_key=self.settings.elevenlabs_api_key,
            voice_id=self.settings.elevenlabs_voice_id,
            model_id=self.settings.elevenlabs_tts_model,
        )
        self.tts_enabled = self.settings.elevenlabs_tts_enabled and self.tts_client.available
        self._custom_translator = translator is not None
        self.translator: TranslatorBackend = translator or self._build_translator(self.settings.translator_provider)
        self._live_stream: BaseContinuousStream | None = (
            None if self._custom_translator else self._build_live_stream(self.settings.translator_provider)
        )
        self._active_speaker_id: str | None = None
        self._stream_utt_id: str | None = None
        self._stream_speech_hangover_frames: int = 0
        self._last_stream_caption_at: float = 0.0
        self._stream_caption_count: int = 0

        self._clients: dict[int, ConnectedClient] = {}
        self._locked_speaker_ids: list[str] = []
        self._snippets: dict[str, SnippetClip] = {}
        self._tts_audio: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
        self._recent_translations: deque[dict[str, Any]] = deque(maxlen=40)
        self._recent_backgrounds: deque[dict[str, Any]] = deque(maxlen=30)

        self._audio_lock = asyncio.Lock()
        self._priority_queue: asyncio.Queue[PriorityJob] = asyncio.Queue(maxsize=16)
        self._bg_queue: asyncio.Queue[BackgroundJob] = asyncio.Queue(maxsize=32)
        self._workers: list[asyncio.Task[None]] = []
        self._utt_seq = 0
        self._bg_seq = 0
        self._frames_received = 0
        self._segments_processed = 0

    def _build_live_stream(self, provider: TranslatorProvider) -> BaseContinuousStream | None:
        if self.settings.offline_mock_translator or not self.settings.openai_api_key:
            return None
        if provider == "realtime_translate":
            return ContinuousRealtimeTranslateStream(
                api_key=self.settings.openai_api_key,
                model=self.settings.realtime_translate_model,
                on_caption=self._on_stream_caption,
                on_status_change=self._on_translator_status,
            )
        if provider == "openai" and self.settings.live_model.lower().startswith("gpt-live"):
            return ContinuousGPTLiveStream(
                api_key=self.settings.openai_api_key,
                model=self.settings.live_model,
                voice=self.settings.live_voice,
                on_caption=self._on_stream_caption,
                on_status_change=self._on_translator_status,
            )
        return None

    def _build_translator(self, provider: TranslatorProvider) -> TranslatorBackend:
        if provider == "mock" or self.settings.offline_mock_translator:
            return MockTranslator()
        if provider == "elevenlabs":
            if self.settings.elevenlabs_api_key:
                return ElevenLabsTranslator(
                    elevenlabs_api_key=self.settings.elevenlabs_api_key,
                    openai_api_key=self.settings.openai_api_key,
                    stt_model=self.settings.elevenlabs_stt_model,
                    text_translate_model=self.settings.text_translate_model,
                    on_status_change=self._on_translator_status,
                )
            logger.warning("ELEVENLABS_API_KEY not set; falling back to OpenAI/Mock translator")
        if self.settings.openai_api_key:
            # Priority/cold-start captions use the continuous Live/Translate stream.
            # This batch translator is only for delayed background speakers — use
            # gpt-audio-mini via OpenAIRealtimeTranslator and NEVER GPTLiveTranslator,
            # which would open competing Live sessions and drop the continuous stream.
            return OpenAIRealtimeTranslator(
                api_key=self.settings.openai_api_key,
                realtime_model=self.settings.realtime_model,
                background_model=self.settings.background_model,
                on_status_change=None if provider in ("openai", "realtime_translate") else self._on_translator_status,
            )
        return MockTranslator()

    @property
    def mode(self) -> str:
        return "locked_focus" if self._locked_speaker_ids else "cold_start_discovery"

    @property
    def iphone_connected(self) -> bool:
        return any(c.role == "iphone" for c in self._clients.values())

    @property
    def active_provider_name(self) -> str:
        if self._live_stream is not None:
            return self._live_stream.provider_name
        return self.translator.provider_name

    @property
    def active_model_name(self) -> str:
        if self._live_stream is not None:
            return self._live_stream.model_name
        return getattr(self.translator, "model_name", self.translator.provider_name)

    @property
    def active_translator_status(self) -> str:
        if self._live_stream is not None:
            return self._live_stream.status
        return self.translator.status

    async def start(self) -> None:
        await self.translator.start()
        if self._live_stream is not None:
            await self._live_stream.start()
        if self.tts_client.available:
            await self.tts_client.start()
        self._workers = [
            asyncio.create_task(self._priority_worker(), name="priority-translator-1"),
            asyncio.create_task(self._priority_worker(), name="priority-translator-2"),
            asyncio.create_task(self._priority_worker(), name="priority-translator-3"),
            asyncio.create_task(self._background_worker(), name="background-translator-1"),
            asyncio.create_task(self._background_worker(), name="background-translator-2"),
        ]
        logger.info(
            "VoiceLockEngine started (session=%s, denoiser=%s, vad=%s, osd=%s, embedder=%s, translator=%s[%s:%s], stream=%s, tts=%s)",
            self.session_id,
            self.frontend.denoiser.name,
            self.frontend.vad.name,
            self.frontend.overlap_detector.name,
            self.registry.embedder.name,
            self.active_provider_name,
            self.active_model_name,
            self.active_translator_status,
            self._live_stream is not None,
            self.tts_enabled,
        )

    async def stop(self) -> None:
        for t in self._workers:
            t.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        if self._live_stream is not None:
            await self._live_stream.close()
        await self.translator.close()
        await self.tts_client.close()

    async def _on_translator_status(self, _status: str) -> None:
        await self.broadcast(self._session_state_envelope())

    async def switch_translator(
        self,
        provider: TranslatorProvider | None = None,
        *,
        tts_enabled: bool | None = None,
    ) -> dict[str, Any]:
        """Switch translation backend (`openai` | `realtime_translate` | `elevenlabs` | `mock`) or toggle ElevenLabs TTS live."""
        if tts_enabled is not None:
            self.tts_enabled = bool(tts_enabled) and self.tts_client.available

        if provider is not None and not self._custom_translator and provider != self.active_provider_name:
            old_stream = self._live_stream
            old_translator = self.translator
            new_translator = self._build_translator(provider)
            new_stream = self._build_live_stream(provider)
            await new_translator.start()
            if new_stream is not None:
                await new_stream.start()
            self.translator = new_translator
            self._live_stream = new_stream
            self._stream_utt_id = None
            self.settings.translator_provider = provider
            if old_stream is not None:
                await old_stream.close()
            await old_translator.close()
            logger.info(
                "Switched translation provider to %s (%s, continuous_stream=%s, tts=%s)",
                self.active_provider_name,
                self.active_model_name,
                self._live_stream is not None,
                self.tts_enabled,
            )

        await self.broadcast(self._session_state_envelope())
        return self.state_summary()

    def get_snippet(self, snippet_id: str) -> SnippetClip | None:
        return self._snippets.get(snippet_id)

    def get_tts_audio(self, utterance_id: str) -> tuple[bytes, str] | None:
        return self._tts_audio.get(utterance_id)

    def _cache_tts_audio(self, utterance_id: str, audio_bytes: bytes, media_type: str = "audio/mpeg") -> str:
        self._tts_audio[utterance_id] = (audio_bytes, media_type)
        while len(self._tts_audio) > 60:
            self._tts_audio.popitem(last=False)
        ext = "wav" if media_type == "audio/wav" else "mp3"
        return f"/api/tts/{utterance_id}.{ext}"

    def state_summary(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "mode": self.mode,
            "locked_speaker_ids": list(self._locked_speaker_ids),
            "max_locked": self.settings.max_locked,
            "iphone_connected": self.iphone_connected,
            "connected_clients": [c.role for c in self._clients.values()],
            "m1_engine_status": "healthy",
            "gpt_live_status": self.active_translator_status,
            "translator_provider": self.active_provider_name,
            "translator_model": self.active_model_name,
            "continuous_streaming": self._live_stream is not None,
            "elevenlabs_tts_enabled": self.tts_enabled,
            "available_providers": [
                p
                for p, ok in (
                    ("openai", bool(self.settings.openai_api_key)),
                    ("realtime_translate", bool(self.settings.openai_api_key)),
                    ("elevenlabs", bool(self.settings.elevenlabs_api_key)),
                    ("mock", True),
                )
                if ok
            ],
            "frames_received": self._frames_received,
            "segments_processed": self._segments_processed,
            "speakers": [sp.to_public_dict() for sp in self.registry.list_speakers()],
            "voicebook_count": len(self.voicebook.all_records()),
            "snippets_cached": len(self._snippets),
            "tts_clips_cached": len(self._tts_audio),
        }

    # --- WebSocket Client Lifecycle ---

    async def register_client(self, ws: WebSocket, role: str) -> None:
        cid = id(ws)
        was_iphone = self.iphone_connected
        self._clients[cid] = ConnectedClient(ws=ws, role=role)
        logger.info("Client connected (role=%s, total=%d)", role, len(self._clients))

        await self._send_one(ws, self._session_state_envelope())
        await self._send_one(
            ws,
            make_envelope("voicebook_sync", self.session_id, {"entries": self.voicebook.protocol_entries()}),
        )
        for sp in self.registry.list_speakers():
            is_locked = sp.speaker_id in self._locked_speaker_ids
            lane = "priority" if is_locked else ("background" if self._locked_speaker_ids else "active")
            await self._send_one(
                ws,
                make_envelope(
                    "speaker_discovered",
                    self.session_id,
                    {
                        "speaker_id": sp.speaker_id,
                        "display_name": sp.display_name,
                        "voicebook_id": sp.voicebook_id,
                        "confidence": round(sp.confidence, 3),
                        "is_locked": is_locked,
                        "lane": lane,
                        "detected_langs": list(sp.detected_langs),
                    },
                ),
            )
            if sp.best_snippet is not None:
                await self._send_one(ws, self._snippet_envelope(sp.best_snippet))
        for msg in self._recent_translations:
            await self._send_one(ws, msg)
        for msg in self._recent_backgrounds:
            await self._send_one(ws, msg)

        if self.iphone_connected != was_iphone:
            await self.broadcast(self._session_state_envelope())

    async def unregister_client(self, ws: WebSocket) -> None:
        cid = id(ws)
        was_iphone = self.iphone_connected
        client = self._clients.pop(cid, None)
        if client is not None:
            logger.info("Client disconnected (role=%s, total=%d)", client.role, len(self._clients))
            if client.role == "iphone":
                await self.flush_audio()
        if self.iphone_connected != was_iphone:
            await self.broadcast(self._session_state_envelope())

    # --- Inbound Binary Audio Path ---

    async def handle_vl1a_frame(self, frame: VL1AFrame) -> None:
        self._frames_received += 1
        if not frame.pcm16:
            return
        async with self._audio_lock:
            result = await asyncio.to_thread(self.frontend.push, frame.pcm16)

        # Continuous simultaneous interpretation: always feed real denoised PCM.
        # Speech-gating to silence starved Live (registry still saw segments → name OK,
        # captions dark). Live instructions already ignore music/noise.
        if self._live_stream is not None:
            feed_pcm = result.denoised_pcm16 or frame.pcm16
            # Never mute based on last attributed speaker — a ghost SPK_N would
            # permanently silence captions for the locked user.
            await self._live_stream.set_muted(False)
            if feed_pcm:
                await self._live_stream.push_pcm16(
                    feed_pcm,
                    sample_rate=frame.sample_rate,
                    is_speech=bool(result.active_speech),
                )

        for seg in result.segments:
            await self._process_speech_segment(seg)

    async def _on_stream_caption(self, ev: StreamCaptionEvent) -> None:
        """Broadcast live word-by-word captions from continuous GPT-Live-1.1 / gpt-realtime-translate."""
        if not ev.english_text:
            return
        self._last_stream_caption_at = time.monotonic()
        self._stream_caption_count += 1
        if self._stream_caption_count <= 3 or ev.is_final:
            logger.info(
                "Live caption (%s final=%s): %s",
                ev.model,
                ev.is_final,
                ev.english_text[:120],
            )

        # Choose the active speaker for attribution
        speakers = self.registry.list_speakers()
        speaker_id: str | None = None
        if self._locked_speaker_ids:
            if self._active_speaker_id in self._locked_speaker_ids:
                speaker_id = self._active_speaker_id
            else:
                speaker_id = self._locked_speaker_ids[0]
        else:
            if self._active_speaker_id and self.registry.get_speaker(self._active_speaker_id) is not None:
                speaker_id = self._active_speaker_id
            elif speakers:
                speaker_id = speakers[0].speaker_id
            else:
                speaker_id = "SPK_01"

        lane = "priority" if speaker_id in self._locked_speaker_ids else "active"
        if self._stream_utt_id is None:
            self._utt_seq += 1
            self._stream_utt_id = f"utt_{self._utt_seq:04d}"
        utt_id = self._stream_utt_id

        tts_url: str | None = None
        if ev.is_final:
            self._stream_utt_id = None
            if self.registry.get_speaker(speaker_id) is not None:
                self._update_speaker_lang(speaker_id, ev.source_lang)
            if ev.wav_bytes:
                tts_url = self._cache_tts_audio(utt_id, ev.wav_bytes, "audio/wav")

        payload: dict[str, Any] = {
            "utterance_id": utt_id,
            "speaker_id": speaker_id,
            "lane": lane,
            "source_lang": ev.source_lang,
            "english_text": ev.english_text,
            "is_final": ev.is_final,
            "latency_ms": ev.latency_ms,
            "translator_provider": ev.provider,
            "translator_model": ev.model,
        }
        if ev.source_text:
            payload["source_text"] = ev.source_text
        if tts_url:
            payload["tts_audio_url"] = tts_url

        env = make_envelope("translation_update", self.session_id, payload)
        if ev.is_final:
            self._recent_translations.append(env)
        await self.broadcast(env)

        # Cold-start: keep Background panel in sync with the live stream (upsert by utterance_id)
        # so users who expand background aren't stuck on the first final while the speaker
        # card (primary) continues. Locked speakers stay priority-only.
        if lane != "priority":
            bg_env = make_envelope(
                "background_update",
                self.session_id,
                {
                    "utterance_id": utt_id,
                    "speaker_id": speaker_id,
                    "lane": "background",
                    "buffer_delay_s": round(ev.latency_ms / 1000.0, 1),
                    "source_lang": ev.source_lang,
                    "english_text": ev.english_text,
                    "is_final": ev.is_final,
                    "translator_provider": ev.provider,
                    "translator_model": ev.model,
                },
            )
            if ev.is_final:
                self._recent_backgrounds.append(bg_env)
            await self.broadcast(bg_env)

    async def flush_audio(self) -> None:
        async with self._audio_lock:
            segments = await asyncio.to_thread(self.frontend.flush)
            for seg in segments:
                await self._process_speech_segment(seg)

    async def _process_speech_segment(self, seg: SpeechSegment) -> None:
        self._segments_processed += 1
        seg_input = AudioSegmentInput(
            pcm16=seg.pcm16,
            sample_rate=seg.sample_rate,
            segment_id=seg.segment_id,
            start_ms=seg.start_ms,
            end_ms=seg.end_ms,
            duration_ms=seg.duration_ms,
            is_overlap=seg.is_overlap,
            overlap_score=seg.overlap_score,
            snr_db=seg.snr_db,
        )
        ingest_res = await asyncio.to_thread(self.registry.ingest, seg_input)

        for ev in ingest_res.events:
            payload = dict(ev.payload)
            if ev.event == "speaker_discovered":
                sp_id = str(payload["speaker_id"])
                is_locked = sp_id in self._locked_speaker_ids
                payload["is_locked"] = is_locked
                payload["lane"] = "priority" if is_locked else ("background" if self._locked_speaker_ids else "active")
            elif ev.event == "speaker_updated":
                merged_from = payload.get("merged_from") or []
                survivor_id = str(payload["speaker_id"])
                if merged_from:
                    changed = False
                    for old_id in merged_from:
                        if old_id in self._locked_speaker_ids:
                            self._locked_speaker_ids.remove(old_id)
                            if survivor_id not in self._locked_speaker_ids:
                                self._locked_speaker_ids.append(survivor_id)
                            changed = True
                    if changed:
                        await self.broadcast(self._session_state_envelope())
            elif ev.event == "snippet_ready":
                sp_id = str(payload["speaker_id"])
                clip = self.registry.get_snippet(sp_id)
                if clip is not None:
                    self._snippets[clip.snippet_id] = clip
                    payload["snippet_id"] = clip.snippet_id
                    payload["audio_url"] = f"/api/snippets/{clip.snippet_id}.wav"

            await self.broadcast(make_envelope(ev.event, self.session_id, payload))

        speaker_id = ingest_res.speaker_id
        if seg.is_overlap and self._locked_speaker_ids:
            target_match = await asyncio.to_thread(
                self.registry.score_targets,
                seg.pcm16,
                self._locked_speaker_ids,
                sample_rate=seg.sample_rate,
                threshold=0.46,
            )
            if target_match.is_target_match and target_match.best_speaker_id is not None:
                speaker_id = target_match.best_speaker_id
            else:
                return
        elif seg.is_overlap:
            # Cold-start discovery under background music or crosstalk:
            # Don't silently drop speech! Attribute to the dominant discovered speaker
            # so live captions still flow even before the user taps Lock.
            all_ids = [s.speaker_id for s in self.registry.list_speakers()]
            if all_ids and speaker_id is None:
                cand_match = await asyncio.to_thread(
                    self.registry.score_targets,
                    seg.pcm16,
                    all_ids,
                    sample_rate=seg.sample_rate,
                    threshold=0.42,
                )
                if cand_match.is_target_match and cand_match.best_speaker_id is not None:
                    speaker_id = cand_match.best_speaker_id
            if speaker_id is None:
                return

        if speaker_id is None:
            return

        self._active_speaker_id = speaker_id
        sp = self.registry.get_speaker(speaker_id)
        speaker_name = sp.display_name if sp is not None else speaker_id

        # Continuous Live owns low-latency captions when healthy AND recently emitting.
        # If Live is dark (reconnect, starved audio, no deltas), fall through to batch
        # so the speaker card / background never stay empty while identity works.
        if self._live_stream is not None:
            stream_ok = self._live_stream.status == "connected"
            recent_caption = (time.monotonic() - self._last_stream_caption_at) < 4.0
            if self._locked_speaker_ids and speaker_id not in self._locked_speaker_ids:
                self._enqueue_background(speaker_id, speaker_name, seg.pcm16, seg.sample_rate)
                return
            if stream_ok and recent_caption:
                return
            # Live quiet/degraded — batch priority so captions still appear
            if self._locked_speaker_ids:
                if speaker_id in self._locked_speaker_ids:
                    self._enqueue_priority(speaker_id, speaker_name, seg.pcm16, seg.sample_rate)
                return
            if self.settings.translate_during_cold_start:
                self._enqueue_priority(speaker_id, speaker_name, seg.pcm16, seg.sample_rate)
            return

        if self._locked_speaker_ids:
            if speaker_id in self._locked_speaker_ids:
                self._enqueue_priority(speaker_id, speaker_name, seg.pcm16, seg.sample_rate)
            else:
                self._enqueue_background(speaker_id, speaker_name, seg.pcm16, seg.sample_rate)
        elif self.settings.translate_during_cold_start:
            self._enqueue_priority(speaker_id, speaker_name, seg.pcm16, seg.sample_rate)

    def _enqueue_priority(self, speaker_id: str, speaker_name: str, pcm16: bytes, sample_rate: int) -> None:
        self._utt_seq += 1
        job = PriorityJob(
            utterance_id=f"utt_{self._utt_seq:04d}",
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            pcm16=pcm16,
            sample_rate=sample_rate,
            enqueued_at=time.monotonic(),
        )
        if self._priority_queue.full():
            try:
                self._priority_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self._priority_queue.put_nowait(job)

    def _enqueue_background(self, speaker_id: str, speaker_name: str, pcm16: bytes, sample_rate: int) -> None:
        self._bg_seq += 1
        now = time.monotonic()
        job = BackgroundJob(
            utterance_id=f"bg_{self._bg_seq:04d}",
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            pcm16=pcm16,
            sample_rate=sample_rate,
            enqueued_at=now,
            ready_at=now + self.settings.background_delay_s,
        )
        if self._bg_queue.full():
            try:
                self._bg_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self._bg_queue.put_nowait(job)

    # --- Async Translation Workers ---

    async def _priority_worker(self) -> None:
        while True:
            job = await self._priority_queue.get()
            try:
                lane = "priority" if job.speaker_id in self._locked_speaker_ids else "active"

                async def _on_delta(partial_text: str, lang: str) -> None:
                    elapsed_ms = int(round((time.monotonic() - job.enqueued_at) * 1000))
                    env = make_envelope(
                        "translation_update",
                        self.session_id,
                        {
                            "utterance_id": job.utterance_id,
                            "speaker_id": job.speaker_id,
                            "lane": lane,
                            "source_lang": lang,
                            "english_text": partial_text,
                            "is_final": False,
                            "latency_ms": elapsed_ms,
                            "translator_provider": self.translator.provider_name,
                        },
                    )
                    await self.broadcast(env)

                res = await self.translator.translate_priority(
                    job.pcm16,
                    sample_rate=job.sample_rate,
                    speaker_hint=job.speaker_name,
                    on_delta=_on_delta,
                )
                if res.english_text and res.source_lang != "none":
                    self._update_speaker_lang(job.speaker_id, res.source_lang)

                    # Spoken English audio:
                    # 1. Native speech-to-speech audio from GPT-Live-1.1 (audio/wav, zero extra hop), OR
                    # 2. ElevenLabs Flash v2.5 synthesis (audio/mpeg) when elevenlabs_tts_enabled=True
                    tts_url: str | None = None
                    if self.tts_enabled and res.provider == "elevenlabs":
                        audio_bytes = await self.tts_client.synthesize(res.english_text)
                        if audio_bytes:
                            tts_url = self._cache_tts_audio(job.utterance_id, audio_bytes, "audio/mpeg")
                    elif res.tts_audio_bytes:
                        tts_url = self._cache_tts_audio(job.utterance_id, res.tts_audio_bytes, res.tts_media_type)
                    elif self.tts_enabled:
                        audio_bytes = await self.tts_client.synthesize(res.english_text)
                        if audio_bytes:
                            tts_url = self._cache_tts_audio(job.utterance_id, audio_bytes, "audio/mpeg")

                    payload: dict[str, Any] = {
                        "utterance_id": job.utterance_id,
                        "speaker_id": job.speaker_id,
                        "lane": lane,
                        "source_lang": res.source_lang,
                        "english_text": res.english_text,
                        "is_final": True,
                        "latency_ms": res.latency_ms,
                        "translator_provider": res.provider,
                        "translator_model": res.model or getattr(self.translator, "model_name", res.provider),
                    }
                    if res.source_text:
                        payload["source_text"] = res.source_text
                    if tts_url:
                        payload["tts_audio_url"] = tts_url

                    env = make_envelope("translation_update", self.session_id, payload)
                    self._recent_translations.append(env)
                    await self.broadcast(env)

                    # During cold_start_discovery (no speaker locked yet), also mirror to
                    # background_update so dashboards that only expand priority cards on lock
                    # still show live transcriptions immediately before locking.
                    if lane != "priority":
                        bg_env = make_envelope(
                            "background_update",
                            self.session_id,
                            {
                                "utterance_id": job.utterance_id,
                                "speaker_id": job.speaker_id,
                                "lane": "background",
                                "buffer_delay_s": round(res.latency_ms / 1000.0, 1),
                                "source_lang": res.source_lang,
                                "english_text": res.english_text,
                                "is_final": True,
                                "translator_provider": res.provider,
                                "translator_model": payload["translator_model"],
                            },
                        )
                        self._recent_backgrounds.append(bg_env)
                        await self.broadcast(bg_env)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Priority translation worker error: %s", exc)
            finally:
                self._priority_queue.task_done()

    async def _background_worker(self) -> None:
        while True:
            job = await self._bg_queue.get()
            try:
                wait_s = job.ready_at - time.monotonic()
                if wait_s > 0:
                    await asyncio.sleep(wait_s)
                res = await self.translator.translate_background(
                    job.pcm16,
                    sample_rate=job.sample_rate,
                    speaker_hint=job.speaker_name,
                )
                if res.english_text and res.source_lang != "none":
                    self._update_speaker_lang(job.speaker_id, res.source_lang)
                    delay_s = round(time.monotonic() - job.enqueued_at, 1)
                    payload: dict[str, Any] = {
                        "utterance_id": job.utterance_id,
                        "speaker_id": job.speaker_id,
                        "lane": "background",
                        "buffer_delay_s": delay_s,
                        "source_lang": res.source_lang,
                        "english_text": res.english_text,
                        "is_final": True,
                        "translator_provider": res.provider,
                        "translator_model": res.model or getattr(self.translator, "model_name", res.provider),
                    }
                    if res.source_text:
                        payload["source_text"] = res.source_text
                    env = make_envelope("background_update", self.session_id, payload)
                    self._recent_backgrounds.append(env)
                    await self.broadcast(env)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Background translation worker error: %s", exc)
            finally:
                self._bg_queue.task_done()

    def _update_speaker_lang(self, speaker_id: str, lang: str) -> None:
        if lang not in ("yue", "zh", "en"):
            return
        sp = self.registry.get_speaker(speaker_id)
        if sp is not None and lang not in sp.detected_langs:
            sp.detected_langs.append(lang)

    # --- Inbound JSON Control Events ---

    async def handle_control_event(self, message: dict[str, Any]) -> None:
        event = str(message.get("event", ""))
        payload = message.get("payload") or {}

        if event == "lock_speaker":
            sp_id = str(payload.get("speaker_id", ""))
            if not sp_id or self.registry.get_speaker(sp_id) is None:
                return
            if sp_id not in self._locked_speaker_ids:
                if len(self._locked_speaker_ids) >= self.settings.max_locked:
                    self._locked_speaker_ids.pop(0)
                self._locked_speaker_ids.append(sp_id)
            self._active_speaker_id = sp_id
            if self._live_stream is not None:
                await self._live_stream.set_muted(False)
            await self.broadcast(self._session_state_envelope())

        elif event == "unlock_speaker":
            sp_id = str(payload.get("speaker_id", ""))
            if sp_id in self._locked_speaker_ids:
                self._locked_speaker_ids.remove(sp_id)
            if self._live_stream is not None and not self._locked_speaker_ids:
                await self._live_stream.set_muted(False)
            await self.broadcast(self._session_state_envelope())

        elif event == "request_snippet":
            sp_id = str(payload.get("speaker_id", ""))
            clip = self.registry.get_snippet(sp_id)
            if clip is not None:
                self._snippets[clip.snippet_id] = clip
                await self.broadcast(self._snippet_envelope(clip))

        elif event == "save_voicebook_entry":
            sp_id = str(payload.get("speaker_id", ""))
            vb_id = str(payload.get("voicebook_id") or f"vb_{sp_id.lower()}_{now_ms() % 10000}")
            name = str(payload.get("name") or sp_id).strip()
            langs = [str(x) for x in (payload.get("preferred_langs") or ["yue", "en"])]
            preselected = bool(payload.get("preselected", False))
            events = self.registry.save_voicebook_entry(
                speaker_id=sp_id,
                voicebook_id=vb_id,
                name=name,
                preferred_langs=langs,
                preselected=preselected,
            )
            for ev in events:
                await self.broadcast(make_envelope(ev.event, self.session_id, dict(ev.payload)))

        elif event == "set_preselected_speakers":
            vb_ids = [str(x) for x in (payload.get("voicebook_ids") or [])]
            ev = self.registry.set_preselected(vb_ids)
            await self.broadcast(make_envelope(ev.event, self.session_id, dict(ev.payload)))

        elif event == "set_translator":
            raw_p = payload.get("provider")
            provider: TranslatorProvider | None = (
                raw_p if raw_p in ("openai", "realtime_translate", "elevenlabs", "mock") else None
            )
            tts_flag = payload.get("tts_enabled")
            await self.switch_translator(provider, tts_enabled=bool(tts_flag) if tts_flag is not None else None)

        elif event == "reset_session":
            async with self._audio_lock:
                self.frontend.reset()
                self.registry.reset_session()
                self._locked_speaker_ids.clear()
                self._snippets.clear()
                self._tts_audio.clear()
                self._recent_translations.clear()
                self._recent_backgrounds.clear()
                self._active_speaker_id = None
                self._stream_utt_id = None
                self._last_stream_caption_at = 0.0
                self._stream_caption_count = 0
                self._stream_speech_hangover_frames = 0
            if self._live_stream is not None:
                await self._live_stream.reset_buffers()
            await self.broadcast(self._session_state_envelope())
            await self.broadcast(
                make_envelope("voicebook_sync", self.session_id, {"entries": self.voicebook.protocol_entries()})
            )

    # --- Helpers ---

    def _session_state_envelope(self) -> dict[str, Any]:
        return make_envelope(
            "session_state",
            self.session_id,
            {
                "mode": self.mode,
                "locked_speaker_ids": list(self._locked_speaker_ids),
                "max_locked": self.settings.max_locked,
                "iphone_connected": self.iphone_connected,
                "m1_engine_status": "healthy",
                "gpt_live_status": self.active_translator_status,
                "translator_provider": self.active_provider_name,
                "translator_model": self.active_model_name,
                "continuous_streaming": self._live_stream is not None,
                "elevenlabs_tts_enabled": self.tts_enabled,
            },
        )

    def _snippet_envelope(self, clip: SnippetClip) -> dict[str, Any]:
        return make_envelope(
            "snippet_ready",
            self.session_id,
            {
                "snippet_id": clip.snippet_id,
                "speaker_id": clip.speaker_id,
                "duration_ms": clip.duration_ms,
                "audio_format": clip.audio_format,
                "audio_url": f"/api/snippets/{clip.snippet_id}.wav",
                "audio_base64": None,
            },
        )

    async def broadcast(self, message: dict[str, Any]) -> None:
        if not self._clients:
            return
        dead: list[WebSocket] = []
        for client in list(self._clients.values()):
            try:
                await client.ws.send_json(message)
            except Exception:
                dead.append(client.ws)
        for ws in dead:
            await self.unregister_client(ws)

    @staticmethod
    async def _send_one(ws: WebSocket, message: dict[str, Any]) -> None:
        try:
            await ws.send_json(message)
        except Exception:
            pass
