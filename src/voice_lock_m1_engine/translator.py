from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

import httpx
import numpy as np
import websockets
from scipy.signal import resample_poly
from voiceprint_registry import pcm16_to_wav_bytes

logger = logging.getLogger("voice_lock_m1_engine.translator")

DeltaCallback = Callable[[str, str], Awaitable[None]]

TRANSLATION_INSTRUCTIONS = (
    "You are a real-time speech translator for Cantonese (yue), Mandarin (zh), and English (en) code-switching. "
    "Listen to the speaker's audio and output ONLY a single line in the exact format:\n"
    "[LANG] <natural English translation>\n"
    "where LANG is one of: yue, zh, en, mixed. "
    "ALWAYS translate into natural English text — NEVER output Chinese characters, pinyin, or jyutping. "
    "If the speaker is already speaking English, output their cleaned English words after [en]. "
    "If the audio contains only unintelligible noise or silence, output [none]. "
    "Never answer questions, never explain, never add quotes or extra commentary."
)

_LANG_PREFIX_RE = re.compile(r"^\s*\[?(yue|zh|en|mixed|none)\]?\s*[:\-]?\s*(.*)$", re.IGNORECASE | re.DOTALL)


@dataclass(slots=True)
class TranslationResult:
    source_lang: str
    english_text: str
    latency_ms: int


def parse_tagged_translation(raw_text: str) -> tuple[str, str]:
    """Parse `[LANG] English text` (or `LANG English text`) into `(source_lang, clean_english)`."""
    cleaned = raw_text.strip()
    if not cleaned:
        return "en", ""
    m = _LANG_PREFIX_RE.match(cleaned)
    if m:
        lang = m.group(1).lower()
        body = m.group(2).strip()
        if lang == "none":
            return "none", ""
        return lang, body
    return "en", cleaned


def pcm16_16k_to_24k_normalized(pcm16: bytes, sample_rate: int = 16_000) -> bytes:
    """
    Convert 16 kHz mono PCM16 to 24 kHz mono PCM16 (OpenAI Realtime native rate)
    with gentle RMS normalization so quiet iPhone `.measurement` speech (-35 dBFS)
    is clear and intelligible to GPT Realtime.
    """
    usable = len(pcm16) - (len(pcm16) % 2)
    if usable == 0:
        return b""
    x = np.frombuffer(pcm16[:usable], dtype="<i2").astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(x * x) + 1e-10))
    if rms > 1e-4:
        gain = min(14.0, 0.12 / rms)
        x = np.clip(x * gain, -0.95, 0.95)
    if sample_rate == 16_000:
        x24 = resample_poly(x, 3, 2)
    elif sample_rate == 24_000:
        x24 = x
    else:
        from math import gcd

        g = gcd(sample_rate, 24_000)
        x24 = resample_poly(x, 24_000 // g, sample_rate // g)
    return np.clip(np.round(x24 * 32767.0), -32768, 32767).astype("<i2").tobytes()


class TranslatorBackend(Protocol):
    @property
    def status(self) -> str: ...

    async def start(self) -> None: ...

    async def close(self) -> None: ...

    async def translate_priority(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16_000,
        speaker_hint: str = "",
        on_delta: DeltaCallback | None = None,
    ) -> TranslationResult: ...

    async def translate_background(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16_000,
        speaker_hint: str = "",
    ) -> TranslationResult: ...


class OpenAIRealtimeTranslator:
    """
    Dual-lane OpenAI speech translator:
    - Priority lane: warm persistent WebSocket to `wss://api.openai.com/v1/realtime?model=gpt-realtime`
      streaming rolling deltas (`is_final: false`) and final translations (`is_final: true`).
    - Background lane: stateless `POST /v1/chat/completions` (`gpt-audio-mini`) so delayed non-locked
      speakers never contend with the priority Realtime WebSocket.
    """

    def __init__(
        self,
        *,
        api_key: str,
        realtime_model: str = "gpt-realtime",
        background_model: str = "gpt-audio-mini",
        on_status_change: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self._api_key = api_key
        self._realtime_model = realtime_model
        self._background_model = background_model
        self._on_status_change = on_status_change
        self._ws: websockets.ClientConnection | None = None
        self._ws_lock = asyncio.Lock()
        self._http: httpx.AsyncClient | None = None
        self._status = "offline" if not api_key else "connecting"

    async def _set_status(self, new_status: str) -> None:
        if new_status != self._status:
            self._status = new_status
            if self._on_status_change is not None:
                try:
                    await self._on_status_change(new_status)
                except Exception:
                    pass

    @property
    def status(self) -> str:
        return self._status

    async def start(self) -> None:
        if not self._api_key:
            self._status = "offline"
            return
        self._http = httpx.AsyncClient(
            base_url="https://api.openai.com",
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=25.0,
        )
        # Warm up Realtime WebSocket in the background so local port 8765 binds immediately
        asyncio.create_task(self._warm_connect(), name="openai-realtime-warmup")

    async def _warm_connect(self) -> None:
        try:
            async with self._ws_lock:
                await self._ensure_ws()
        except Exception as exc:
            logger.warning("Initial GPT Realtime connect failed (will retry on demand): %s", exc)
            self._status = "degraded"

    async def close(self) -> None:
        async with self._ws_lock:
            if self._ws is not None:
                try:
                    await self._ws.close()
                except Exception:
                    pass
                self._ws = None
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        self._status = "offline"

    async def _ensure_ws(self) -> websockets.ClientConnection:
        if self._ws is not None and self._ws.state.name == "OPEN":
            return self._ws

        self._status = "connecting"
        url = f"wss://api.openai.com/v1/realtime?model={self._realtime_model}"
        ws = await websockets.connect(
            url,
            additional_headers={"Authorization": f"Bearer {self._api_key}"},
            ping_interval=20,
            ping_timeout=20,
            max_size=16 * 1024 * 1024,
        )
        # Wait for session.created
        raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
        ev = json.loads(raw)
        if ev.get("type") == "error":
            await ws.close()
            raise RuntimeError(f"OpenAI Realtime error on connect: {ev}")

        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "type": "realtime",
                        "output_modalities": ["text"],
                        "instructions": TRANSLATION_INSTRUCTIONS,
                        "audio": {
                            "input": {
                                "format": {"type": "audio/pcm", "rate": 24000},
                                "turn_detection": None,
                            }
                        },
                    },
                }
            )
        )
        # Consume until session.updated
        for _ in range(5):
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=10.0))
            if msg.get("type") == "session.updated":
                break
            if msg.get("type") == "error":
                await ws.close()
                raise RuntimeError(f"OpenAI Realtime session.update error: {msg}")

        self._ws = ws
        await self._set_status("connected")
        logger.info("Connected to OpenAI Realtime (%s)", self._realtime_model)
        return ws

    async def translate_priority(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16_000,
        speaker_hint: str = "",
        on_delta: DeltaCallback | None = None,
    ) -> TranslationResult:
        if not self._api_key:
            return TranslationResult(source_lang="none", english_text="", latency_ms=0)

        pcm24 = pcm16_16k_to_24k_normalized(pcm16, sample_rate=sample_rate)
        if not pcm24:
            return TranslationResult(source_lang="none", english_text="", latency_ms=0)

        t0 = time.perf_counter()
        async with self._ws_lock:
            for attempt in range(2):
                try:
                    ws = await self._ensure_ws()
                    # Clear any residual buffer and append full utterance audio
                    await ws.send(json.dumps({"type": "input_audio_buffer.clear"}))
                    b64 = base64.b64encode(pcm24).decode("ascii")
                    await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": b64}))
                    await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
                    await ws.send(json.dumps({"type": "response.create"}))

                    raw_parts: list[str] = []
                    created_item_ids: list[str] = []
                    last_emit_len = 0

                    while True:
                        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=20.0))
                        mtype = msg.get("type", "")
                        if mtype == "conversation.item.created" or mtype == "conversation.item.added":
                            item_id = (msg.get("item") or {}).get("id")
                            if item_id:
                                created_item_ids.append(item_id)
                        elif mtype in ("response.output_text.delta", "response.text.delta"):
                            delta = msg.get("delta", "")
                            if delta:
                                raw_parts.append(delta)
                                combined = "".join(raw_parts)
                                if on_delta is not None and len(combined) - last_emit_len >= 6:
                                    lang, partial = parse_tagged_translation(combined)
                                    if partial and lang != "none":
                                        last_emit_len = len(combined)
                                        await on_delta(partial, lang)
                        elif mtype == "response.done":
                            break
                        elif mtype == "error":
                            raise RuntimeError(f"Realtime turn error: {msg}")

                    # Keep session stateless/fast across long conversations by pruning turn items
                    for item_id in created_item_ids:
                        try:
                            await ws.send(json.dumps({"type": "conversation.item.delete", "item_id": item_id}))
                        except Exception:
                            pass

                    latency_ms = int(round((time.perf_counter() - t0) * 1000))
                    lang, english = parse_tagged_translation("".join(raw_parts))
                    self._status = "connected"
                    return TranslationResult(source_lang=lang, english_text=english, latency_ms=latency_ms)

                except Exception as exc:
                    logger.warning("GPT Realtime priority turn error (attempt %d): %s", attempt + 1, exc)
                    if self._ws is not None:
                        try:
                            await self._ws.close()
                        except Exception:
                            pass
                        self._ws = None
                    self._status = "degraded"
                    if attempt == 1:
                        # Fallback to REST audio model if Realtime WS dropped twice
                        return await self.translate_background(pcm16, sample_rate=sample_rate, speaker_hint=speaker_hint)

        return TranslationResult(source_lang="none", english_text="", latency_ms=0)

    async def translate_background(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16_000,
        speaker_hint: str = "",
    ) -> TranslationResult:
        if not self._api_key or self._http is None:
            return TranslationResult(source_lang="none", english_text="", latency_ms=0)

        # Normalize quiet iPhone PCM16 before encoding WAV so gpt-audio-mini hears clearly
        usable = len(pcm16) - (len(pcm16) % 2)
        if usable == 0:
            return TranslationResult(source_lang="none", english_text="", latency_ms=0)
        x = np.frombuffer(pcm16[:usable], dtype="<i2").astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(x * x) + 1e-10))
        if rms > 1e-4:
            x = np.clip(x * min(14.0, 0.12 / rms), -0.95, 0.95)
        norm_pcm = np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2").tobytes()
        wav_b64 = base64.b64encode(pcm16_to_wav_bytes(norm_pcm, sample_rate=sample_rate)).decode("ascii")

        t0 = time.perf_counter()
        try:
            resp = await self._http.post(
                "/v1/chat/completions",
                json={
                    "model": self._background_model,
                    "modalities": ["text"],
                    "messages": [
                        {"role": "system", "content": TRANSLATION_INSTRUCTIONS},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_audio",
                                    "input_audio": {"data": wav_b64, "format": "wav"},
                                }
                            ],
                        },
                    ],
                    "max_tokens": 180,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            latency_ms = int(round((time.perf_counter() - t0) * 1000))
            lang, english = parse_tagged_translation(text)
            return TranslationResult(source_lang=lang, english_text=english, latency_ms=latency_ms)
        except Exception as exc:
            logger.warning("Background translation failed (%s): %s", self._background_model, exc)
            return TranslationResult(source_lang="none", english_text="", latency_ms=int((time.perf_counter() - t0) * 1000))


class MockTranslator:
    """Fast deterministic translator for unit tests and offline demos."""

    def __init__(self) -> None:
        self._counter = 0

    @property
    def status(self) -> str:
        return "connected"

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def translate_priority(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16_000,
        speaker_hint: str = "",
        on_delta: DeltaCallback | None = None,
    ) -> TranslationResult:
        self._counter += 1
        dur_s = (len(pcm16) // 2) / max(1, sample_rate)
        partial = f"[offline mock] {speaker_hint or 'Speaker'} speaking..."
        if on_delta is not None:
            await on_delta(partial, "yue")
        final = f"[offline mock #{self._counter}] Translated {dur_s:.1f}s segment for {speaker_hint or 'Speaker'}."
        return TranslationResult(source_lang="yue", english_text=final, latency_ms=120)

    async def translate_background(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16_000,
        speaker_hint: str = "",
    ) -> TranslationResult:
        self._counter += 1
        dur_s = (len(pcm16) // 2) / max(1, sample_rate)
        return TranslationResult(
            source_lang="zh",
            english_text=f"[offline bg #{self._counter}] Background {dur_s:.1f}s from {speaker_hint or 'Speaker'}.",
            latency_ms=180,
        )
