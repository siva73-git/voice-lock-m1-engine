from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import numpy as np
import websockets
from scipy.signal import resample_poly
from voiceprint_registry import pcm16_to_wav_bytes

from .translator import LIVE_TRANSLATION_INSTRUCTIONS, _trim_voiced_pcm24, map_elevenlabs_lang

logger = logging.getLogger("voice_lock_m1_engine.realtime_stream")


@dataclass(slots=True)
class StreamCaptionEvent:
    english_text: str
    source_text: str | None
    source_lang: str
    is_final: bool
    latency_ms: int
    provider: str
    model: str
    wav_bytes: bytes | None = None


CaptionCallback = Callable[[StreamCaptionEvent], Awaitable[None]]


def resample_frame_16k_to_24k(pcm16: bytes, sample_rate: int = 16_000, gain_target_rms: float = 0.08) -> bytes:
    """Fast per-frame 16 kHz -> 24 kHz PCM16 conversion with smooth, clipping-safe AGC for iPhone audio."""
    usable = len(pcm16) - (len(pcm16) % 2)
    if usable < 2:
        return b""
    x = np.frombuffer(pcm16[:usable], dtype="<i2").astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(x * x) + 1e-10))
    # Only boost speech-level frames (avoid amplifying pure room floor hiss)
    if rms > 0.0025:
        gain = min(10.0, max(1.0, gain_target_rms / rms))
        x = np.clip(x * gain, -0.92, 0.92)
    if sample_rate == 16_000:
        x24 = resample_poly(x, 3, 2)
    elif sample_rate == 24_000:
        x24 = x
    else:
        from math import gcd

        g = gcd(sample_rate, 24_000)
        x24 = resample_poly(x, 24_000 // g, sample_rate // g)
    return np.clip(np.round(x24 * 32767.0), -32768, 32767).astype("<i2").tobytes()


class BaseContinuousStream:
    """
    Persistent full-duplex audio stream that feeds live 200-250 ms frames directly to
    OpenAI (`gpt-live-1.1` or `gpt-realtime-translate`) without waiting for sentence-end VAD.
    """

    provider_name: str = "openai"
    model_name: str = ""

    def __init__(
        self,
        *,
        api_key: str,
        on_caption: CaptionCallback,
        on_status_change: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self._api_key = api_key
        self._on_caption = on_caption
        self._on_status_change = on_status_change
        self._ws: websockets.ClientConnection | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._flush_task: asyncio.Task[None] | None = None
        self._keepalive_task: asyncio.Task[None] | None = None
        self._send_lock = asyncio.Lock()
        self._status = "offline" if not api_key else "connecting"
        self._closed = False
        self._muted = False
        self._pending_pcm24: bytearray = bytearray()
        self._max_pending_bytes = 24_000 * 2 * 2  # ~2s @ 24 kHz during reconnect
        self._last_push_at: float | None = None

        # Live utterance accumulator
        self._out_buf: list[str] = []
        self._in_buf: list[str] = []
        self._audio_chunks: list[bytes] = []
        self._last_speech_frame_at: float | None = None
        self._first_speech_frame_at: float | None = None
        self._last_delta_at: float | None = None
        self._frames_sent: int = 0
        self._events_seen: dict[str, int] = {}

    @property
    def status(self) -> str:
        return self._status

    async def _set_status(self, new_status: str) -> None:
        if new_status != self._status:
            self._status = new_status
            if self._on_status_change is not None:
                try:
                    await self._on_status_change(new_status)
                except Exception:
                    pass

    async def _connect_ws(self) -> websockets.ClientConnection:
        raise NotImplementedError

    def _append_event_payload(self, b64_audio: str) -> dict:
        raise NotImplementedError

    async def start(self) -> None:
        if not self._api_key:
            await self._set_status("offline")
            return
        self._closed = False
        try:
            self._ws = await self._connect_ws()
            await self._set_status("connected")
        except Exception as exc:
            logger.warning("Continuous stream initial connect failed (%s): %s", self.model_name, exc)
            await self._set_status("degraded")
        self._recv_task = asyncio.create_task(self._recv_loop(), name=f"stream-recv-{self.model_name}")
        self._flush_task = asyncio.create_task(self._pause_flush_loop(), name=f"stream-flush-{self.model_name}")
        self._keepalive_task = asyncio.create_task(self._keepalive_loop(), name=f"stream-keepalive-{self.model_name}")
        logger.info("Continuous real-time stream ready (provider=%s, model=%s)", self.provider_name, self.model_name)

    async def close(self) -> None:
        self._closed = True
        for t in (self._flush_task, self._recv_task, self._keepalive_task):
            if t is not None:
                t.cancel()
        for t in (self._flush_task, self._recv_task, self._keepalive_task):
            if t is not None:
                try:
                    await t
                except BaseException:
                    pass
        self._flush_task = None
        self._recv_task = None
        self._keepalive_task = None
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "session.close"}))
            except Exception:
                pass
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        self._status = "offline"

    async def set_muted(self, muted: bool) -> None:
        self._muted = muted

    async def reset_buffers(self) -> None:
        self._out_buf.clear()
        self._in_buf.clear()
        self._audio_chunks.clear()
        self._first_speech_frame_at = None
        self._last_speech_frame_at = None
        self._last_delta_at = None

    async def push_pcm16(self, pcm16: bytes, sample_rate: int = 16_000, *, is_speech: bool = True) -> None:
        if self._closed or not self._api_key or self._muted:
            return
        pcm24 = resample_frame_16k_to_24k(pcm16, sample_rate=sample_rate)
        if not pcm24:
            return
        now = time.monotonic()
        self._last_push_at = now
        if is_speech:
            if self._first_speech_frame_at is None:
                self._first_speech_frame_at = now
            self._last_speech_frame_at = now

        async with self._send_lock:
            ws = self._ws
            if ws is None or ws.close_code is not None:
                # Buffer briefly while reconnecting so captions don't hard-drop
                self._pending_pcm24.extend(pcm24)
                if len(self._pending_pcm24) > self._max_pending_bytes:
                    overflow = len(self._pending_pcm24) - self._max_pending_bytes
                    del self._pending_pcm24[:overflow]
                return
            try:
                if self._pending_pcm24:
                    pending = bytes(self._pending_pcm24)
                    self._pending_pcm24.clear()
                    # Pace reconnect flush near realtime — GPT-Live rate-limits bursts >~5s
                    for off in range(0, len(pending), 9600):
                        await ws.send(
                            json.dumps(self._append_event_payload(base64.b64encode(pending[off : off + 9600]).decode("ascii")))
                        )
                        self._frames_sent += 1
                        if off + 9600 < len(pending):
                            await asyncio.sleep(0.18)
                await ws.send(json.dumps(self._append_event_payload(base64.b64encode(pcm24).decode("ascii"))))
                self._frames_sent += 1
            except Exception as exc:
                logger.debug("Continuous stream send error (%s): %s", self.model_name, exc)
                self._ws = None
                self._pending_pcm24.extend(pcm24)

    async def _keepalive_loop(self) -> None:
        """Send silence when the iPhone pauses so Live doesn't idle-close (~30s)."""
        silence_200ms = b"\x00" * 9600  # 200ms @ 24 kHz PCM16
        while not self._closed:
            await asyncio.sleep(0.2)
            if self._muted or self._ws is None:
                continue
            last = self._last_push_at
            if last is not None and (time.monotonic() - last) < 0.35:
                continue
            async with self._send_lock:
                ws = self._ws
                if ws is None or ws.close_code is not None:
                    continue
                try:
                    await ws.send(
                        json.dumps(self._append_event_payload(base64.b64encode(silence_200ms).decode("ascii")))
                    )
                    self._last_push_at = time.monotonic()
                except Exception:
                    self._ws = None

    def _current_latency_ms(self) -> int:
        now = time.monotonic()
        ref = self._last_speech_frame_at or self._first_speech_frame_at
        if ref is None:
            return 0
        return max(50, int(round((now - ref) * 1000)))

    async def _finalize_current_utterance(self) -> None:
        text = "".join(self._out_buf).strip() or "".join(self._in_buf).strip()
        if not text:
            self._out_buf.clear()
            self._in_buf.clear()
            self._audio_chunks.clear()
            self._last_delta_at = None
            return
        src = "".join(self._in_buf).strip() or None
        lang = map_elevenlabs_lang("", src) if src else "en"
        wav_bytes: bytes | None = None
        if self._audio_chunks:
            voiced = _trim_voiced_pcm24(self._audio_chunks)
            if voiced:
                wav_bytes = pcm16_to_wav_bytes(voiced, sample_rate=24_000)
        lat = self._current_latency_ms()

        self._out_buf.clear()
        self._in_buf.clear()
        self._audio_chunks.clear()
        self._first_speech_frame_at = None
        self._last_delta_at = None

        await self._on_caption(
            StreamCaptionEvent(
                english_text=text,
                source_text=src,
                source_lang=lang,
                is_final=True,
                latency_ms=lat,
                provider=self.provider_name,
                model=self.model_name,
                wav_bytes=wav_bytes,
            )
        )

    async def _pause_flush_loop(self) -> None:
        """Finalize streaming caption cleanly after a short pause in output deltas."""
        while not self._closed:
            await asyncio.sleep(0.15)
            if self._out_buf and self._last_delta_at is not None:
                if (time.monotonic() - self._last_delta_at) >= 0.65:
                    try:
                        await self._finalize_current_utterance()
                    except Exception as exc:
                        logger.warning("Pause flush error (%s): %s", self.model_name, exc)

    async def _recv_loop(self) -> None:
        backoff = 0.5
        while not self._closed:
            ws = self._ws
            if ws is None or ws.close_code is not None:
                try:
                    await self._set_status("reconnecting")
                    self._ws = await self._connect_ws()
                    await self._set_status("connected")
                    backoff = 0.5
                    ws = self._ws
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Continuous stream reconnect failed (%s): %s", self.model_name, exc)
                    await self._set_status("degraded")
                    await asyncio.sleep(min(5.0, backoff))
                    backoff *= 1.5
                    continue

            try:
                raw_msg = await ws.recv()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not self._closed:
                    logger.warning("Continuous stream socket dropped (%s): %s", self.model_name, exc)
                self._ws = None
                continue

            try:
                msg = json.loads(raw_msg)
            except Exception:
                continue

            et = msg.get("type", "")
            self._events_seen[et] = self._events_seen.get(et, 0) + 1
            if et == "error":
                err = msg.get("error") or {}
                code = err.get("code")
                if code == "input_audio_rate_limit_exceeded":
                    logger.debug("Continuous stream rate-limit drop (%s) — skipping excess audio", self.model_name)
                else:
                    logger.warning("Continuous stream error (%s): %s", self.model_name, err)
            elif et == "session.closed":
                logger.info(
                    "Continuous stream session.closed (%s) — reconnecting (sent=%d events=%s)",
                    self.model_name,
                    self._frames_sent,
                    dict(list(self._events_seen.items())[:8]),
                )
                try:
                    await ws.close()
                except Exception:
                    pass
                self._ws = None
                continue
            elif et == "session.input_transcript.delta":
                delta = msg.get("delta") or ""
                if delta:
                    self._in_buf.append(delta)
                    # If Live hears English but stays silent on output, still surface captions
                    # from the input transcript so the UI is never blank.
                    if not self._out_buf:
                        text_so_far = "".join(self._in_buf).strip()
                        if text_so_far:
                            self._last_delta_at = time.monotonic()
                            await self._on_caption(
                                StreamCaptionEvent(
                                    english_text=text_so_far,
                                    source_text=text_so_far,
                                    source_lang=map_elevenlabs_lang("", text_so_far),
                                    is_final=False,
                                    latency_ms=self._current_latency_ms(),
                                    provider=self.provider_name,
                                    model=self.model_name,
                                )
                            )
            elif et == "session.output_transcript.delta":
                delta = msg.get("delta") or ""
                if not delta:
                    continue
                self._out_buf.append(delta)
                self._last_delta_at = time.monotonic()
                text_so_far = "".join(self._out_buf).strip()
                src_so_far = "".join(self._in_buf).strip() or None
                lang = map_elevenlabs_lang("", src_so_far) if src_so_far else "yue"

                # Emit live partial immediately on every word/token delta!
                await self._on_caption(
                    StreamCaptionEvent(
                        english_text=text_so_far,
                        source_text=src_so_far,
                        source_lang=lang,
                        is_final=False,
                        latency_ms=self._current_latency_ms(),
                        provider=self.provider_name,
                        model=self.model_name,
                    )
                )

                # Sentence boundary punctuation -> finalize cleanly right away!
                stripped = delta.rstrip()
                if stripped and stripped[-1] in ".?!。" and len(text_so_far) >= 6:
                    await self._finalize_current_utterance()
            elif et in ("session.output_audio.delta", "response.output_audio.delta"):
                b64_audio = msg.get("delta") or ""
                if b64_audio:
                    raw_pcm = base64.b64decode(b64_audio)
                    # Keep bounded buffer (~8s max @ 24kHz PCM16)
                    self._audio_chunks.append(raw_pcm)
                    if len(self._audio_chunks) > 80:
                        self._audio_chunks.pop(0)


class ContinuousGPTLiveStream(BaseContinuousStream):
    """Persistent full-duplex OpenAI GPT-Live-1.1 (`/v1/live/sessions`) stream."""

    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-live-1.1",
        voice: str = "marin",
        on_caption: CaptionCallback,
        on_status_change: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__(api_key=api_key, on_caption=on_caption, on_status_change=on_status_change)
        self.model_name = model
        self._voice = voice

    async def _connect_ws(self) -> websockets.ClientConnection:
        ws = await websockets.connect(
            "wss://api.openai.com/v1/live/sessions",
            additional_headers={"Authorization": f"Bearer {self._api_key}"},
            max_size=16 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=20,
        )
        await ws.send(
            json.dumps(
                {
                    "type": "session.start",
                    "event_id": f"evt_live_start_{int(time.time() * 1000)}",
                    "session": {
                        "model": self.model_name,
                        "instructions": LIVE_TRANSLATION_INSTRUCTIONS,
                        "audio": {
                            "format": {"type": "audio/pcm", "rate": 24000},
                            "output": {"voice": self._voice},
                        },
                    },
                }
            )
        )
        started = json.loads(await asyncio.wait_for(ws.recv(), timeout=12.0))
        if started.get("type") != "session.started":
            await ws.close()
            raise RuntimeError(f"Unexpected GPT-Live start response: {started}")
        return ws

    def _append_event_payload(self, b64_audio: str) -> dict:
        return {"type": "session.input_audio.append", "audio": b64_audio}

    async def set_muted(self, muted: bool) -> None:
        if muted == self._muted:
            return
        self._muted = muted
        ws = self._ws
        if ws is not None and ws.close_code is None:
            try:
                await ws.send(json.dumps({"type": "session.input_audio.mute" if muted else "session.input_audio.unmute"}))
            except Exception:
                pass


class ContinuousRealtimeTranslateStream(BaseContinuousStream):
    """Persistent OpenAI `gpt-realtime-translate` (`/v1/realtime/translations`) simultaneous interpreter."""

    provider_name = "realtime_translate"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-realtime-translate",
        target_language: str = "en",
        on_caption: CaptionCallback,
        on_status_change: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__(api_key=api_key, on_caption=on_caption, on_status_change=on_status_change)
        self.model_name = model
        self._target_language = target_language

    async def _connect_ws(self) -> websockets.ClientConnection:
        ws = await websockets.connect(
            f"wss://api.openai.com/v1/realtime/translations?model={self.model_name}",
            additional_headers={"Authorization": f"Bearer {self._api_key}"},
            max_size=16 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=20,
        )
        _ = json.loads(await asyncio.wait_for(ws.recv(), timeout=12.0))
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"audio": {"output": {"language": self._target_language}}},
                }
            )
        )
        updated = json.loads(await asyncio.wait_for(ws.recv(), timeout=12.0))
        if updated.get("type") == "error":
            await ws.close()
            raise RuntimeError(f"gpt-realtime-translate session.update error: {updated}")
        return ws

    def _append_event_payload(self, b64_audio: str) -> dict:
        return {"type": "session.input_audio_buffer.append", "audio": b64_audio}
