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

TEXT_TRANSLATION_SYSTEM_PROMPT = (
    "You translate short Cantonese (yue), Mandarin (zh), and English (en) code-switching ASR transcripts "
    "into natural, idiomatic English. "
    "Respond ONLY with a valid JSON object: {\"lang\": \"yue|zh|en|mixed\", \"english\": \"...\"}. "
    "Rules:\n"
    "- The \"english\" value MUST be 100% natural English text with NO Chinese characters, NO angle brackets, NO quotes, and NO explanations.\n"
    "- Never repeat or echo the Chinese source text.\n"
    "- Even if the ASR transcript is fragmentary or slightly noisy, produce the closest natural English translation.\n"
    "- Use lang=\"yue\" for Cantonese, \"zh\" for Mandarin, \"en\" for English, or \"mixed\" for Chinese+English code-switching.\n"
    "- Example input: \"長大了，一定要好好地做一個科學家\" -> {\"lang\": \"zh\", \"english\": \"When I grow up, I definitely want to become a great scientist.\"}"
)

_LANG_PREFIX_RE = re.compile(r"^\s*\[?(yue|zh|en|mixed|none)\]?\s*[:\-]?\s*(.*)$", re.IGNORECASE | re.DOTALL)
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_LATIN_RE = re.compile(r"[A-Za-z]{2,}")


@dataclass(slots=True)
class TranslationResult:
    source_lang: str
    english_text: str
    latency_ms: int
    source_text: str | None = None
    tts_audio_bytes: bytes | None = None
    tts_media_type: str = "audio/mpeg"
    provider: str = "openai"
    model: str = ""


def parse_tagged_translation(raw_text: str) -> tuple[str, str]:
    """Parse `[LANG] English text` (or `LANG English text`) into `(source_lang, clean_english)`."""
    cleaned = raw_text.strip()
    if not cleaned:
        return "en", ""
    m = _LANG_PREFIX_RE.match(cleaned)
    if m:
        lang = m.group(1).lower()
        body = m.group(2).strip()
        if len(body) >= 2 and body.startswith("<") and body.endswith(">"):
            body = body[1:-1].strip()
        if lang == "none":
            return "none", ""
        return lang, body
    if len(cleaned) >= 2 and cleaned.startswith("<") and cleaned.endswith(">"):
        cleaned = cleaned[1:-1].strip()
    return "en", cleaned


def normalize_pcm16(pcm16: bytes, target_rms: float = 0.12) -> bytes:
    """Boost quiet iPhone `.measurement` PCM16 (-35 dBFS) gently without clipping."""
    usable = len(pcm16) - (len(pcm16) % 2)
    if usable == 0:
        return b""
    x = np.frombuffer(pcm16[:usable], dtype="<i2").astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(x * x) + 1e-10))
    if rms > 1e-4:
        gain = min(14.0, target_rms / rms)
        x = np.clip(x * gain, -0.95, 0.95)
    return np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2").tobytes()


def pcm16_16k_to_24k_normalized(pcm16: bytes, sample_rate: int = 16_000) -> bytes:
    """Convert 16 kHz mono PCM16 to 24 kHz mono PCM16 (OpenAI Realtime native rate)."""
    norm = normalize_pcm16(pcm16)
    if not norm:
        return b""
    x = np.frombuffer(norm, dtype="<i2").astype(np.float32) / 32768.0
    if sample_rate == 16_000:
        x24 = resample_poly(x, 3, 2)
    elif sample_rate == 24_000:
        x24 = x
    else:
        from math import gcd

        g = gcd(sample_rate, 24_000)
        x24 = resample_poly(x, 24_000 // g, sample_rate // g)
    return np.clip(np.round(x24 * 32767.0), -32768, 32767).astype("<i2").tobytes()


def map_elevenlabs_lang(lang_code: str, text: str) -> str:
    code = (lang_code or "").lower().strip()
    has_cjk = bool(_CJK_RE.search(text))
    has_latin = bool(_LATIN_RE.search(text))
    if has_cjk and has_latin:
        return "mixed"
    if code in ("yue", "zh-hk", "cantonese"):
        return "yue"
    if has_cjk:
        # Detect unmistakable Cantonese characters (嘅, 唔, 係, 佢, 啲, 咗, 喺, 嚟, 冇, 咁, 嗰, 嘢, 畀)
        if any(ch in text for ch in "嘅唔係佢啲咗喺嚟冇咁嗰嘢畀"):
            return "yue"
        return "zh"
    if code in ("eng", "en"):
        return "en"
    return "en"


class ElevenLabsTTSClient:
    """Optional low-latency spoken English TTS via ElevenLabs (`eleven_flash_v2_5`)."""

    def __init__(
        self,
        *,
        api_key: str,
        voice_id: str = "21m00Tcm4TlvDq8ikWAM",
        model_id: str = "eleven_flash_v2_5",
    ) -> None:
        self._api_key = api_key
        self._voice_id = voice_id
        self._model_id = model_id
        self._http: httpx.AsyncClient | None = None

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    async def start(self) -> None:
        if self._api_key and self._http is None:
            self._http = httpx.AsyncClient(
                base_url="https://api.elevenlabs.io",
                headers={"xi-api-key": self._api_key},
                timeout=20.0,
            )

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def synthesize(self, english_text: str) -> bytes | None:
        if not self._api_key or not english_text.strip():
            return None
        if self._http is None:
            await self.start()
        assert self._http is not None
        try:
            resp = await self._http.post(
                f"/v1/text-to-speech/{self._voice_id}",
                params={"output_format": "mp3_44100_128"},
                headers={"Accept": "audio/mpeg"},
                json={
                    "text": english_text.strip(),
                    "model_id": self._model_id,
                },
            )
            resp.raise_for_status()
            return resp.content if len(resp.content) > 256 else None
        except Exception as exc:
            logger.warning("ElevenLabs TTS synthesis failed: %s", exc)
            return None


class TranslatorBackend(Protocol):
    provider_name: str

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


LIVE_TRANSLATION_INSTRUCTIONS = (
    "You are a simultaneous interpreter for Cantonese (yue), Mandarin (zh), and mixed Chinese-English speech. "
    "Translate into natural spoken English IN REAL TIME as the speaker talks — do not wait for the end of a sentence. "
    "Speak ONLY the English translation. If the speaker is already speaking English, repeat their cleaned English words. "
    "If there is only silence, music, or unintelligible noise, stay silent. "
    "Never respond conversationally, never answer questions, never speak Chinese, never add commentary."
)


def _trim_voiced_pcm24(pcm_chunks: list[bytes], rms_threshold: float = 0.005) -> bytes:
    """Trim leading and trailing silence from 24 kHz PCM16 output audio deltas."""
    if not pcm_chunks:
        return b""
    first_voiced: int | None = None
    last_voiced: int | None = None
    for idx, chunk in enumerate(pcm_chunks):
        usable = len(chunk) - (len(chunk) % 2)
        if usable < 2:
            continue
        samples = np.frombuffer(chunk[:usable], dtype="<i2").astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples)))
        if rms >= rms_threshold:
            if first_voiced is None:
                first_voiced = idx
            last_voiced = idx
    if first_voiced is None or last_voiced is None:
        return b""
    start = max(0, first_voiced - 1)
    end = min(len(pcm_chunks), last_voiced + 2)
    return b"".join(pcm_chunks[start:end])


class GPTLiveTranslator:
    """
    OpenAI GPT-Live-1.1 (`wss://api.openai.com/v1/live/sessions`) simultaneous speech-to-speech translator.

    Features:
      - Pre-warms standby Live sessions in the background (zero connection handshake latency on utterances).
      - Native full-duplex Cantonese / Mandarin / English speech-to-English translation AND spoken English
        audio (`marin` voice, 24 kHz WAV) in a single round-trip — zero separate STT or TTS API hops.
      - Streams live `session.output_transcript.delta` captions + captures `session.input_transcript.delta`
        (`source_text`) and native spoken English audio (`tts_audio_bytes`, `audio/wav`).
    """

    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-live-1.1",
        voice: str = "marin",
        on_status_change: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self._api_key = api_key
        self.model_name = model
        self._voice = voice
        self._on_status_change = on_status_change
        self._status = "offline" if not api_key else "connecting"
        self._standby_pool: asyncio.Queue[websockets.ClientConnection] = asyncio.Queue(maxsize=3)
        self._warmup_tasks: set[asyncio.Task[None]] = set()
        self._closed = False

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

    async def _open_live_session(self) -> websockets.ClientConnection:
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
                    "event_id": f"evt_start_{int(time.time() * 1000)}",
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
        await self._set_status("connected")
        return ws

    def _schedule_prewarm(self, count: int = 1) -> None:
        if self._closed or not self._api_key:
            return
        for _ in range(count):
            if self._standby_pool.qsize() + len(self._warmup_tasks) >= 2:
                break
            task = asyncio.create_task(self._prewarm_one())
            self._warmup_tasks.add(task)
            task.add_done_callback(self._warmup_tasks.discard)

    async def _prewarm_one(self) -> None:
        if self._closed or not self._api_key:
            return
        try:
            ws = await self._open_live_session()
            if self._closed or self._standby_pool.full():
                await ws.close()
                return
            self._standby_pool.put_nowait(ws)
        except Exception as exc:
            logger.warning("GPT-Live standby prewarm failed (%s): %s", self.model_name, exc)
            await self._set_status("degraded")

    async def _acquire_session(self) -> websockets.ClientConnection:
        ws: websockets.ClientConnection | None = None
        while not self._standby_pool.empty():
            cand = self._standby_pool.get_nowait()
            if cand.close_code is None:
                ws = cand
                break
        if ws is None:
            ws = await self._open_live_session()
        self._schedule_prewarm(1)
        return ws

    async def start(self) -> None:
        if not self._api_key:
            await self._set_status("offline")
            return
        self._closed = False
        await self._prewarm_one()
        self._schedule_prewarm(1)
        logger.info("OpenAI GPT-Live translator ready (model=%s, voice=%s)", self.model_name, self._voice)

    async def close(self) -> None:
        self._closed = True
        for task in list(self._warmup_tasks):
            task.cancel()
        if self._warmup_tasks:
            await asyncio.gather(*self._warmup_tasks, return_exceptions=True)
        self._warmup_tasks.clear()
        while not self._standby_pool.empty():
            ws = self._standby_pool.get_nowait()
            try:
                await ws.send(json.dumps({"type": "session.close"}))
            except Exception:
                pass
            try:
                await ws.close()
            except Exception:
                pass
        self._status = "offline"

    async def _translate_utterance(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16_000,
        on_delta: DeltaCallback | None = None,
        capture_audio: bool = True,
    ) -> TranslationResult:
        if not self._api_key:
            return TranslationResult(source_lang="none", english_text="", latency_ms=0, provider="openai", model=self.model_name)

        pcm24 = pcm16_16k_to_24k_normalized(pcm16, sample_rate=sample_rate)
        if not pcm24:
            return TranslationResult(source_lang="none", english_text="", latency_ms=0, provider="openai", model=self.model_name)

        t0 = time.perf_counter()
        ws: websockets.ClientConnection | None = None
        try:
            ws = await self._acquire_session()

            in_tx: list[str] = []
            out_tx: list[str] = []
            audio_chunks: list[bytes] = []
            last_activity_at: float | None = None
            send_done_at: float | None = None

            async def _sender() -> None:
                nonlocal send_done_at
                # GPT-Live accepts bursts up to 5.0s, then max 1.2x real-time.
                # Append 0.8s trailing silence directly to the burst whenever total <= 4.6s
                # so short utterances trigger immediate translation with ZERO artificial sleep!
                chunk = 9600  # 200 ms @ 24 kHz PCM16
                burst_limit = int(24_000 * 2 * 4.6)
                stream_pcm = pcm24 + (b"\x00" * int(24_000 * 2 * 0.8))
                sent = 0
                for off in range(0, len(stream_pcm), chunk):
                    piece = stream_pcm[off : off + chunk]
                    await ws.send(
                        json.dumps(
                            {
                                "type": "session.input_audio.append",
                                "audio": base64.b64encode(piece).decode("ascii"),
                            }
                        )
                    )
                    sent += len(piece)
                    if sent >= burst_limit:
                        await asyncio.sleep(0.175)
                send_done_at = time.monotonic()

            send_task = asyncio.create_task(_sender())
            closed_sent = False
            max_wait_s = max(7.5, (len(pcm24) / (24_000 * 2)) + 5.0)

            while True:
                now = time.monotonic()
                elapsed = time.perf_counter() - t0
                if send_done_at is not None and not closed_sent:
                    quiet_since_output = (now - last_activity_at) if last_activity_at is not None else 0.0
                    since_send_done = now - send_done_at
                    if (last_activity_at is not None and quiet_since_output >= 0.55) or (
                        last_activity_at is None and since_send_done >= 2.2
                    ):
                        closed_sent = True
                        await ws.send(json.dumps({"type": "session.close"}))
                if elapsed > max_wait_s:
                    if not closed_sent:
                        closed_sent = True
                        try:
                            await ws.send(json.dumps({"type": "session.close"}))
                        except Exception:
                            pass
                    break

                try:
                    raw_msg = await asyncio.wait_for(ws.recv(), timeout=0.25)
                except asyncio.TimeoutError:
                    continue
                except websockets.ConnectionClosed:
                    break

                msg = json.loads(raw_msg)
                et = msg.get("type", "")
                if et == "error":
                    logger.warning("GPT-Live error (%s): %s", self.model_name, msg.get("error"))
                    if (msg.get("error") or {}).get("code") != "input_audio_rate_limit_exceeded":
                        break
                elif et == "session.input_transcript.delta":
                    delta = msg.get("delta") or ""
                    if delta:
                        in_tx.append(delta)
                elif et == "session.output_transcript.delta":
                    delta = msg.get("delta") or ""
                    if delta:
                        out_tx.append(delta)
                        last_activity_at = time.monotonic()
                        if on_delta is not None:
                            src_so_far = "".join(in_tx).strip()
                            lang_guess = map_elevenlabs_lang("", src_so_far) if src_so_far else "en"
                            await on_delta("".join(out_tx).strip(), lang_guess)
                elif et == "session.output_audio.delta":
                    b64_audio = msg.get("delta") or ""
                    if b64_audio:
                        raw_pcm = base64.b64decode(b64_audio)
                        if capture_audio:
                            audio_chunks.append(raw_pcm)
                        if len(raw_pcm) >= 2:
                            s = np.frombuffer(raw_pcm[: len(raw_pcm) - (len(raw_pcm) % 2)], dtype="<i2").astype(np.float32) / 32768.0
                            if float(np.sqrt(np.mean(s * s))) >= 0.005:
                                last_activity_at = time.monotonic()
                elif et == "session.closed":
                    break

            if not send_task.done():
                send_task.cancel()
                try:
                    await send_task
                except BaseException:
                    pass

            latency_ms = int(round((time.perf_counter() - t0) * 1000))
            source_text = "".join(in_tx).strip()
            english_text = "".join(out_tx).strip()
            if not english_text:
                return TranslationResult(
                    source_lang="none",
                    english_text="",
                    source_text=source_text or None,
                    latency_ms=latency_ms,
                    provider="openai",
                    model=self.model_name,
                )

            source_lang = map_elevenlabs_lang("", source_text) if source_text else "en"
            tts_wav: bytes | None = None
            if capture_audio and audio_chunks:
                voiced_pcm = _trim_voiced_pcm24(audio_chunks)
                if voiced_pcm:
                    tts_wav = pcm16_to_wav_bytes(voiced_pcm, sample_rate=24_000)

            await self._set_status("connected")
            return TranslationResult(
                source_lang=source_lang,
                english_text=english_text,
                source_text=source_text or None,
                tts_audio_bytes=tts_wav,
                tts_media_type="audio/wav",
                latency_ms=latency_ms,
                provider="openai",
                model=self.model_name,
            )
        except Exception as exc:
            logger.warning("GPT-Live translation failed (%s): %s", self.model_name, exc)
            await self._set_status("degraded")
            return TranslationResult(
                source_lang="none",
                english_text="",
                latency_ms=int((time.perf_counter() - t0) * 1000),
                provider="openai",
                model=self.model_name,
            )
        finally:
            if ws is not None:
                try:
                    await ws.close()
                except Exception:
                    pass

    async def translate_priority(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16_000,
        speaker_hint: str = "",
        on_delta: DeltaCallback | None = None,
    ) -> TranslationResult:
        return await self._translate_utterance(
            pcm16, sample_rate=sample_rate, on_delta=on_delta, capture_audio=True
        )

    async def translate_background(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16_000,
        speaker_hint: str = "",
    ) -> TranslationResult:
        return await self._translate_utterance(
            pcm16, sample_rate=sample_rate, on_delta=None, capture_audio=False
        )


class OpenAIRealtimeTranslator:
    """
    Dual-lane OpenAI speech translator:
    - Priority lane: warm persistent WebSocket to `wss://api.openai.com/v1/realtime?model=gpt-realtime`
    - Background lane: stateless `POST /v1/chat/completions` (`gpt-audio-mini`)
    """

    provider_name = "openai"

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
        self.model_name = realtime_model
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
        asyncio.create_task(self._warm_connect(), name="openai-realtime-warmup")

    async def _warm_connect(self) -> None:
        try:
            async with self._ws_lock:
                await self._ensure_ws()
        except Exception as exc:
            logger.warning("Initial GPT Realtime connect failed (will retry on demand): %s", exc)
            await self._set_status("degraded")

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

        await self._set_status("connecting")
        url = f"wss://api.openai.com/v1/realtime?model={self._realtime_model}"
        ws = await websockets.connect(
            url,
            additional_headers={"Authorization": f"Bearer {self._api_key}"},
            ping_interval=20,
            ping_timeout=20,
            max_size=16 * 1024 * 1024,
        )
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
            return TranslationResult(source_lang="none", english_text="", latency_ms=0, provider="openai")

        pcm24 = pcm16_16k_to_24k_normalized(pcm16, sample_rate=sample_rate)
        if not pcm24:
            return TranslationResult(source_lang="none", english_text="", latency_ms=0, provider="openai")

        t0 = time.perf_counter()
        async with self._ws_lock:
            for attempt in range(2):
                try:
                    ws = await self._ensure_ws()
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
                        if mtype in ("conversation.item.created", "conversation.item.added"):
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

                    for item_id in created_item_ids:
                        try:
                            await ws.send(json.dumps({"type": "conversation.item.delete", "item_id": item_id}))
                        except Exception:
                            pass

                    latency_ms = int(round((time.perf_counter() - t0) * 1000))
                    lang, english = parse_tagged_translation("".join(raw_parts))
                    await self._set_status("connected")
                    return TranslationResult(
                        source_lang=lang,
                        english_text=english,
                        latency_ms=latency_ms,
                        provider="openai",
                    )

                except Exception as exc:
                    logger.warning("GPT Realtime priority turn error (attempt %d): %s", attempt + 1, exc)
                    if self._ws is not None:
                        try:
                            await self._ws.close()
                        except Exception:
                            pass
                        self._ws = None
                    await self._set_status("degraded")
                    if attempt == 1:
                        return await self.translate_background(pcm16, sample_rate=sample_rate, speaker_hint=speaker_hint)

        return TranslationResult(source_lang="none", english_text="", latency_ms=0, provider="openai")

    async def translate_background(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16_000,
        speaker_hint: str = "",
    ) -> TranslationResult:
        if not self._api_key or self._http is None:
            return TranslationResult(source_lang="none", english_text="", latency_ms=0, provider="openai")

        norm_pcm = normalize_pcm16(pcm16)
        if not norm_pcm:
            return TranslationResult(source_lang="none", english_text="", latency_ms=0, provider="openai")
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
            return TranslationResult(source_lang=lang, english_text=english, latency_ms=latency_ms, provider="openai")
        except Exception as exc:
            logger.warning("Background translation failed (%s): %s", self._background_model, exc)
            return TranslationResult(
                source_lang="none",
                english_text="",
                latency_ms=int((time.perf_counter() - t0) * 1000),
                provider="openai",
            )


class ElevenLabsTranslator:
    """
    ElevenLabs-powered speech transcription + English translation pipeline:
      1. ElevenLabs Scribe (`scribe_v2` / `scribe_v1` via `/v1/speech-to-text`) transcribes
         Cantonese (`yue`), Mandarin (`zh`), and English (`en`) code-switching with high fidelity.
      2. Pure English passes straight through (0 ms extra latency); Cantonese/Mandarin/mixed
         transcripts are translated cleanly into idiomatic English via fast OpenAI text LLM
         (`gpt-4o-mini`, streaming deltas supported).
      3. Optionally pairs with `ElevenLabsTTSClient` (`eleven_flash_v2_5`) for spoken English output.
    """

    provider_name = "elevenlabs"

    def __init__(
        self,
        *,
        elevenlabs_api_key: str,
        openai_api_key: str = "",
        stt_model: str = "scribe_v2",
        text_translate_model: str = "gpt-4o-mini",
        on_status_change: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self._el_key = elevenlabs_api_key
        self._oa_key = openai_api_key
        self._stt_model = stt_model
        self.model_name = stt_model
        self._text_model = text_translate_model
        self._on_status_change = on_status_change
        self._el_http: httpx.AsyncClient | None = None
        self._oa_http: httpx.AsyncClient | None = None
        self._status = "offline" if not elevenlabs_api_key else "connected"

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

    async def start(self) -> None:
        if not self._el_key:
            await self._set_status("offline")
            return
        self._el_http = httpx.AsyncClient(
            base_url="https://api.elevenlabs.io",
            headers={"xi-api-key": self._el_key},
            timeout=25.0,
        )
        if self._oa_key:
            self._oa_http = httpx.AsyncClient(
                base_url="https://api.openai.com",
                headers={"Authorization": f"Bearer {self._oa_key}"},
                timeout=20.0,
            )
        await self._set_status("connected")
        logger.info("ElevenLabs Scribe translator ready (stt=%s, text_llm=%s)", self._stt_model, self._text_model)

    async def close(self) -> None:
        if self._el_http is not None:
            await self._el_http.aclose()
            self._el_http = None
        if self._oa_http is not None:
            await self._oa_http.aclose()
            self._oa_http = None
        self._status = "offline"

    async def _scribe_transcribe(self, pcm16: bytes, sample_rate: int) -> tuple[str, str]:
        if self._el_http is None:
            return "none", ""
        norm_pcm = normalize_pcm16(pcm16)
        if not norm_pcm:
            return "none", ""
        wav_bytes = pcm16_to_wav_bytes(norm_pcm, sample_rate=sample_rate)
        resp = await self._el_http.post(
            "/v1/speech-to-text",
            data={"model_id": self._stt_model},
            files={"file": ("segment.wav", wav_bytes, "audio/wav")},
        )
        resp.raise_for_status()
        data = resp.json()
        raw_text = str(data.get("text") or "").strip()
        if not raw_text:
            return "none", ""
        lang = map_elevenlabs_lang(str(data.get("language_code") or ""), raw_text)
        return lang, raw_text

    async def _translate_text(
        self,
        source_text: str,
        detected_lang: str,
        *,
        on_delta: DeltaCallback | None = None,
    ) -> tuple[str, str]:
        if detected_lang == "en" and not _CJK_RE.search(source_text):
            return "en", source_text
        if self._oa_http is None:
            # No OpenAI text key configured: return raw transcript transparently
            return detected_lang, source_text

        resp = await self._oa_http.post(
            "/v1/chat/completions",
            json={
                "model": self._text_model,
                "temperature": 0.1,
                "max_tokens": 200,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": TEXT_TRANSLATION_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Transcript: {source_text}"},
                ],
            },
        )
        resp.raise_for_status()
        raw = ((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        lang = detected_lang
        english = ""
        try:
            parsed = json.loads(raw)
            cand_lang = str(parsed.get("lang") or "").lower().strip()
            if cand_lang in ("yue", "zh", "en", "mixed"):
                lang = cand_lang
            english = str(parsed.get("english") or "").strip()
        except Exception:
            lang, english = parse_tagged_translation(raw)
        if not lang or lang == "none":
            lang = detected_lang
        if on_delta is not None and english:
            await on_delta(english, lang)
        return lang, english

    async def _run_pipeline(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16_000,
        on_delta: DeltaCallback | None = None,
    ) -> TranslationResult:
        t0 = time.perf_counter()
        try:
            detected_lang, source_text = await self._scribe_transcribe(pcm16, sample_rate)
            if detected_lang == "none" or not source_text:
                return TranslationResult(
                    source_lang="none",
                    english_text="",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    provider="elevenlabs",
                )
            final_lang, english = await self._translate_text(source_text, detected_lang, on_delta=on_delta)
            await self._set_status("connected")
            return TranslationResult(
                source_lang=final_lang,
                english_text=english,
                source_text=source_text,
                latency_ms=int(round((time.perf_counter() - t0) * 1000)),
                provider="elevenlabs",
                model=self._stt_model,
            )
        except Exception as exc:
            logger.warning("ElevenLabs translation pipeline error: %s", exc)
            await self._set_status("degraded")
            return TranslationResult(
                source_lang="none",
                english_text="",
                latency_ms=int((time.perf_counter() - t0) * 1000),
                provider="elevenlabs",
            )

    async def translate_priority(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16_000,
        speaker_hint: str = "",
        on_delta: DeltaCallback | None = None,
    ) -> TranslationResult:
        return await self._run_pipeline(pcm16, sample_rate=sample_rate, on_delta=on_delta)

    async def translate_background(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16_000,
        speaker_hint: str = "",
    ) -> TranslationResult:
        return await self._run_pipeline(pcm16, sample_rate=sample_rate, on_delta=None)


class MockTranslator:
    """Fast deterministic translator for unit tests and offline demos."""

    provider_name = "mock"
    model_name = "mock"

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
        return TranslationResult(source_lang="yue", english_text=final, latency_ms=120, provider="mock")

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
            provider="mock",
        )
