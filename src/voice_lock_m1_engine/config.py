from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

TranslatorProvider = Literal["openai", "realtime_translate", "elevenlabs", "mock"]


@dataclass(slots=True)
class EngineSettings:
    host: str = "0.0.0.0"
    port: int = 8765
    data_dir: Path = Path("./data")
    translator_provider: TranslatorProvider = "openai"

    # OpenAI GPT-Live-1.1 & GPT-Realtime-Translate (continuous simultaneous streaming) + fallbacks
    openai_api_key: str = ""
    live_model: str = "gpt-live-1.1"
    live_voice: str = "marin"
    realtime_translate_model: str = "gpt-realtime-translate"
    realtime_model: str = "gpt-realtime"
    background_model: str = "gpt-audio-mini"
    text_translate_model: str = "gpt-4o-mini"

    # ElevenLabs Scribe STT + Flash v2.5 TTS (v1.5 audio output & translation option)
    elevenlabs_api_key: str = ""
    elevenlabs_stt_model: str = "scribe_v2"
    elevenlabs_tts_model: str = "eleven_flash_v2_5"
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"  # Rachel (clear natural English)
    elevenlabs_tts_enabled: bool = False

    background_delay_s: float = 5.0
    max_locked: int = 2
    offline_mock_translator: bool = False
    translate_during_cold_start: bool = True

    @property
    def voicebook_path(self) -> Path:
        return self.data_dir / "voicebook.json"

    @property
    def recordings_dir(self) -> Path:
        return self.data_dir / "recordings"

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "EngineSettings":
        if env_file is not None:
            load_dotenv(env_file, override=False)
        else:
            load_dotenv(override=False)

        raw_provider = os.environ.get("VOICE_LOCK_TRANSLATOR", "openai").strip().lower()
        provider: TranslatorProvider = (
            raw_provider if raw_provider in ("openai", "realtime_translate", "elevenlabs", "mock") else "openai"
        )
        offline = os.environ.get("VOICE_LOCK_OFFLINE_MOCK", "").lower() in ("1", "true", "yes")
        if offline:
            provider = "mock"

        return cls(
            host=os.environ.get("VOICE_LOCK_HOST", "0.0.0.0"),
            port=int(os.environ.get("VOICE_LOCK_PORT", "8765")),
            data_dir=Path(os.environ.get("VOICE_LOCK_DATA_DIR", "./data")),
            translator_provider=provider,
            openai_api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
            live_model=os.environ.get("VOICE_LOCK_LIVE_MODEL", "gpt-live-1.1").strip() or "gpt-live-1.1",
            live_voice=os.environ.get("VOICE_LOCK_LIVE_VOICE", "marin").strip() or "marin",
            realtime_translate_model=os.environ.get("VOICE_LOCK_RT_TRANSLATE_MODEL", "gpt-realtime-translate").strip()
            or "gpt-realtime-translate",
            realtime_model=os.environ.get("VOICE_LOCK_REALTIME_MODEL", "gpt-realtime"),
            background_model=os.environ.get("VOICE_LOCK_BG_MODEL", "gpt-audio-mini"),
            text_translate_model=os.environ.get("VOICE_LOCK_TEXT_MODEL", "gpt-4o-mini"),
            elevenlabs_api_key=os.environ.get("ELEVENLABS_API_KEY", "").strip(),
            elevenlabs_stt_model=os.environ.get("ELEVENLABS_STT_MODEL", "scribe_v2"),
            elevenlabs_tts_model=os.environ.get("ELEVENLABS_TTS_MODEL", "eleven_flash_v2_5"),
            elevenlabs_voice_id=os.environ.get("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"),
            elevenlabs_tts_enabled=os.environ.get("ELEVENLABS_TTS_ENABLED", "").lower() in ("1", "true", "yes"),
            background_delay_s=float(os.environ.get("VOICE_LOCK_BG_DELAY_S", "5.0")),
            max_locked=int(os.environ.get("VOICE_LOCK_MAX_LOCKED", "2")),
            offline_mock_translator=offline,
            translate_during_cold_start=os.environ.get("VOICE_LOCK_TRANSLATE_COLD_START", "true").lower()
            not in ("0", "false", "no"),
        )
