from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(slots=True)
class EngineSettings:
    host: str = "0.0.0.0"
    port: int = 8765
    data_dir: Path = Path("./data")
    openai_api_key: str = ""
    realtime_model: str = "gpt-realtime"
    background_model: str = "gpt-audio-mini"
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

        return cls(
            host=os.environ.get("VOICE_LOCK_HOST", "0.0.0.0"),
            port=int(os.environ.get("VOICE_LOCK_PORT", "8765")),
            data_dir=Path(os.environ.get("VOICE_LOCK_DATA_DIR", "./data")),
            openai_api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
            realtime_model=os.environ.get("VOICE_LOCK_REALTIME_MODEL", "gpt-realtime"),
            background_model=os.environ.get("VOICE_LOCK_BG_MODEL", "gpt-audio-mini"),
            background_delay_s=float(os.environ.get("VOICE_LOCK_BG_DELAY_S", "5.0")),
            max_locked=int(os.environ.get("VOICE_LOCK_MAX_LOCKED", "2")),
            offline_mock_translator=os.environ.get("VOICE_LOCK_OFFLINE_MOCK", "").lower() in ("1", "true", "yes"),
            translate_during_cold_start=os.environ.get("VOICE_LOCK_TRANSLATE_COLD_START", "true").lower()
            not in ("0", "false", "no"),
        )
