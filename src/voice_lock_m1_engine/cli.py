from __future__ import annotations

import argparse
import logging
import socket
import sys

import uvicorn

from .config import EngineSettings
from .server import create_app


def _lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="voice-lock-m1-engine",
        description="Voice·Lock M1 Pro Real-Time Split-Compute Audio & Translation Engine",
    )
    parser.add_argument("--host", default=None, help="Bind host (default from .env or 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default from .env or 8765)")
    parser.add_argument(
        "--translator",
        choices=["openai", "realtime_translate", "elevenlabs", "mock"],
        default=None,
        help="Translation backend: openai (continuous gpt-live-1.1), realtime_translate (continuous gpt-realtime-translate), elevenlabs, or mock",
    )
    parser.add_argument(
        "--elevenlabs-tts",
        action="store_true",
        help="Enable ElevenLabs Flash v2.5 spoken English MP3 synthesis (/api/tts/<utt_id>.mp3)",
    )
    parser.add_argument("--offline", action="store_true", help="Alias for --translator mock")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    settings = EngineSettings.from_env()
    if args.host:
        settings.host = args.host
    if args.port:
        settings.port = args.port
    if args.translator:
        settings.translator_provider = args.translator
    if args.offline:
        settings.offline_mock_translator = True
        settings.translator_provider = "mock"
    if args.elevenlabs_tts:
        settings.elevenlabs_tts_enabled = True

    ip = _lan_ip()
    if settings.translator_provider == "elevenlabs" and settings.elevenlabs_api_key:
        mode_label = f"ELEVENLABS ({settings.elevenlabs_stt_model} + {settings.text_translate_model})"
    elif settings.translator_provider == "realtime_translate" and settings.openai_api_key and not settings.offline_mock_translator:
        mode_label = f"OPENAI CONTINUOUS ({settings.realtime_translate_model})"
    elif settings.translator_provider == "openai" and settings.openai_api_key and not settings.offline_mock_translator:
        active_oa_model = settings.live_model if settings.live_model.lower().startswith("gpt-live") else settings.realtime_model
        mode_label = f"OPENAI CONTINUOUS ({active_oa_model})"
    else:
        mode_label = "OFFLINE MOCK"
    tts_label = f"ON ({settings.elevenlabs_tts_model})" if (settings.elevenlabs_tts_enabled and settings.elevenlabs_api_key) else "OFF"

    print("=" * 78)
    print(f"Voice·Lock M1 Engine | Translator: {mode_label} | ElevenLabs TTS: {tts_label}")
    print(f"  iPhone WS:       ws://{ip}:{settings.port}/ws?role=iphone")
    print(f"  Dashboard WS:    ws://{ip}:{settings.port}/ws?role=dashboard")
    print(f"  Health API:      http://{ip}:{settings.port}/health")
    print(f"  Switch Provider: POST http://{ip}:{settings.port}/api/translator")
    print(f"  Voicebook:       {settings.voicebook_path.resolve()}")
    print("=" * 78)

    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=args.log_level.lower())
    return 0


if __name__ == "__main__":
    sys.exit(main())
