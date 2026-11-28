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
        description="Voice·Lock M1 Pro Real-Time Split-Compute Audio & GPT Realtime Engine",
    )
    parser.add_argument("--host", default=None, help="Bind host (default from .env or 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default from .env or 8765)")
    parser.add_argument("--offline", action="store_true", help="Run with mock offline translator (no OpenAI API calls)")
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
    if args.offline:
        settings.offline_mock_translator = True

    ip = _lan_ip()
    mode_label = "OFFLINE MOCK" if (settings.offline_mock_translator or not settings.openai_api_key) else f"GPT REALTIME ({settings.realtime_model})"
    print("=" * 74)
    print(f"Voice·Lock M1 Engine v1.0 | Translator: {mode_label}")
    print(f"  iPhone WS:    ws://{ip}:{settings.port}/ws?role=iphone")
    print(f"  Dashboard WS: ws://{ip}:{settings.port}/ws?role=dashboard")
    print(f"  Health API:   http://{ip}:{settings.port}/health")
    print(f"  Voicebook:    {settings.voicebook_path.resolve()}")
    print("=" * 74)

    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=args.log_level.lower())
    return 0


if __name__ == "__main__":
    sys.exit(main())
