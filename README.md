# voice-lock-m1-engine

Local **M1 Pro MacBook Pro** split-compute orchestrator (Repo 5 of the Voice·Lock v1.0 architecture).
Replaces `mock-m1-engine` on `0.0.0.0:8765`, wiring live `VL1A` audio from the iPhone 13 Pro Max through:

1. [`realtime-audio-frontend`](https://github.com/siva73-git/realtime-audio-frontend) (GTCRN denoising + Silero VAD foreground gate + Pyannote 3.0 neural overlap/turn splitting)
2. [`voiceprint-registry`](https://github.com/siva73-git/voiceprint-registry) (3D-Speaker CAM++ `zh-en` embeddings + online clustering + snippet curation + persistent Voicebook)
3. **Switchable Translation Backends** (`--translator openai|elevenlabs|mock` or live via `POST /api/translator` / WS `set_translator`):
   - **OpenAI (`openai`, default)**: **GPT-Live-1.1** (`gpt-live-1.1` via `wss://api.openai.com/v1/live/sessions`, voice `marin`) for native full-duplex Cantonese/Mandarin/English speech-to-speech translation + spoken English audio (`GET /api/tts/<utterance_id>.wav`) in a single round-trip — zero separate STT/TTS hops and zero `gpt-4o-mini` / `gpt-audio-mini`.
   - **ElevenLabs (`elevenlabs`)**: ElevenLabs Scribe v2 (`scribe_v2` via `/v1/speech-to-text`) + clean English JSON translation (`gpt-4o-mini`, 0 ms passthrough on English) + ElevenLabs Flash v2.5 (`eleven_flash_v2_5`) spoken English TTS served at `GET /api/tts/<utterance_id>.mp3`.

## Setup

```bash
cp .env.example .env
# Add OPENAI_API_KEY and/or ELEVENLABS_API_KEY in .env (never commit .env!)

uv venv --python 3.11
uv pip install -e ../realtime-audio-frontend -e ../voiceprint-registry -e ".[dev]"
.venv/bin/pytest -v
```

## Run on M1 Pro

```bash
# Default (OpenAI Realtime + gpt-audio-mini):
.venv/bin/voice-lock-m1-engine --host 0.0.0.0 --port 8765

# With ElevenLabs Scribe v2 + ElevenLabs Flash v2.5 spoken English TTS:
.venv/bin/voice-lock-m1-engine --host 0.0.0.0 --port 8765 --translator elevenlabs --elevenlabs-tts

# Switch live at runtime without restarting:
curl -X POST http://127.0.0.1:8765/api/translator \
  -H 'Content-Type: application/json' \
  -d '{"provider":"elevenlabs","tts_enabled":true}'
```

- **iPhone 13 Pro Max app:** connect to `ws://<mac-lan-ip>:8765/ws` (app appends `?role=iphone`)
- **Lovable Dashboard:** open with `?mode=live&bridge=ws://<mac-lan-ip>:8765/ws`
- **Replay a multi-speaker test clip into the live engine:**
  ```bash
  node ../voice-lock-ios/mock-m1-engine/replay.mjs \
    ../voice-lock-ios/mock-m1-engine/recordings/multispeaker_payloads/01_cantonese_2spk_quiet_table.wav \
    ws://127.0.0.1:8765/ws
  ```
