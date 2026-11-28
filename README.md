# voice-lock-m1-engine

Local **M1 Pro MacBook Pro** split-compute orchestrator (Repo 5 of the Voice·Lock v1.0 architecture).
Replaces `mock-m1-engine` on `0.0.0.0:8765`, wiring live `VL1A` audio from the iPhone 13 Pro Max through:

1. [`realtime-audio-frontend`](https://github.com/siva73-git/realtime-audio-frontend) (GTCRN denoising + Silero VAD foreground gate + Pyannote 3.0 neural overlap/turn splitting)
2. [`voiceprint-registry`](https://github.com/siva73-git/voiceprint-registry) (3D-Speaker CAM++ `zh-en` embeddings + online clustering + snippet curation + persistent Voicebook)
3. **Continuous Simultaneous Translation Backends** (`--translator openai|realtime_translate|elevenlabs|mock` or live via `POST /api/translator`):
   - **OpenAI (`openai`, default)**: Persistent **GPT-Live-1.1** stream (`wss://api.openai.com/v1/live/sessions`, voice `marin`) — feeds every denoised iPhone frame as it arrives (no VAD wait), emits word-by-word English captions mid-sentence (~150–400 ms behind live speech), with `session.input_audio.mute/unmute` for locked-speaker gating + native spoken English WAV (`GET /api/tts/<utterance_id>.wav`).
   - **OpenAI Realtime Translate (`realtime_translate`)**: Persistent **`gpt-realtime-translate`** stream (`wss://api.openai.com/v1/realtime/translations`) — OpenAI's dedicated simultaneous interpreter (flat $/min pricing, voice-adaptive output).
   - **ElevenLabs (`elevenlabs`)**: ElevenLabs Scribe v2 STT + `gpt-4o-mini` English text + Flash v2.5 MP3 TTS (segment-batched, not continuous).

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
# Default continuous GPT-Live-1.1 simultaneous interpretation:
.venv/bin/voice-lock-m1-engine --host 0.0.0.0 --port 8765 --translator openai

# Continuous gpt-realtime-translate simultaneous interpreter:
.venv/bin/voice-lock-m1-engine --host 0.0.0.0 --port 8765 --translator realtime_translate

# ElevenLabs Scribe v2 + Flash v2.5 TTS (segment-batched):
.venv/bin/voice-lock-m1-engine --host 0.0.0.0 --port 8765 --translator elevenlabs --elevenlabs-tts

# Switch live at runtime without restarting:
curl -X POST http://127.0.0.1:8765/api/translator \
  -H 'Content-Type: application/json' \
  -d '{"provider":"realtime_translate"}'
```

- **iPhone 13 Pro Max app:** connect to `ws://<mac-lan-ip>:8765/ws` (app appends `?role=iphone`)
- **Lovable Dashboard:** open with `?mode=live&bridge=ws://<mac-lan-ip>:8765/ws`
- **Replay a multi-speaker test clip into the live engine:**
  ```bash
  node ../voice-lock-ios/mock-m1-engine/replay.mjs \
    ../voice-lock-ios/mock-m1-engine/recordings/multispeaker_payloads/01_cantonese_2spk_quiet_table.wav \
    ws://127.0.0.1:8765/ws
  ```
