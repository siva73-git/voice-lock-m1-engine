# voice-lock-m1-engine

Local **M1 Pro MacBook Pro** split-compute orchestrator (Repo 5 of the Voice·Lock v1.0 architecture).
Replaces `mock-m1-engine` on `0.0.0.0:8765`, wiring live `VL1A` audio from the iPhone 13 Pro Max through:

1. [`realtime-audio-frontend`](https://github.com/siva73-git/realtime-audio-frontend) (GTCRN denoising + Silero VAD foreground gate + Pyannote 3.0 neural overlap/turn splitting)
2. [`voiceprint-registry`](https://github.com/siva73-git/voiceprint-registry) (3D-Speaker CAM++ `zh-en` embeddings + online clustering + snippet curation + persistent Voicebook)
3. **OpenAI GPT Realtime (`gpt-realtime`)** for low-latency streaming English translations (`translation_update`) on locked priority speakers + **`gpt-audio-mini`** for latency-tolerant delayed background speaker updates (`background_update`)

## Setup

```bash
cp .env.example .env
# Add your OPENAI_API_KEY in .env (never commit .env!)

uv venv --python 3.11
uv pip install -e ../realtime-audio-frontend -e ../voiceprint-registry -e ".[dev]"
.venv/bin/pytest -v
```

## Run on M1 Pro

```bash
.venv/bin/voice-lock-m1-engine --host 0.0.0.0 --port 8765
```

- **iPhone 13 Pro Max app:** connect to `ws://<mac-lan-ip>:8765/ws` (app appends `?role=iphone`)
- **Lovable Dashboard:** open with `?mode=live&bridge=ws://<mac-lan-ip>:8765/ws`
- **Replay a multi-speaker test clip into the live engine:**
  ```bash
  node ../voice-lock-ios/mock-m1-engine/replay.mjs \
    ../voice-lock-ios/mock-m1-engine/recordings/multispeaker_payloads/01_cantonese_2spk_quiet_table.wav \
    ws://127.0.0.1:8765/ws
  ```
