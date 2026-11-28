from __future__ import annotations

import io
import time
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from realtime_audio_frontend import FrontendConfig
from voiceprint_registry import RegistryConfig

from voice_lock_m1_engine import (
    EngineSettings,
    MockTranslator,
    build_vl1a_frame,
    create_app,
    parse_vl1a_frame,
)
from voice_lock_m1_engine.translator import map_elevenlabs_lang, parse_tagged_translation


def _synth_voice(f0: float, formants: tuple[float, float, float], dur_s: float = 1.6, sr: int = 16_000) -> bytes:
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / sr
    phase = 2.0 * np.pi * np.cumsum(f0 * (1.0 + 0.03 * np.sin(2.0 * np.pi * 2.5 * t))) / sr
    sig = np.zeros(n, dtype=np.float32)
    for k in range(1, 22):
        freq = k * f0
        if freq >= sr * 0.45:
            break
        gain = sum(np.exp(-0.5 * ((freq - fm) / (0.18 * fm)) ** 2) for fm in formants)
        sig += (gain / (k**0.45)) * np.sin(k * phase)
    sig *= 0.65 + 0.35 * np.sin(2.0 * np.pi * 3.5 * t)
    sig = sig / max(float(np.max(np.abs(sig))), 1e-6) * 0.30
    return np.clip(np.round(sig * 32767.0), -32768, 32767).astype("<i2").tobytes()


def _silence(dur_s: float = 0.7, sr: int = 16_000) -> bytes:
    return b"\x00\x00" * int(sr * dur_s)


def test_vl1a_binary_protocol_and_translation_parser() -> None:
    payload = b"\x01\x02" * 4000
    raw = build_vl1a_frame(payload, seq=42, timestamp_ms=1732530600000, sample_rate=16_000, channels=1)
    assert len(raw) == 20 + len(payload)
    parsed = parse_vl1a_frame(raw)
    assert parsed is not None
    assert parsed.seq == 42
    assert parsed.sample_rate == 16_000
    assert parsed.chunk_ms == 250
    assert parsed.pcm16 == payload
    assert parse_vl1a_frame(b"BAD!") is None

    assert parse_tagged_translation("[yue] Let's get dim sum!") == ("yue", "Let's get dim sum!")
    assert parse_tagged_translation("zh: The meeting starts at 3pm.") == ("zh", "The meeting starts at 3pm.")
    assert parse_tagged_translation("[none]") == ("none", "")
    assert map_elevenlabs_lang("zho", "佢今日唔喺度") == "yue"
    assert map_elevenlabs_lang("zho", "我们的department大概有四间") == "mixed"
    assert map_elevenlabs_lang("eng", "Let's grab coffee") == "en"


def test_e2e_websocket_discovery_snippets_locking_background_and_voicebook(tmp_path: Path) -> None:
    settings = EngineSettings(
        data_dir=tmp_path / "data",
        background_delay_s=0.15,
        offline_mock_translator=True,
    )
    app = create_app(
        settings,
        frontend_config=FrontendConfig(
            denoiser="none",
            vad="energy",
            overlap_detector="acoustic",
            auto_download_models=False,
        ),
        registry_config=RegistryConfig(
            embedder="spectral",
            match_threshold=0.72,
            auto_download_models=False,
        ),
        translator=MockTranslator(),
    )

    spk_a = _synth_voice(120.0, (480.0, 1150.0, 2400.0), dur_s=1.7)
    spk_b = _synth_voice(240.0, (760.0, 2150.0, 3150.0), dur_s=1.7)
    gap = _silence(0.65)

    with TestClient(app) as client:
        # Health check before connections
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["iphone_connected"] is False

        with client.websocket_connect("/ws?role=dashboard") as dash_ws:
            init_state = dash_ws.receive_json()
            assert init_state["event"] == "session_state"
            assert init_state["payload"]["iphone_connected"] is False
            init_vb = dash_ws.receive_json()
            assert init_vb["event"] == "voicebook_sync"

            with client.websocket_connect("/ws?role=iphone") as iphone_ws:
                # Consume initial snapshot on iPhone socket
                assert iphone_ws.receive_json()["event"] == "session_state"
                assert iphone_ws.receive_json()["event"] == "voicebook_sync"

                # Dashboard receives updated session_state with iphone_connected=True
                connected_ev = dash_ws.receive_json()
                assert connected_ev["event"] == "session_state"
                assert connected_ev["payload"]["iphone_connected"] is True

                # Stream Speaker A + pause + Speaker B + pause in 250ms VL1A chunks
                stream = spk_a + gap + spk_b + gap
                chunk_bytes = 16_000 * 2 // 4
                seq = 0
                for off in range(0, len(stream), chunk_bytes):
                    seq += 1
                    iphone_ws.send_bytes(build_vl1a_frame(stream[off : off + chunk_bytes], seq=seq))

                # Collect discovery, snippet, and cold-start translation events on dashboard
                events = []
                deadline = time.time() + 5.0
                discovered_ids: set[str] = set()
                snippet_urls: dict[str, str] = {}
                while time.time() < deadline and (len(discovered_ids) < 2 or len(snippet_urls) < 2):
                    ev = dash_ws.receive_json()
                    events.append(ev)
                    if ev["event"] == "speaker_discovered":
                        discovered_ids.add(ev["payload"]["speaker_id"])
                    elif ev["event"] == "snippet_ready":
                        snippet_urls[ev["payload"]["speaker_id"]] = ev["payload"]["audio_url"]

                assert discovered_ids == {"SPK_01", "SPK_02"}
                assert "SPK_01" in snippet_urls and "SPK_02" in snippet_urls

                # Fetch real WAV snippet via HTTP API
                wav_resp = client.get(snippet_urls["SPK_01"])
                assert wav_resp.status_code == 200
                assert wav_resp.headers["content-type"].startswith("audio/wav")
                with wave.open(io.BytesIO(wav_resp.content), "rb") as wf:
                    assert wf.getnchannels() == 1
                    assert wf.getframerate() == 16_000

                # Lock SPK_01 from dashboard -> mode becomes locked_focus
                dash_ws.send_json(
                    {
                        "protocol_version": "1.0",
                        "event": "lock_speaker",
                        "timestamp_ms": 1,
                        "session_id": "test",
                        "payload": {"speaker_id": "SPK_01"},
                    }
                )
                lock_state = None
                for _ in range(12):
                    ev = dash_ws.receive_json()
                    if ev["event"] == "session_state" and ev["payload"]["mode"] == "locked_focus":
                        lock_state = ev
                        break
                assert lock_state is not None
                assert lock_state["payload"]["locked_speaker_ids"] == ["SPK_01"]

                # Stream Speaker A (locked -> priority) and Speaker B (unlocked -> background_update)
                stream2 = spk_a + gap + spk_b + gap
                for off in range(0, len(stream2), chunk_bytes):
                    seq += 1
                    iphone_ws.send_bytes(build_vl1a_frame(stream2[off : off + chunk_bytes], seq=seq))

                got_priority = False
                got_background = False
                for _ in range(25):
                    ev = dash_ws.receive_json()
                    if (
                        ev["event"] == "translation_update"
                        and ev["payload"]["speaker_id"] == "SPK_01"
                        and ev["payload"]["lane"] == "priority"
                        and ev["payload"]["is_final"]
                    ):
                        got_priority = True
                    if ev["event"] == "background_update" and ev["payload"]["speaker_id"] == "SPK_02":
                        got_background = True
                    if got_priority and got_background:
                        break
                assert got_priority, "Locked speaker SPK_01 should emit priority translation_update"
                assert got_background, "Unlocked speaker SPK_02 should emit background_update"

                # Save SPK_01 to persistent Voicebook
                dash_ws.send_json(
                    {
                        "protocol_version": "1.0",
                        "event": "save_voicebook_entry",
                        "timestamp_ms": 2,
                        "session_id": "test",
                        "payload": {
                            "speaker_id": "SPK_01",
                            "voicebook_id": "vb_raymond",
                            "name": "Uncle Raymond",
                            "preferred_langs": ["yue", "en"],
                            "preselected": True,
                        },
                    }
                )
                got_vb_sync = False
                for _ in range(10):
                    ev = dash_ws.receive_json()
                    if ev["event"] == "voicebook_sync" and any(
                        e["voicebook_id"] == "vb_raymond" for e in ev["payload"]["entries"]
                    ):
                        got_vb_sync = True
                        break
                assert got_vb_sync
                assert (tmp_path / "data" / "voicebook.json").exists()


def test_translator_switching_and_tts_endpoint(tmp_path: Path) -> None:
    """Verify runtime /api/translator switching and /api/tts/{utterance_id}.mp3 serving."""
    settings = EngineSettings(
        translator_provider="mock",
        elevenlabs_tts_enabled=True,
        data_dir=tmp_path,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        engine = app.state.engine

        # Stub ElevenLabs TTS client so unit test runs offline
        class _StubTTS:
            async def synthesize(self, text: str) -> bytes:
                return b"ID3fake-mp3-bytes-" + text.encode("utf-8")

        engine._tts_client = _StubTTS()
        engine._tts_audio["utt_demo"] = (b"ID3fake-mp3-payload", "audio/mpeg")
        engine._tts_audio["utt_live"] = (b"RIFFfake-wav-payload", "audio/wav")

        # GET /api/tts/utt_demo.mp3 returns HTTP 200 audio/mpeg (ElevenLabs Flash v2.5)
        resp = client.get("/api/tts/utt_demo.mp3")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("audio/mpeg")
        assert resp.content == b"ID3fake-mp3-payload"

        # GET /api/tts/utt_live.wav returns HTTP 200 audio/wav (OpenAI GPT-Live-1.1 native speech)
        resp_wav = client.get("/api/tts/utt_live.wav")
        assert resp_wav.status_code == 200
        assert resp_wav.headers["content-type"].startswith("audio/wav")
        assert resp_wav.content == b"RIFFfake-wav-payload"

        # 404 on unknown utterance
        assert client.get("/api/tts/nonexistent.mp3").status_code == 404

        # Runtime POST /api/translator toggles provider + tts flag
        r = client.post("/api/translator", json={"provider": "mock", "tts_enabled": False})
        assert r.status_code == 200
        body = r.json()
        assert body["translator_provider"] == "mock"
        assert body["elevenlabs_tts_enabled"] is False

