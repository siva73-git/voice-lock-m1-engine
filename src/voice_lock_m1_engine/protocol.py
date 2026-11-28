from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from typing import Any

PROTOCOL_VERSION = "1.0"
VL1A_MAGIC = b"VL1A"
VL1A_HEADER_STRUCT = struct.Struct("<4sIqIHH")  # 24 bytes little-endian


@dataclass(slots=True)
class VL1AFrame:
    seq: int
    timestamp_ms: int
    sample_rate: int
    channels: int
    chunk_ms: int
    pcm16: bytes


def now_ms() -> int:
    return int(time.time() * 1000)


def make_envelope(event: str, session_id: str, payload: dict[str, Any], *, timestamp_ms: int | None = None) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "event": event,
        "timestamp_ms": timestamp_ms if timestamp_ms is not None else now_ms(),
        "session_id": session_id,
        "payload": payload,
    }


def parse_vl1a_frame(data: bytes) -> VL1AFrame | None:
    """Parse a 24-byte binary VL1A frame streamed from the Voice·Lock iPhone app."""
    if len(data) < VL1A_HEADER_STRUCT.size:
        return None
    magic, seq, ts_ms, sr, ch, chunk_ms = VL1A_HEADER_STRUCT.unpack_from(data, 0)
    if magic != VL1A_MAGIC:
        return None
    return VL1AFrame(
        seq=seq,
        timestamp_ms=ts_ms,
        sample_rate=sr,
        channels=ch,
        chunk_ms=chunk_ms,
        pcm16=data[VL1A_HEADER_STRUCT.size :],
    )


def build_vl1a_frame(
    pcm16: bytes,
    *,
    seq: int = 1,
    timestamp_ms: int | None = None,
    sample_rate: int = 16_000,
    channels: int = 1,
    chunk_ms: int = 250,
) -> bytes:
    header = VL1A_HEADER_STRUCT.pack(
        VL1A_MAGIC,
        seq,
        timestamp_ms if timestamp_ms is not None else now_ms(),
        sample_rate,
        channels,
        chunk_ms,
    )
    return header + pcm16
