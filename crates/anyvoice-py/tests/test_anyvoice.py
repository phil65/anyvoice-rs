import os
import time
from pathlib import Path

import pytest

from anyvoice_rs import VoiceClient, split_sentences


def test_split_sentences() -> None:
    out = split_sentences(
        "Dr. Smith shipped v0.5.1 today! Visit https://example.com for 3.14 mm parts.",
        10,
    )
    assert out == [
        "Dr. Smith shipped v0.5.1 today!",
        "Visit https://example.com for 3.14 mm parts.",
    ]


def test_client_construction(tmp_path: Path) -> None:
    edge = VoiceClient.edge("en-US-EmmaMultilingualNeural")
    assert edge.provider_id == "edge"
    cached = edge.with_cache(str(tmp_path / "cache"))
    assert cached.provider_id == "edge"


@pytest.mark.skipif(os.environ.get("ANYVOICE_LIVE") != "1", reason="set ANYVOICE_LIVE=1 for live network test")
async def test_live_edge_synthesis_and_cache(tmp_path: Path) -> None:
    tts = VoiceClient.edge().with_cache(str(tmp_path / "cache"))
    audio = await tts.synthesize("Hello from Rust-backed Python bindings.")
    assert audio.sample_rate == 24000
    assert audio.channels == 1
    assert audio.duration_ms > 500
    assert audio.wav_bytes()[:4] == b"RIFF"
    assert len(audio.timings) >= 4
    assert audio.to_vtt().startswith("WEBVTT")

    t0 = time.perf_counter()
    cached = await tts.synthesize("Hello from Rust-backed Python bindings.")
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert cached.duration_ms == audio.duration_ms
    assert elapsed_ms < 100
