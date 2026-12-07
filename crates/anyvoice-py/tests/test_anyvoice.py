import os
import time
from pathlib import Path

import pytest

from anyvoice_rs import SpeechStream, VoiceClient, split_sentences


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

    openrouter = VoiceClient.openrouter(api_key="test", model="hexgrad/kokoro-82m")
    assert openrouter.provider_id == "openrouter"
    gemini = VoiceClient.gemini(api_key="test", voice="Kore")
    assert gemini.provider_id == "gemini"
    cartesia = VoiceClient.cartesia(api_key="test", model="sonic-3")
    assert cartesia.provider_id == "cartesia"
    deepgram = VoiceClient.deepgram(api_key="test", voice="aura-2-orion-en")
    assert deepgram.provider_id == "deepgram"


def test_stream_validation() -> None:
    edge = VoiceClient.edge()
    stream = edge.stream(sink="memory", mode="async_queue", volume=1.1, pitch=5.0)
    assert isinstance(stream, SpeechStream)
    assert stream.mode == "async_queue"

    with pytest.raises(ValueError, match="invalid mode"):
        edge.stream(sink="memory", mode="bogus")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="invalid sink"):
        edge.stream(sink="bogus")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="wav_path"):
        edge.stream(sink="wav")


async def test_memory_stream_empty_lifecycle_and_cancel() -> None:
    edge = VoiceClient.edge()
    async with edge.stream(sink="memory", mode="sync_run") as stream:
        pass
    audio = stream.audio()
    assert audio is not None
    assert audio.duration_ms == 0

    async with edge.stream(sink="memory", mode="async_queue") as bg:
        pass
    await bg.cancel()
    await bg.wait_closed()


@pytest.mark.skipif(os.environ.get("ANYVOICE_LIVE") != "1", reason="set ANYVOICE_LIVE=1 for live network test")
async def test_live_edge_synthesis_and_cache(tmp_path: Path) -> None:
    tts = VoiceClient.edge().with_cache(str(tmp_path / "cache"))
    audio = await tts.synthesize("Hello from Rust-backed Python bindings.", volume=1.0)
    assert audio.sample_rate == 24000
    assert audio.channels == 1
    assert audio.duration_ms > 500
    assert audio.wav_bytes()[:4] == b"RIFF"
    assert len(audio.timings) >= 4
    assert audio.to_vtt().startswith("WEBVTT")

    t0 = time.perf_counter()
    cached = await tts.synthesize("Hello from Rust-backed Python bindings.", volume=1.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert cached.duration_ms == audio.duration_ms
    assert elapsed_ms < 100


@pytest.mark.skipif(os.environ.get("ANYVOICE_LIVE") != "1", reason="set ANYVOICE_LIVE=1 for live network test")
async def test_live_edge_memory_stream() -> None:
    tts = VoiceClient.edge()
    async with tts.stream(sink="memory", mode="sync_run", min_sentence_chars=10) as stream:
        await stream.feed("Hello from ")
        await stream.feed("a pipelined stream. ")
        await stream.feed("Second sentence here!")
    audio = stream.audio()
    assert audio is not None
    assert audio.duration_ms > 1000
    assert audio.wav_bytes()[:4] == b"RIFF"
