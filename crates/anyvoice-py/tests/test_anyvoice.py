import ast
import asyncio
import contextvars
import gc
import os
import threading
import time
import weakref
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

import anyvoice_rs
from anyvoice_rs import Audio, SpeechStream, VoiceClient, _libasound, split_sentences


def test_split_sentences() -> None:
    out = split_sentences(
        "Dr. Smith shipped v0.5.1 today! Visit https://example.com for 3.14 mm parts.",
        10,
    )
    assert out == [
        "Dr. Smith shipped v0.5.1 today!",
        "Visit https://example.com for 3.14 mm parts.",
    ]


@pytest.mark.parametrize("has_system_alsa", [True, False])
@pytest.mark.parametrize("has_copy", [True, False])
def test_own_libasound_is_only_a_fallback(
    has_system_alsa: bool, has_copy: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def import_module(name: str) -> None:
        if not has_system_alsa:
            raise ImportError("libasound.so.2: cannot open shared object file")

    copy = tmp_path / "libasound.so.2"
    if has_copy:
        copy.touch()
    loaded: list[str] = []
    monkeypatch.setattr(_libasound, "_COPY", copy)
    monkeypatch.setattr(_libasound, "import_module", import_module)
    monkeypatch.setattr("ctypes.CDLL", loaded.append)
    _libasound.ensure_loadable()
    assert loaded == ([str(copy)] if has_copy and not has_system_alsa else [])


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


@pytest.fixture
def server() -> Iterator[tuple[str, list[str]]]:
    """A server that refuses every request; its URL, and the requests' headers as text."""
    seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            seen.append(str(self.headers))
            self.send_error(400)

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        Thread(target=httpd.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{httpd.server_port}/v1", seen
        httpd.shutdown()


async def test_openai_key_of_the_environment_stays_away_from_custom_servers(
    server: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    url, seen = server
    monkeypatch.setenv("OPENAI_API_KEY", "key-from-env")
    with pytest.raises(RuntimeError):
        await VoiceClient.openai(base_url=url).synthesize("hello")
    with pytest.raises(RuntimeError):
        await VoiceClient.openai(base_url=url, api_key="my-key").synthesize("hello")
    without_key, with_key = seen
    assert "key-from-env" not in without_key
    assert "Bearer my-key" in with_key


@pytest.mark.parametrize("name", ["openrouter", "elevenlabs", "gemini", "cartesia", "deepgram"])
def test_custom_servers_need_an_explicit_key(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    variable = f"{name.upper()}_API_KEY"
    monkeypatch.setenv(variable, "key-from-env")
    create = getattr(VoiceClient, name)
    with pytest.raises(RuntimeError, match=variable):
        create(base_url="http://localhost:1/v1")
    assert create().provider_id == name
    assert create(base_url="http://localhost:1/v1", api_key="my-key").provider_id == name


@pytest.fixture
def pcm_server() -> Iterator[str]:
    """An OpenAI-compatible server answering every request with 0.1 s of 24 kHz mono PCM."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b"\x00\x01" * 2400
            self.send_response(200)
            self.send_header("Content-Type", "audio/pcm")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        Thread(target=httpd.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{httpd.server_port}/v1"
        httpd.shutdown()


async def test_stubs_declare_the_futures_that_the_methods_return(pcm_server: str) -> None:
    stub = Path(anyvoice_rs.__file__).with_name("__init__.pyi").read_text(encoding="utf-8")
    returns = {
        node.name: ast.unparse(node.returns)
        for node in ast.walk(ast.parse(stub))
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.returns
    }
    tts = VoiceClient.openai(base_url=pcm_server, api_key="test")
    stream = tts.stream(sink="memory")
    for method, args in [
        (tts.synthesize, ("hello",)),
        (tts.list_voices, ()),
        (stream.__aenter__, ()),
        (stream.feed, ("hello",)),
        (stream.finish, ()),
        (stream.wait_closed, ()),
        (stream.__aexit__, ()),
        (stream.cancel, ()),
    ]:
        result = method(*args)
        assert asyncio.isfuture(result), method.__name__
        assert returns[method.__name__].startswith("Future["), method.__name__
        await result


TWO_SENTENCES = ("The first sentence of this test. ", "And here comes the second one!")


@pytest.mark.parametrize("mode", ["sync_run", "sync_sentence", "async_queue"])
async def test_callback_sink_gets_every_chunk(pcm_server: str, mode: str) -> None:
    chunks: list[Audio] = []
    tts = VoiceClient.openai(base_url=pcm_server, api_key="test")
    async with tts.stream(sink=chunks.append, mode=mode) as stream:  # type: ignore[arg-type]
        for text in TWO_SENTENCES:
            await stream.feed(text)
    await stream.wait_closed()
    assert sum(c.duration_ms for c in chunks) == 200
    assert {(c.sample_rate, c.channels) for c in chunks} == {(24000, 1)}
    assert b"".join(c.pcm_bytes() for c in chunks) == b"\x00\x01" * 4800
    assert stream.audio() is None


async def test_async_callback_is_awaited_before_the_next_chunk(pcm_server: str) -> None:
    events: list[str] = []

    async def on_chunk(audio: Audio) -> None:
        events.append("start")
        await asyncio.sleep(0.01)
        events.append("end")

    tts = VoiceClient.openai(base_url=pcm_server, api_key="test")
    async with tts.stream(sink=on_chunk) as stream:
        for text in TWO_SENTENCES:
            await stream.feed(text)
    assert len(events) >= 4
    assert events == ["start", "end"] * (len(events) // 2)


class SinkFailed(Exception):
    pass


@pytest.mark.parametrize("is_async", [False, True])
async def test_callback_exception_is_raised_unchanged(pcm_server: str, is_async: bool) -> None:
    def fail(audio: Audio) -> None:
        raise SinkFailed("no room for audio")

    async def fail_async(audio: Audio) -> None:
        fail(audio)

    tts = VoiceClient.openai(base_url=pcm_server, api_key="test")
    with pytest.raises(SinkFailed, match="no room for audio"):
        async with tts.stream(sink=fail_async if is_async else fail) as stream:
            for text in TWO_SENTENCES:
                await stream.feed(text)


async def test_callback_runs_on_the_loop_in_the_callers_context(pcm_server: str) -> None:
    var: contextvars.ContextVar[str] = contextvars.ContextVar("var")
    var.set("caller")
    queue: asyncio.Queue[Audio] = asyncio.Queue()
    seen: list[tuple[int, str]] = []

    def on_chunk(audio: Audio) -> None:
        seen.append((threading.get_ident(), var.get("missing")))
        queue.put_nowait(audio)  # loop-bound: only safe on the loop's thread

    tts = VoiceClient.openai(base_url=pcm_server, api_key="test")
    async with tts.stream(sink=on_chunk) as stream:
        await stream.feed(TWO_SENTENCES[0])
    assert seen
    assert set(seen) == {(threading.get_ident(), "caller")}
    assert queue.qsize() == len(seen)


async def test_cancel_stops_a_pending_async_callback(pcm_server: str) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def on_chunk(audio: Audio) -> None:
        started.set()
        try:
            await asyncio.Event().wait()  # never set
        except asyncio.CancelledError:
            cancelled.set()
            raise

    tts = VoiceClient.openai(base_url=pcm_server, api_key="test")
    async with tts.stream(sink=on_chunk, mode="async_queue") as stream:
        await stream.feed(TWO_SENTENCES[0])
        await asyncio.wait_for(started.wait(), 5)
        await stream.cancel()
    await asyncio.wait_for(cancelled.wait(), 5)


async def test_callback_referring_back_to_its_stream_is_collected(pcm_server: str) -> None:
    class Session:
        def __init__(self) -> None:
            self.chunks: list[Audio] = []
            tts = VoiceClient.openai(base_url=pcm_server, api_key="test")
            self.stream = tts.stream(sink=self.on_chunk)

        def on_chunk(self, audio: Audio) -> None:
            self.chunks.append(audio)

    session = Session()
    async with session.stream as stream:
        await stream.feed(TWO_SENTENCES[0])
    assert session.chunks
    ref = weakref.ref(session)
    del session, stream
    gc.collect()
    assert ref() is None


async def test_callback_exception_stays_the_same_when_raised_again(pcm_server: str) -> None:
    def fail(audio: Audio) -> None:
        raise SinkFailed("no room for audio")

    tts = VoiceClient.openai(base_url=pcm_server, api_key="test")
    with pytest.raises(SinkFailed):
        async with tts.stream(sink=fail, mode="sync_sentence") as stream:
            with pytest.raises(SinkFailed):
                await stream.feed(TWO_SENTENCES[0])


async def test_paths_can_be_path_objects(pcm_server: str, tmp_path: Path) -> None:
    tts = VoiceClient.openai(base_url=pcm_server, api_key="test")
    audio = await tts.with_cache(tmp_path / "cache").synthesize("hello")
    assert len(list((tmp_path / "cache").glob("*.wav"))) == 1
    audio.write_wav(tmp_path / "audio.wav")
    async with tts.stream(sink="wav", wav_path=tmp_path / "stream.wav") as stream:
        await stream.feed("hello")
    assert (tmp_path / "audio.wav").read_bytes() == audio.wav_bytes()
    assert (tmp_path / "stream.wav").read_bytes() == audio.wav_bytes()


@pytest.mark.parametrize("mode", ["sync_run", "async_queue"])
async def test_text_can_be_fed_while_something_waits_for_the_end(
    pcm_server: str, mode: str
) -> None:
    tts = VoiceClient.openai(base_url=pcm_server, api_key="test")
    chunks: list[Audio] = []
    async with asyncio.timeout(5):
        async with tts.stream(sink=chunks.append, mode=mode) as stream:  # type: ignore[arg-type]
            closed = stream.wait_closed()
            for text in TWO_SENTENCES:
                await stream.feed(text)
            assert not closed.done()
        await closed
    assert sum(c.duration_ms for c in chunks) == 200


async def test_timeout_in_feed_loses_no_sentence(pcm_server: str) -> None:
    async def slow_sink(audio: Audio) -> None:
        chunks.append(audio)
        await asyncio.wait_for(may_go_on.wait(), 5)

    chunks: list[Audio] = []
    may_go_on = asyncio.Event()
    tts = VoiceClient.openai(base_url=pcm_server, api_key="test")
    async with tts.stream(sink=slow_sink, prefetch=1, min_sentence_chars=3) as stream:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(stream.feed("One. Two. Three. Four. Five. "), 0.2)
        may_go_on.set()
        await stream.feed("Six. ")
    assert sum(c.duration_ms for c in chunks) == 600


def test_stream_validation() -> None:
    edge = VoiceClient.edge()
    stream = edge.stream(sink="memory", mode="async_queue", volume=1.1, pitch=5.0)
    assert isinstance(stream, SpeechStream)
    assert stream.mode == "async_queue"

    with pytest.raises(ValueError, match="invalid mode"):
        edge.stream(sink="memory", mode="bogus")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="invalid sink"):
        edge.stream(sink="bogus")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="or a callable"):
        edge.stream(sink=42)  # type: ignore[arg-type]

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


async def test_feed_after_cancel_raises_and_does_not_restart(pcm_server: str) -> None:
    chunks: list[Audio] = []
    tts = VoiceClient.openai(base_url=pcm_server, api_key="test")
    stream = tts.stream(sink=chunks.append, mode="sync_sentence")  # type: ignore[arg-type]
    await stream.feed(TWO_SENTENCES[0])
    before_cancel = len(chunks)
    assert before_cancel > 0

    await stream.cancel()
    with pytest.raises(RuntimeError, match="cancelled"):
        await stream.feed(TWO_SENTENCES[1])
    assert len(chunks) == before_cancel


async def test_timeout_in_aexit_and_wait_closed_cancels_stream(pcm_server: str) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow_sink(audio: Audio) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    tts = VoiceClient.openai(base_url=pcm_server, api_key="test")
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.2):
            async with tts.stream(sink=slow_sink, mode="sync_run") as stream:
                await stream.feed(TWO_SENTENCES[0])
                await asyncio.wait_for(started.wait(), 5)
    await asyncio.wait_for(cancelled.wait(), 5)

    # Also verify timeout in wait_closed() cancels background async_queue playback.
    started2 = asyncio.Event()
    cancelled2 = asyncio.Event()

    async def slow_sink2(audio: Audio) -> None:
        started2.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled2.set()
            raise

    async with tts.stream(sink=slow_sink2, mode="async_queue") as stream2:
        await stream2.feed(TWO_SENTENCES[0])
    await asyncio.wait_for(started2.wait(), 5)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.1):
            await stream2.wait_closed()
    await asyncio.wait_for(cancelled2.wait(), 5)


@pytest.mark.parametrize("mode", ["sync_run", "async_queue", "sync_sentence"])
async def test_provider_error_surfaces_instead_of_cancelled(
    server: tuple[str, list[str]], mode: str
) -> None:
    url, _ = server
    tts = VoiceClient.openai(base_url=url, api_key="test")
    stream = tts.stream(sink="memory", mode=mode)
    with pytest.raises(RuntimeError, match="HTTP 400"):
        async with stream:
            for text in TWO_SENTENCES:
                await stream.feed(text)
                await asyncio.sleep(0.05)
        await stream.wait_closed()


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
