from asyncio import Future
from collections.abc import Awaitable, Callable
from os import PathLike
from types import TracebackType
from typing import Literal, Self

StreamMode = Literal["sync_sentence", "sync_run", "async_queue"]
SinkKind = Literal["speaker", "wav", "memory"]
ChunkCallback = Callable[[Audio], Awaitable[object] | None]
"""A sink of its own: called with every chunk; an awaitable result is awaited before the next."""

class WordTiming:
    text: str
    offset_ms: int
    duration_ms: int
    estimated: bool

class VoiceInfo:
    id: str
    name: str
    locale: str | None
    gender: str
    provider: str

class Audio:
    sample_rate: int
    channels: int
    duration_ms: int
    timings: list[WordTiming]
    def pcm_bytes(self) -> bytes: ...
    def wav_bytes(self) -> bytes: ...
    def to_vtt(self, words_per_cue: int = 6) -> str: ...
    def write_wav(self, path: str | PathLike[str]) -> None: ...

class SpeechStream:
    mode: StreamMode
    def __aenter__(self) -> Future[Self]: ...
    def __aexit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        exc_tb: TracebackType | None = None,
    ) -> Future[None]: ...
    def feed(self, text: str) -> Future[None]: ...
    def finish(self) -> Future[None]: ...
    def wait_closed(self) -> Future[None]: ...
    def cancel(self) -> Future[None]: ...
    def audio(self) -> Audio | None: ...

class VoiceClient:
    provider_id: str
    @staticmethod
    def edge(voice: str | None = None) -> VoiceClient: ...
    @staticmethod
    def openai(
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        voice: str | None = None,
    ) -> VoiceClient: ...
    @staticmethod
    def openrouter(
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        voice: str | None = None,
    ) -> VoiceClient: ...
    @staticmethod
    def elevenlabs(
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        voice: str | None = None,
    ) -> VoiceClient: ...
    @staticmethod
    def gemini(
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        voice: str | None = None,
        language_code: str | None = None,
    ) -> VoiceClient: ...
    @staticmethod
    def cartesia(
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        voice: str | None = None,
        language: str | None = None,
        api_version: str | None = None,
    ) -> VoiceClient: ...
    @staticmethod
    def deepgram(
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        voice: str | None = None,
    ) -> VoiceClient: ...
    def with_cache(self, cache_dir: str | PathLike[str]) -> VoiceClient: ...
    def stream(
        self,
        *,
        sink: SinkKind | ChunkCallback = "speaker",
        wav_path: str | PathLike[str] | None = None,
        mode: StreamMode = "sync_run",
        min_sentence_chars: int = 20,
        prefetch: int = 2,
        voice: str | None = None,
        speed: float | None = None,
        pitch: float | None = None,
        volume: float | None = None,
        instructions: str | None = None,
        sample_rate: int | None = None,
        channels: int | None = None,
    ) -> SpeechStream: ...
    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        pitch: float | None = None,
        volume: float | None = None,
        instructions: str | None = None,
        sample_rate: int | None = None,
        channels: int | None = None,
    ) -> Future[Audio]: ...
    def list_voices(self) -> Future[list[VoiceInfo]]: ...

def split_sentences(text: str, min_chars: int = 20) -> list[str]: ...
