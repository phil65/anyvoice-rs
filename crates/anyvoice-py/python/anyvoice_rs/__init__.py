"""Async Rust-backed Text-to-Speech bindings for Python."""

from anyvoice_rs import _libasound


_libasound.ensure_loadable()

from anyvoice_rs._anyvoice_rs import (  # noqa: E402
    Audio,
    SpeechStream,
    VoiceClient,
    VoiceInfo,
    WordTiming,
    split_sentences,
)

__all__ = [
    "Audio",
    "SpeechStream",
    "VoiceClient",
    "VoiceInfo",
    "WordTiming",
    "split_sentences",
]
