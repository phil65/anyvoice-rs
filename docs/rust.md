# Rust

```bash
cargo add anyvoice
cargo add tokio --features macros,rt-multi-thread
```

--8<-- "README.md:rust"

## Speak while the text arrives

`SpeechStream` takes text in pieces, for example from a language model, cuts it into sentences and fetches
the next ones while the current one plays:

```rust
use std::sync::Arc;
use anyvoice::{EdgeProvider, SpeechStream, SpeechStreamOptions, WavFileSink};

let mut speech = SpeechStream::new(
    Arc::new(EdgeProvider::new()),
    WavFileSink::new("out.wav"),
    SpeechStreamOptions::default(),
);
speech.feed("The first sentence. ").await?;
speech.feed("And the second one.").await?;
speech.finish().await?;
```

The other sinks are `SpeakerSink` (feature `playback`), `MemorySink`, `SharedMemorySink` and `CallbackSink`; or
implement `AudioSink`. A provider of your own implements `TtsProvider`, and works with the stream and the cache.

## Features

| Feature | |
|---|---|
| `edge`, `openai`, `openrouter`, `elevenlabs`, `gemini`, `cartesia`, `deepgram` | the providers, all on by default |
| `playback` | `SpeakerSink`. On Linux, it needs the ALSA headers (Debian and Ubuntu: `libasound2-dev`, `pkg-config`). |

The full API reference is on [docs.rs/anyvoice](https://docs.rs/anyvoice).
