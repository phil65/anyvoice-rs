# Python

```bash
pip install anyvoice-rs   # or: uv add anyvoice-rs
```

CPython 3.14 or newer. The module is `anyvoice_rs`.

--8<-- "README.md:python"

Everything with `await` below starts at once and returns an `asyncio.Future`. For several at once, use
`asyncio.gather(tts.synthesize("a"), tts.synthesize("b"))`; `asyncio.create_task()` and `TaskGroup.create_task()`
take only coroutines, so they need an `async def` around the call.

## Client

`VoiceClient.edge(voice=None)`, or `openai()`, `openrouter()`, `elevenlabs()`, `gemini()`, `cartesia()`,
`deepgram()` with `api_key`, `base_url`, `model` (not Deepgram) and `voice`. Without `api_key`, it comes from
[the environment](providers.md#api-keys-and-defaults). `gemini` also takes `language_code`, `cartesia`
`language` and `api_version`.

| Method | |
|---|---|
| `with_cache(dir)` | a client that keeps every result on disk and asks the provider only once |
| `await synthesize(text, ...)` | one `Audio`; see [the options](providers.md#options) |
| `stream(...)` | speak while the text arrives, see below |
| `await list_voices()` | `id`, `name`, `locale`, `gender`, `provider` |

## Audio

| | |
|---|---|
| `duration_ms`, `sample_rate`, `channels` | |
| `timings` | per word: `text`, `offset_ms`, `duration_ms`, and `estimated` if the provider gave no times |
| `write_wav(path)`, `wav_bytes()`, `pcm_bytes()` | 16-bit PCM |
| `to_vtt(words_per_cue=6)` | WebVTT subtitles |

## Speak while the text arrives

For text that comes in pieces, for example from a language model. The stream cuts it into sentences and fetches
the next ones while the current one plays.

```python
async with VoiceClient.edge().stream() as speech:
    async for token in tokens:
        await speech.feed(token)
```

| Argument | Default | |
|---|---|---|
| `sink` | `"speaker"` | or `"wav"` with `wav_path`, or `"memory"`: then `speech.audio()` is the result. Or a function, see below |
| `mode` | `"sync_run"` | the end of the block waits until everything was played. `"sync_sentence"`: each `feed` waits for its sentences. `"async_queue"`: nothing waits; use `await speech.wait_closed()`. |
| `prefetch` | 2 | sentences to fetch ahead |
| `min_sentence_chars` | 20 | shorter sentences are joined with the next |

A function as `sink` gets each piece of audio as an `Audio` as soon as it arrives, for example to send it
over a WebSocket. It runs on the event loop that started the stream, so it may use that loop's objects (an
`asyncio.Queue`, say). When it is `async`, the next piece waits until it returns, and `cancel()` cancels it. An
exception in it ends the stream and comes out of `feed` or the end of the block unchanged.

```python
async def send(audio: Audio) -> None:
    await websocket.send(audio.pcm_bytes())

async with VoiceClient.edge().stream(sink=send) as speech:
    async for token in tokens:
        await speech.feed(token)
```

`feed` waits while enough sentences are on their way. If a timeout ends it, the stream goes on: the next `feed`
or the end of the block starts with the sentences that were still waiting, so don't feed the same text again.

On Linux, `"speaker"` plays through the ALSA library of the system. If a desktop has no sound that way, the ALSA
plugin of its sound server is missing (Debian and Ubuntu: `pipewire-alsa`, or `libasound2-plugins` for PulseAudio).

The [options](providers.md#options) of `synthesize` work here, too. `await speech.cancel()` stops at once, and so
does an exception in the block.

Errors of a provider and missing API keys raise `RuntimeError`.
