# Providers

## API keys and defaults

| Provider | Environment variable | Default model | Default voice |
|---|---|---|---|
| `edge` | none needed | | `en-US-EmmaMultilingualNeural` |
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini-tts` | `coral` |
| `openrouter` | `OPENROUTER_API_KEY` | `hexgrad/kokoro-82m` | `af_heart` |
| `elevenlabs` | `ELEVENLABS_API_KEY` | `eleven_multilingual_v2` | `JBFqnCBsd6RMkjVDRZzb` (George) |
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `gemini-3.8-flash-tts` | `Kore` |
| `cartesia` | `CARTESIA_API_KEY` | `sonic-3` | `a0e99841-438c-4a64-b679-ae501e7d6091` |
| `deepgram` | `DEEPGRAM_API_KEY` | | `aura-2-thalia-en` |

OpenAI, Gemini and Deepgram have a fixed list of voices in anyvoice; the others are asked for theirs.

OpenRouter's activity page shows the requests as those of `anyvoice`; in Rust, `OpenRouterProvider::with_app` names
your own app instead.

Gemini: Google switches the older models (`gemini-2.5-flash-preview-tts`, `gemini-2.5-pro-preview-tts` and
`gemini-3.1-flash-tts-preview`) off on 30 January 2027. `gemini-3.8-flash-lite-tts` is cheaper and faster than the
default.

For a local server with the API of OpenAI, such as Kokoro-FastAPI or Speaches, use `openai` with a base URL. In
Python, Node.js and on the command line it then needs no API key (Rust: `OpenAiProvider::configure`):

```python
tts = VoiceClient.openai(
    base_url="http://localhost:8880/v1", model="kokoro", voice="af_heart"
)
```

The keys in the environment are only sent to the provider's own server. If the server behind a custom base URL
needs a key, pass it: `api_key` in Python, `apiKey` in Node.js, `--api-key` on the command line. Without one, the
providers other than `openai` fail.

## Options

An option that a provider does not know is ignored. Values outside of the range are moved to its nearest end.

| Provider | `speed` | `pitch` | `volume` | `instructions` | Times of the words |
|---|---|---|---|---|---|
| `edge` | 0.25 to 3 | -100 to 100 Hz | 0 to 2 | no | from the provider |
| `openai` | 0.25 to 4 | no | no | yes | estimated |
| `openrouter` | 0.25 to 4 | no | no | yes | from the provider where the model has them, else estimated |
| `elevenlabs` | 0.7 to 1.2 | no | no | no | from the provider |
| `gemini` | no | no | no | yes | estimated |
| `cartesia` | 0.6 to 1.5 | no | 0.5 to 2 | no | from the provider |
| `deepgram` | no | no | no | no | estimated |

1 is the normal speed and volume. `instructions` describe the delivery in plain words ("calm, like a
narrator"); whether a model follows them depends on the model. `sample_rate` and `channels` convert the
result to another format, by default it is 24 kHz mono.

Estimated times are the length of the audio, divided among the words. While streaming, `openai`,
`elevenlabs` and `deepgram` give no times at all, except with a cache.

## Cache

With a cache folder, each result is stored as a WAV file and a JSON file with the times. The name is a hash of the
text, the voice, the model and all options, so a change in any of them makes a new request. Nothing is ever
deleted from it.
