# Node.js / Bun

```bash
npm install @phil65/anyvoice   # or: bun add @phil65/anyvoice
```

--8<-- "README.md:typescript"

## Client

`VoiceClient.edge(voice?)`, or `openai`, `openrouter`, `elevenlabs`, `gemini`, `cartesia`, `deepgram` with
`{ apiKey, baseUrl, model, voice }` (Deepgram has no `model`). Without `apiKey`, it comes from
[the environment](providers.md#api-keys-and-defaults). `gemini` also takes `languageCode`, `cartesia`
`language` and `apiVersion`.

| Method | |
|---|---|
| `withCache(dir)` | a client that keeps every result on disk and asks the provider only once |
| `synthesize(text, options?)` | see below; [the options](providers.md#options) |
| `synthesizeToFile(text, path, options?)` | writes a WAV file; returns the same without the audio |
| `listVoices()` | `id`, `name`, `locale`, `gender`, `provider` |

## Result

| | |
|---|---|
| `wav`, `pcm` | `Buffer`, 16-bit PCM with and without the WAV header |
| `durationMs`, `sampleRate`, `channels` | |
| `timings` | per word: `text`, `offsetMs`, `durationMs`, and `estimated` if the provider gave no times |
| `vtt` | WebVTT subtitles |

`splitSentences(text, minChars?)` cuts a text into sentences, without stumbling over decimals, versions,
URLs or abbreviations.
