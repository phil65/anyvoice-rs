# Command line

```bash
cargo install anyvoice-cli   # or download a binary from the releases
```

[Binaries](https://github.com/phil65/anyvoice-rs/releases) are there for Linux and macOS (x86-64, ARM64) and
Windows (x86-64). The command is `anyvoice`:

```bash
anyvoice synthesize "Hello there." -o hello.wav --vtt hello.vtt
anyvoice voices --locale de-DE
```

More examples, run from a checkout of the repository (`cargo run -p anyvoice-cli --` is `anyvoice`):

--8<-- "README.md:cli"

## Options

`anyvoice synthesize [TEXT] -o FILE` reads the text from stdin if there is none, or if it is `-`.

| Option | |
|---|---|
| `-p`, `--provider` | `edge` (default), `openai`, `openrouter`, `elevenlabs`, `gemini`, `cartesia`, `deepgram` |
| `-v`, `--voice` | id or name |
| `-m`, `--model` | not for Edge and Deepgram |
| `--base-url` | another server with the same API; not for Edge |
| `--api-key` | instead of [the environment variable](providers.md#api-keys-and-defaults), which is not sent to a `--base-url` |
| `--speed`, `--pitch`, `--instructions` | see [the options](providers.md#options) |
| `--cache-dir DIR` | keep the result and use it again |
| `--timings FILE` | write the times of the words as JSON |
| `--vtt FILE` | write WebVTT subtitles |
| `--json` | print length, sample rate etc. as JSON |

`anyvoice voices` has `--provider`, `--model`, `--base-url`, `--api-key`, `--locale` (a prefix such as `en-`), `--search` and
`--json`. `anyvoice models` lists the speech models of OpenRouter, also with `--search` and `--json`; both
work without an API key there.

## Play on the speakers

`anyvoice speak TEXT` is not in the binaries. Build it with

```bash
cargo install anyvoice-cli --features playback
```

On Linux, this needs the ALSA headers (Debian and Ubuntu: `libasound2-dev`, `pkg-config`).
