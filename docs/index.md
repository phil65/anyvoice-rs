# anyvoice-rs

Async text-to-speech: one interface for Microsoft Edge, OpenAI, OpenRouter, ElevenLabs, Google Gemini,
Cartesia and Deepgram. The result is PCM audio with its exact length and the time of every word. Written in
Rust, with native bindings for Python and Node.js / Bun and a command line tool.

Edge, the default of the command line, is free and needs no API key.

=== "Python"

    ```bash
    pip install anyvoice-rs   # CPython 3.14+
    ```

=== "Node.js / Bun"

    ```bash
    npm install @phil65/anyvoice   # or: bun add @phil65/anyvoice
    ```

=== "Command line"

    ```bash
    cargo install anyvoice-cli
    ```

    Or download a binary from the [releases](https://github.com/phil65/anyvoice-rs/releases).

=== "Rust"

    ```bash
    cargo add anyvoice
    ```

| | Python | Node.js / Bun | Command line | Rust |
|---|---|---|---|---|
| Text to audio, WAV, WebVTT | yes | yes | yes | yes |
| Disk cache | yes | yes | yes | yes |
| List voices | yes | yes | yes | yes |
| Speak while the text arrives | yes | no | no | yes |
| Play on the speakers | yes | no | with a feature | with a feature |

[Providers](providers.md) has the API keys, the default voices and the options that each provider knows.

## Features

--8<-- "README.md:features"
