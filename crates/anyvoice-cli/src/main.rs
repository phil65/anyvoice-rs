use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::Arc;

use anyvoice::{
    CachedProvider, CartesiaProvider, DeepgramProvider, EdgeProvider, ElevenLabsProvider,
    GeminiProvider, OpenAiProvider, OpenRouterProvider, SynthesisRequest, TtsProvider,
};
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ProviderKind {
    Edge,
    Openai,
    Openrouter,
    Elevenlabs,
    Gemini,
    Cartesia,
    Deepgram,
}

#[derive(Debug, Parser)]
#[command(
    name = "anyvoice",
    version,
    about = "Fast Rust TTS CLI (Edge TTS, OpenAI, OpenRouter, ElevenLabs, Gemini, Cartesia, Deepgram)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Synthesize text to a WAV file (with optional word timings JSON / WebVTT subtitles).
    Synthesize {
        /// Text to synthesize (omit or pass '-' to read from stdin).
        text: Option<String>,
        /// Output WAV file path.
        #[arg(short, long)]
        output: PathBuf,
        /// TTS provider (default: edge, free without API key).
        #[arg(short, long, value_enum, default_value_t = ProviderKind::Edge)]
        provider: ProviderKind,
        /// Voice ID or name.
        #[arg(short, long)]
        voice: Option<String>,
        /// Model name (OpenAI / OpenRouter / ElevenLabs / Gemini / Cartesia).
        #[arg(short, long)]
        model: Option<String>,
        /// API key, instead of the provider's environment variable. The one in the environment is
        /// not sent to a custom --base-url.
        #[arg(long)]
        api_key: Option<String>,
        /// Custom API base URL (e.g. local Kokoro-FastAPI or Speaches).
        #[arg(long)]
        base_url: Option<String>,
        /// Speaking speed multiplier (e.g. 1.0, 1.2).
        #[arg(long)]
        speed: Option<f32>,
        /// Pitch adjustment in percent/Hz (Edge TTS).
        #[arg(long, allow_negative_numbers = true)]
        pitch: Option<f32>,
        /// Delivery style instructions (e.g. OpenAI gpt-4o-mini-tts).
        #[arg(long)]
        instructions: Option<String>,
        /// Optional SHA-256 disk cache directory.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Also write word timings JSON to this path.
        #[arg(long)]
        timings: Option<PathBuf>,
        /// Also write WebVTT subtitles to this path.
        #[arg(long)]
        vtt: Option<PathBuf>,
        /// Print JSON metadata to stdout.
        #[arg(long)]
        json: bool,
    },
    /// List available voices from a provider.
    Voices {
        #[arg(short, long, value_enum, default_value_t = ProviderKind::Edge)]
        provider: ProviderKind,
        /// Model name (used by providers with per-model voices, e.g. OpenRouter).
        #[arg(short, long)]
        model: Option<String>,
        /// API key, instead of the provider's environment variable. The one in the environment is
        /// not sent to a custom --base-url.
        #[arg(long)]
        api_key: Option<String>,
        /// Custom API base URL.
        #[arg(long)]
        base_url: Option<String>,
        /// Filter voices whose locale starts with this prefix (e.g. "en-", "de-").
        #[arg(long)]
        locale: Option<String>,
        /// Case-insensitive substring filter on voice ID or name.
        #[arg(long)]
        search: Option<String>,
        /// Print JSON array.
        #[arg(long)]
        json: bool,
    },
    /// List available speech models from a provider (e.g. OpenRouter).
    Models {
        #[arg(short, long, value_enum, default_value_t = ProviderKind::Openrouter)]
        provider: ProviderKind,
        /// Custom API base URL.
        #[arg(long)]
        base_url: Option<String>,
        /// Case-insensitive substring filter on model ID or name.
        #[arg(long)]
        search: Option<String>,
        /// Print JSON array.
        #[arg(long)]
        json: bool,
    },
    /// Speak text directly through the default speaker (requires --features playback).
    #[cfg(feature = "playback")]
    Speak {
        /// Text to speak (omit or pass '-' to read from stdin).
        text: Option<String>,
        #[arg(short, long, value_enum, default_value_t = ProviderKind::Edge)]
        provider: ProviderKind,
        #[arg(short, long)]
        voice: Option<String>,
        #[arg(short, long)]
        model: Option<String>,
        /// API key, instead of the provider's environment variable. The one in the environment is
        /// not sent to a custom --base-url.
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        speed: Option<f32>,
        #[arg(long)]
        instructions: Option<String>,
    },
}

fn build_provider(
    kind: ProviderKind,
    voice: Option<&str>,
    model: Option<&str>,
    api_key: Option<String>,
    base_url: Option<String>,
) -> anyvoice::Result<Arc<dyn TtsProvider>> {
    match kind {
        ProviderKind::Edge => {
            let mut p = EdgeProvider::new();
            if let Some(v) = voice {
                p = p.with_default_voice(v);
            }
            Ok(Arc::new(p))
        }
        ProviderKind::Openai => {
            let mut p = OpenAiProvider::configure(api_key, base_url)?;
            if let Some(m) = model {
                p = p.with_model(m);
            }
            if let Some(v) = voice {
                p = p.with_default_voice(v);
            }
            Ok(Arc::new(p))
        }
        ProviderKind::Openrouter => {
            let mut p = OpenRouterProvider::configure(api_key, base_url)?;
            if let Some(m) = model {
                p = p.with_model(m);
            }
            if let Some(v) = voice {
                p = p.with_default_voice(v);
            }
            Ok(Arc::new(p))
        }
        ProviderKind::Elevenlabs => {
            let mut p = ElevenLabsProvider::configure(api_key, base_url)?;
            if let Some(m) = model {
                p = p.with_model(m);
            }
            if let Some(v) = voice {
                p = p.with_default_voice(v);
            }
            Ok(Arc::new(p))
        }
        ProviderKind::Gemini => {
            let mut p = GeminiProvider::configure(api_key, base_url)?;
            if let Some(m) = model {
                p = p.with_model(m);
            }
            if let Some(v) = voice {
                p = p.with_default_voice(v);
            }
            Ok(Arc::new(p))
        }
        ProviderKind::Cartesia => {
            let mut p = CartesiaProvider::configure(api_key, base_url)?;
            if let Some(m) = model {
                p = p.with_model(m);
            }
            if let Some(v) = voice {
                p = p.with_default_voice(v);
            }
            Ok(Arc::new(p))
        }
        ProviderKind::Deepgram => {
            let mut p = DeepgramProvider::configure(api_key, base_url)?;
            if let Some(v) = voice {
                p = p.with_default_voice(v);
            }
            Ok(Arc::new(p))
        }
    }
}

fn read_text(arg: Option<String>) -> anyvoice::Result<String> {
    match arg {
        Some(t) if t != "-" => Ok(t),
        _ => {
            let mut buf = String::new();
            std::io::stdin().read_to_string(&mut buf)?;
            Ok(buf)
        }
    }
}

/// Prints to stdout. Ends the program if the reader has closed it, as in `anyvoice voices | head`.
fn print_line(line: std::fmt::Arguments<'_>) -> anyvoice::Result<()> {
    match writeln!(std::io::stdout(), "{line}") {
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => std::process::exit(0),
        result => Ok(result?),
    }
}

struct DynProvider(Arc<dyn TtsProvider>);

#[async_trait::async_trait]
impl TtsProvider for DynProvider {
    fn id(&self) -> &'static str {
        self.0.id()
    }
    fn cache_discriminator(&self) -> String {
        self.0.cache_discriminator()
    }
    async fn synthesize(&self, req: &SynthesisRequest) -> anyvoice::Result<anyvoice::Audio> {
        self.0.synthesize(req).await
    }
    async fn synthesize_stream(
        &self,
        req: &SynthesisRequest,
    ) -> anyvoice::Result<anyvoice::AudioStream> {
        self.0.synthesize_stream(req).await
    }
    async fn list_voices(&self) -> anyvoice::Result<Vec<anyvoice::VoiceInfo>> {
        self.0.list_voices().await
    }
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    if let Err(err) = run().await {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

async fn run() -> anyvoice::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Synthesize {
            text,
            output,
            provider,
            voice,
            model,
            api_key,
            base_url,
            speed,
            pitch,
            instructions,
            cache_dir,
            timings,
            vtt,
            json,
        } => {
            let text = read_text(text)?;
            let inner = build_provider(
                provider,
                voice.as_deref(),
                model.as_deref(),
                api_key,
                base_url,
            )?;
            let mut req = SynthesisRequest::new(text);
            if let Some(v) = voice {
                req = req.voice(v);
            }
            if let Some(s) = speed {
                req = req.speed(s);
            }
            if let Some(p) = pitch {
                req = req.pitch(p);
            }
            if let Some(i) = instructions {
                req = req.instructions(i);
            }

            let audio = if let Some(dir) = cache_dir {
                let cached = CachedProvider::new(DynProvider(inner), dir);
                cached.synthesize(&req).await?
            } else {
                inner.synthesize(&req).await?
            };

            audio.write_wav(&output)?;
            if let Some(tp) = timings {
                std::fs::write(&tp, serde_json::to_string_pretty(&audio.timings)?)?;
            }
            if let Some(vp) = vtt {
                std::fs::write(&vp, audio.to_vtt(6))?;
            }

            if json {
                let meta = serde_json::json!({
                    "output": output,
                    "durationMs": audio.duration_ms(),
                    "sampleRate": audio.format.sample_rate,
                    "channels": audio.format.channels,
                    "samples": audio.samples.len(),
                    "timingsCount": audio.timings.len(),
                });
                print_line(format_args!("{}", serde_json::to_string_pretty(&meta)?))?;
            } else {
                eprintln!(
                    "wrote {} ({:.2}s, {} Hz, {} ch, {} word timings)",
                    output.display(),
                    audio.duration().as_secs_f64(),
                    audio.format.sample_rate,
                    audio.format.channels,
                    audio.timings.len()
                );
            }
        }
        Command::Voices {
            provider,
            model,
            api_key,
            base_url,
            locale,
            search,
            json,
        } => {
            let p: Arc<dyn TtsProvider> = if provider == ProviderKind::Openrouter {
                // OpenRouter's /models endpoint does not require an API key.
                let mut or = OpenRouterProvider::new("");
                if let Some(u) = base_url.as_deref() {
                    or = or.with_base_url(u);
                }
                if let Some(m) = model.as_deref() {
                    or = or.with_model(m);
                }
                Arc::new(or)
            } else {
                build_provider(provider, None, model.as_deref(), api_key, base_url)?
            };
            let mut voices = p.list_voices().await?;
            if let Some(loc) = locale {
                let loc_l = loc.to_ascii_lowercase();
                voices.retain(|v| {
                    v.locale
                        .as_deref()
                        .is_some_and(|l| l.to_ascii_lowercase().starts_with(&loc_l))
                });
            }
            if let Some(q) = search {
                let ql = q.to_ascii_lowercase();
                voices.retain(|v| {
                    v.id.to_ascii_lowercase().contains(&ql)
                        || v.name.to_ascii_lowercase().contains(&ql)
                });
            }
            if json {
                print_line(format_args!("{}", serde_json::to_string_pretty(&voices)?))?;
            } else {
                for v in voices {
                    print_line(format_args!(
                        "{:<36} {:<10} {:?}  {}",
                        v.id,
                        v.locale.as_deref().unwrap_or("-"),
                        v.gender,
                        v.name
                    ))?;
                }
            }
        }
        Command::Models {
            provider,
            base_url,
            search,
            json,
        } => {
            if provider != ProviderKind::Openrouter {
                return Err(anyvoice::Error::InvalidInput(format!(
                    "listing speech models is currently only supported for openrouter (got {:?})",
                    provider
                )));
            }
            // Needs no API key either.
            let mut or = OpenRouterProvider::new("");
            if let Some(u) = base_url.as_deref() {
                or = or.with_base_url(u);
            }
            let mut models = or.list_models().await?;
            if let Some(q) = search {
                let ql = q.to_ascii_lowercase();
                models.retain(|m| {
                    m.id.to_ascii_lowercase().contains(&ql)
                        || m.name.to_ascii_lowercase().contains(&ql)
                });
            }
            if json {
                print_line(format_args!("{}", serde_json::to_string_pretty(&models)?))?;
            } else {
                for m in models {
                    print_line(format_args!(
                        "{:<44} {:>4} voices  {}",
                        m.id, m.voice_count, m.name
                    ))?;
                }
            }
        }
        #[cfg(feature = "playback")]
        Command::Speak {
            text,
            provider,
            voice,
            model,
            api_key,
            base_url,
            speed,
            instructions,
        } => {
            let text = read_text(text)?;
            let inner = build_provider(
                provider,
                voice.as_deref(),
                model.as_deref(),
                api_key,
                base_url,
            )?;
            let mut template = SynthesisRequest::new("");
            if let Some(v) = voice {
                template = template.voice(v);
            }
            if let Some(s) = speed {
                template = template.speed(s);
            }
            if let Some(i) = instructions {
                template = template.instructions(i);
            }
            let sink = anyvoice::SpeakerSink::open_default()?;
            let mut stream = anyvoice::SpeechStream::new(
                Arc::new(DynProvider(inner)),
                sink,
                anyvoice::SpeechStreamOptions {
                    template,
                    ..Default::default()
                },
            );
            stream.feed(&text).await?;
            stream.finish().await?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitch_can_be_negative() {
        let args = [
            "anyvoice",
            "synthesize",
            "hi",
            "-o",
            "x",
            "--pitch",
            "-10.5",
        ];
        match Cli::try_parse_from(args).unwrap().command {
            Command::Synthesize { pitch, .. } => assert_eq!(pitch, Some(-10.5)),
            other => panic!("expected Synthesize, got {other:?}"),
        }
    }

    #[test]
    fn parses_openrouter_cli_commands() {
        let cli = Cli::try_parse_from([
            "anyvoice",
            "synthesize",
            "hello",
            "-p",
            "openrouter",
            "-m",
            "hexgrad/kokoro-82m",
            "-v",
            "af_heart",
            "--base-url",
            "https://example.test/v1",
            "--instructions",
            "cheerful",
            "-o",
            "out.wav",
        ])
        .unwrap();
        match cli.command {
            Command::Synthesize {
                provider,
                model,
                voice,
                base_url,
                instructions,
                ..
            } => {
                assert_eq!(provider, ProviderKind::Openrouter);
                assert_eq!(model.as_deref(), Some("hexgrad/kokoro-82m"));
                assert_eq!(voice.as_deref(), Some("af_heart"));
                assert_eq!(base_url.as_deref(), Some("https://example.test/v1"));
                assert_eq!(instructions.as_deref(), Some("cheerful"));
            }
            other => panic!("expected Synthesize, got {other:?}"),
        }

        let cli = Cli::try_parse_from([
            "anyvoice",
            "voices",
            "-p",
            "openrouter",
            "--model",
            "elevenlabs/eleven-flash-v2.5",
        ])
        .unwrap();
        match cli.command {
            Command::Voices {
                provider, model, ..
            } => {
                assert_eq!(provider, ProviderKind::Openrouter);
                assert_eq!(model.as_deref(), Some("elevenlabs/eleven-flash-v2.5"));
            }
            other => panic!("expected Voices, got {other:?}"),
        }

        let cli = Cli::try_parse_from(["anyvoice", "models", "-p", "openrouter"]).unwrap();
        match cli.command {
            Command::Models { provider, .. } => {
                assert_eq!(provider, ProviderKind::Openrouter);
            }
            other => panic!("expected Models, got {other:?}"),
        }
    }
}
