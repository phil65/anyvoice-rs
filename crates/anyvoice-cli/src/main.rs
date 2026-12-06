use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;

use anyvoice::{
    CachedProvider, CartesiaProvider, DeepgramProvider, EdgeProvider, ElevenLabsProvider,
    GeminiProvider, OpenAiProvider, SynthesisRequest, TtsProvider,
};
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ProviderKind {
    Edge,
    Openai,
    Elevenlabs,
    Gemini,
    Cartesia,
    Deepgram,
}

#[derive(Debug, Parser)]
#[command(
    name = "anyvoice",
    version,
    about = "Fast Rust TTS CLI (Edge TTS, OpenAI, ElevenLabs, Gemini, Cartesia, Deepgram)"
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
        /// Model name (OpenAI / ElevenLabs).
        #[arg(short, long)]
        model: Option<String>,
        /// Custom API base URL (e.g. local Kokoro-FastAPI or Speaches).
        #[arg(long)]
        base_url: Option<String>,
        /// Speaking speed multiplier (e.g. 1.0, 1.2).
        #[arg(long)]
        speed: Option<f32>,
        /// Pitch adjustment in percent/Hz (Edge TTS).
        #[arg(long)]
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
    base_url: Option<&str>,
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
            let mut p = if base_url.is_some() && std::env::var("OPENAI_API_KEY").is_err() {
                OpenAiProvider::new("local")
            } else {
                OpenAiProvider::from_env()?
            };
            if let Some(u) = base_url {
                p = p.with_base_url(u);
            }
            if let Some(m) = model {
                p = p.with_model(m);
            }
            if let Some(v) = voice {
                p = p.with_default_voice(v);
            }
            Ok(Arc::new(p))
        }
        ProviderKind::Elevenlabs => {
            let mut p = ElevenLabsProvider::from_env()?;
            if let Some(u) = base_url {
                p = p.with_base_url(u);
            }
            if let Some(m) = model {
                p = p.with_model(m);
            }
            if let Some(v) = voice {
                p = p.with_default_voice(v);
            }
            Ok(Arc::new(p))
        }
        ProviderKind::Gemini => {
            let mut p = GeminiProvider::from_env()?;
            if let Some(u) = base_url {
                p = p.with_base_url(u);
            }
            if let Some(m) = model {
                p = p.with_model(m);
            }
            if let Some(v) = voice {
                p = p.with_default_voice(v);
            }
            Ok(Arc::new(p))
        }
        ProviderKind::Cartesia => {
            let mut p = CartesiaProvider::from_env()?;
            if let Some(u) = base_url {
                p = p.with_base_url(u);
            }
            if let Some(m) = model {
                p = p.with_model(m);
            }
            if let Some(v) = voice {
                p = p.with_default_voice(v);
            }
            Ok(Arc::new(p))
        }
        ProviderKind::Deepgram => {
            let mut p = DeepgramProvider::from_env()?;
            if let Some(u) = base_url {
                p = p.with_base_url(u);
            }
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
                base_url.as_deref(),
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
                println!("{}", serde_json::to_string_pretty(&meta)?);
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
            locale,
            search,
            json,
        } => {
            let p = build_provider(provider, None, None, None)?;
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
                println!("{}", serde_json::to_string_pretty(&voices)?);
            } else {
                for v in voices {
                    println!(
                        "{:<36} {:<10} {:?}  {}",
                        v.id,
                        v.locale.as_deref().unwrap_or("-"),
                        v.gender,
                        v.name
                    );
                }
            }
        }
        #[cfg(feature = "playback")]
        Command::Speak {
            text,
            provider,
            voice,
            model,
            base_url,
            speed,
            instructions,
        } => {
            let text = read_text(text)?;
            let inner = build_provider(
                provider,
                voice.as_deref(),
                model.as_deref(),
                base_url.as_deref(),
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
