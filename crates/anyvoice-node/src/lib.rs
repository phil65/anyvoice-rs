//! Node.js / Bun / TypeScript bindings for `anyvoice` via `napi-rs`.

use std::path::PathBuf;
use std::sync::Arc;

use anyvoice::{
    Audio, AudioStream, CachedProvider, CartesiaProvider, DeepgramProvider, EdgeProvider,
    ElevenLabsProvider, GeminiProvider, OpenAiProvider, OpenRouterProvider, SynthesisRequest,
    TtsProvider, VoiceInfo,
};
use napi::bindgen_prelude::*;
use napi_derive::napi;

struct DynProvider(Arc<dyn TtsProvider>);

#[async_trait::async_trait]
impl TtsProvider for DynProvider {
    fn id(&self) -> &'static str {
        self.0.id()
    }
    fn cache_discriminator(&self) -> String {
        self.0.cache_discriminator()
    }
    async fn synthesize(&self, req: &SynthesisRequest) -> anyvoice::Result<Audio> {
        self.0.synthesize(req).await
    }
    async fn synthesize_stream(&self, req: &SynthesisRequest) -> anyvoice::Result<AudioStream> {
        self.0.synthesize_stream(req).await
    }
    async fn list_voices(&self) -> anyvoice::Result<Vec<VoiceInfo>> {
        self.0.list_voices().await
    }
}

fn to_napi_err(e: anyvoice::Error) -> Error {
    Error::from_reason(e.to_string())
}

#[napi(object)]
pub struct JsWordTiming {
    pub text: String,
    pub offset_ms: f64,
    pub duration_ms: f64,
    pub estimated: bool,
}

#[napi(object)]
pub struct JsVoiceInfo {
    pub id: String,
    pub name: String,
    pub locale: Option<String>,
    pub gender: String,
    pub provider: String,
}

#[napi(object)]
pub struct OpenAiOptions {
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub voice: Option<String>,
}

#[napi(object)]
pub struct OpenRouterOptions {
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub voice: Option<String>,
}

#[napi(object)]
pub struct ElevenLabsOptions {
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub voice: Option<String>,
}

#[napi(object)]
pub struct GeminiOptions {
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub voice: Option<String>,
    pub language_code: Option<String>,
}

#[napi(object)]
pub struct CartesiaOptions {
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub voice: Option<String>,
    pub language: Option<String>,
    pub api_version: Option<String>,
}

#[napi(object)]
pub struct DeepgramOptions {
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub voice: Option<String>,
}

#[napi(object)]
pub struct SynthesizeOptions {
    pub voice: Option<String>,
    pub speed: Option<f64>,
    pub pitch: Option<f64>,
    pub volume: Option<f64>,
    pub instructions: Option<String>,
    pub sample_rate: Option<u32>,
    pub channels: Option<u32>,
}

#[napi(object)]
pub struct SynthesizedAudio {
    /// Complete RIFF WAVE (`.wav`, 16-bit PCM) buffer.
    pub wav: Buffer,
    /// Raw little-endian 16-bit signed PCM bytes.
    pub pcm: Buffer,
    pub sample_rate: u32,
    pub channels: u32,
    pub duration_ms: f64,
    pub timings: Vec<JsWordTiming>,
    pub vtt: String,
}

#[napi(object)]
pub struct SynthesizedFileResult {
    pub output_path: String,
    pub duration_ms: f64,
    pub sample_rate: u32,
    pub channels: u32,
    pub timings: Vec<JsWordTiming>,
}

/// Async Text-to-Speech client supporting Edge TTS (free), OpenAI (+ OpenAI-compatible servers),
/// ElevenLabs, and optional content-addressed disk caching.
#[napi]
pub struct VoiceClient {
    provider: Arc<dyn TtsProvider>,
}

#[napi]
impl VoiceClient {
    /// Creates a free Microsoft Edge Neural TTS client (no API key required).
    #[napi(factory)]
    pub fn edge(voice: Option<String>) -> Self {
        let mut p = EdgeProvider::new();
        if let Some(v) = voice {
            p = p.with_default_voice(v);
        }
        Self {
            provider: Arc::new(p),
        }
    }

    /// Creates an OpenAI (or OpenAI-compatible) TTS client.
    #[napi(factory)]
    pub fn openai(opts: Option<OpenAiOptions>) -> Result<Self> {
        let opts = opts.unwrap_or(OpenAiOptions {
            api_key: None,
            base_url: None,
            model: None,
            voice: None,
        });
        let mut p = match opts.api_key {
            Some(k) => OpenAiProvider::new(k),
            None if opts.base_url.is_some() && std::env::var("OPENAI_API_KEY").is_err() => {
                OpenAiProvider::new("local")
            }
            None => OpenAiProvider::from_env().map_err(to_napi_err)?,
        };
        if let Some(u) = opts.base_url {
            p = p.with_base_url(u);
        }
        if let Some(m) = opts.model {
            p = p.with_model(m);
        }
        if let Some(v) = opts.voice {
            p = p.with_default_voice(v);
        }
        Ok(Self {
            provider: Arc::new(p),
        })
    }

    /// Creates an OpenRouter TTS client (`OPENROUTER_API_KEY`).
    #[napi(factory)]
    pub fn openrouter(opts: Option<OpenRouterOptions>) -> Result<Self> {
        let opts = opts.unwrap_or(OpenRouterOptions {
            api_key: None,
            base_url: None,
            model: None,
            voice: None,
        });
        let mut p = match opts.api_key {
            Some(k) => OpenRouterProvider::new(k),
            None => OpenRouterProvider::from_env().map_err(to_napi_err)?,
        };
        if let Some(u) = opts.base_url {
            p = p.with_base_url(u);
        }
        if let Some(m) = opts.model {
            p = p.with_model(m);
        }
        if let Some(v) = opts.voice {
            p = p.with_default_voice(v);
        }
        Ok(Self {
            provider: Arc::new(p),
        })
    }

    /// Creates an ElevenLabs TTS client.
    #[napi(factory)]
    pub fn elevenlabs(opts: Option<ElevenLabsOptions>) -> Result<Self> {
        let opts = opts.unwrap_or(ElevenLabsOptions {
            api_key: None,
            base_url: None,
            model: None,
            voice: None,
        });
        let mut p = match opts.api_key {
            Some(k) => ElevenLabsProvider::new(k),
            None => ElevenLabsProvider::from_env().map_err(to_napi_err)?,
        };
        if let Some(u) = opts.base_url {
            p = p.with_base_url(u);
        }
        if let Some(m) = opts.model {
            p = p.with_model(m);
        }
        if let Some(v) = opts.voice {
            p = p.with_default_voice(v);
        }
        Ok(Self {
            provider: Arc::new(p),
        })
    }

    /// Creates a Google Gemini TTS client (`GEMINI_API_KEY` or `GOOGLE_API_KEY`).
    #[napi(factory)]
    pub fn gemini(opts: Option<GeminiOptions>) -> Result<Self> {
        let opts = opts.unwrap_or(GeminiOptions {
            api_key: None,
            base_url: None,
            model: None,
            voice: None,
            language_code: None,
        });
        let mut p = match opts.api_key {
            Some(k) => GeminiProvider::new(k),
            None => GeminiProvider::from_env().map_err(to_napi_err)?,
        };
        if let Some(u) = opts.base_url {
            p = p.with_base_url(u);
        }
        if let Some(m) = opts.model {
            p = p.with_model(m);
        }
        if let Some(v) = opts.voice {
            p = p.with_default_voice(v);
        }
        if let Some(l) = opts.language_code {
            p = p.with_language_code(l);
        }
        Ok(Self {
            provider: Arc::new(p),
        })
    }

    /// Creates a Cartesia Sonic streaming TTS client with native word timestamps (`CARTESIA_API_KEY`).
    #[napi(factory)]
    pub fn cartesia(opts: Option<CartesiaOptions>) -> Result<Self> {
        let opts = opts.unwrap_or(CartesiaOptions {
            api_key: None,
            base_url: None,
            model: None,
            voice: None,
            language: None,
            api_version: None,
        });
        let mut p = match opts.api_key {
            Some(k) => CartesiaProvider::new(k),
            None => CartesiaProvider::from_env().map_err(to_napi_err)?,
        };
        if let Some(u) = opts.base_url {
            p = p.with_base_url(u);
        }
        if let Some(m) = opts.model {
            p = p.with_model(m);
        }
        if let Some(v) = opts.voice {
            p = p.with_default_voice(v);
        }
        if let Some(l) = opts.language {
            p = p.with_language(l);
        }
        if let Some(ver) = opts.api_version {
            p = p.with_api_version(ver);
        }
        Ok(Self {
            provider: Arc::new(p),
        })
    }

    /// Creates a Deepgram Aura-2 streaming TTS client (`DEEPGRAM_API_KEY`).
    #[napi(factory)]
    pub fn deepgram(opts: Option<DeepgramOptions>) -> Result<Self> {
        let opts = opts.unwrap_or(DeepgramOptions {
            api_key: None,
            base_url: None,
            voice: None,
        });
        let mut p = match opts.api_key {
            Some(k) => DeepgramProvider::new(k),
            None => DeepgramProvider::from_env().map_err(to_napi_err)?,
        };
        if let Some(u) = opts.base_url {
            p = p.with_base_url(u);
        }
        if let Some(v) = opts.voice {
            p = p.with_default_voice(v);
        }
        Ok(Self {
            provider: Arc::new(p),
        })
    }

    /// Returns a new `VoiceClient` backed by a SHA-256 disk cache in `cacheDir`.
    #[napi]
    pub fn with_cache(&self, cache_dir: String) -> Self {
        let cached = CachedProvider::new(
            DynProvider(Arc::clone(&self.provider)),
            PathBuf::from(cache_dir),
        );
        Self {
            provider: Arc::new(cached),
        }
    }

    /// Provider identifier (`"edge"`, `"openai"`, `"elevenlabs"`).
    #[napi(getter)]
    pub fn provider_id(&self) -> String {
        self.provider.id().to_string()
    }

    /// Synthesizes `text` and returns WAV/PCM buffers, exact `durationMs`, word `timings`, and WebVTT.
    #[napi]
    pub async fn synthesize(
        &self,
        text: String,
        opts: Option<SynthesizeOptions>,
    ) -> Result<SynthesizedAudio> {
        let req = build_request(text, opts);
        let audio = self.provider.synthesize(&req).await.map_err(to_napi_err)?;
        let wav = audio.to_wav_bytes();
        let pcm = audio.to_pcm_le();
        let vtt = audio.to_vtt(6);
        Ok(SynthesizedAudio {
            wav: Buffer::from(wav),
            pcm: Buffer::from(pcm),
            sample_rate: audio.format.sample_rate,
            channels: u32::from(audio.format.channels),
            duration_ms: audio.duration_ms() as f64,
            timings: audio
                .timings
                .into_iter()
                .map(|t| JsWordTiming {
                    text: t.text,
                    offset_ms: t.offset_ms as f64,
                    duration_ms: t.duration_ms as f64,
                    estimated: t.estimated,
                })
                .collect(),
            vtt,
        })
    }

    /// Synthesizes `text` directly to a `.wav` file on disk and returns duration & timings.
    #[napi]
    pub async fn synthesize_to_file(
        &self,
        text: String,
        output_path: String,
        opts: Option<SynthesizeOptions>,
    ) -> Result<SynthesizedFileResult> {
        let req = build_request(text, opts);
        let audio = self.provider.synthesize(&req).await.map_err(to_napi_err)?;
        audio.write_wav(&output_path).map_err(to_napi_err)?;
        Ok(SynthesizedFileResult {
            output_path,
            duration_ms: audio.duration_ms() as f64,
            sample_rate: audio.format.sample_rate,
            channels: u32::from(audio.format.channels),
            timings: audio
                .timings
                .into_iter()
                .map(|t| JsWordTiming {
                    text: t.text,
                    offset_ms: t.offset_ms as f64,
                    duration_ms: t.duration_ms as f64,
                    estimated: t.estimated,
                })
                .collect(),
        })
    }

    /// Lists available voices from this provider.
    #[napi]
    pub async fn list_voices(&self) -> Result<Vec<JsVoiceInfo>> {
        let voices = self.provider.list_voices().await.map_err(to_napi_err)?;
        Ok(voices
            .into_iter()
            .map(|v| JsVoiceInfo {
                id: v.id,
                name: v.name,
                locale: v.locale,
                gender: format!("{:?}", v.gender).to_lowercase(),
                provider: v.provider,
            })
            .collect())
    }
}

/// Splits text into sentences without breaking on decimals, versions (`v0.5.1`), URLs, or abbreviations.
#[napi]
pub fn split_sentences(text: String, min_chars: Option<u32>) -> Vec<String> {
    anyvoice::split_sentences(&text, min_chars.unwrap_or(20) as usize)
}

fn build_request(text: String, opts: Option<SynthesizeOptions>) -> SynthesisRequest {
    let mut req = SynthesisRequest::new(text);
    if let Some(o) = opts {
        if let Some(v) = o.voice {
            req = req.voice(v);
        }
        if let Some(s) = o.speed {
            req = req.speed(s as f32);
        }
        if let Some(p) = o.pitch {
            req = req.pitch(p as f32);
        }
        if let Some(vol) = o.volume {
            req = req.volume(vol as f32);
        }
        if let Some(i) = o.instructions {
            req = req.instructions(i);
        }
        if o.sample_rate.is_some() || o.channels.is_some() {
            let sr = o.sample_rate.unwrap_or(24_000);
            let ch = o.channels.unwrap_or(1) as u16;
            req = req.format(anyvoice::AudioFormat::new(sr, ch));
        }
    }
    req
}
