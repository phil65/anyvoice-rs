//! Core TTS request, voice metadata, and provider trait.

use std::pin::Pin;

use async_trait::async_trait;
use futures::Stream;
use serde::{Deserialize, Serialize};

use crate::audio::{Audio, AudioChunk, AudioFormat};
use crate::error::Result;

/// Boxed async stream of [`AudioChunk`] items.
pub type AudioStream = Pin<Box<dyn Stream<Item = Result<AudioChunk>> + Send>>;

/// Strongly typed synthesis request passed to any [`TtsProvider`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthesisRequest {
    /// Text to synthesize.
    pub text: String,
    /// Optional voice identifier (falls back to the provider's configured default).
    pub voice: Option<String>,
    /// Optional speech rate multiplier (`1.0` = normal, `0.25..=4.0`).
    pub speed: Option<f32>,
    /// Optional pitch adjustment in Hz (`0.0` = default, e.g. `+10.0` or `-10.0`).
    pub pitch: Option<f32>,
    /// Optional volume multiplier (`1.0` = normal, `0.0..=2.0`).
    pub volume: Option<f32>,
    /// Optional natural-language delivery instructions (e.g. OpenAI `gpt-4o-mini-tts`).
    pub instructions: Option<String>,
    /// Optional desired output format (provider converts/resamples if needed).
    pub format: Option<AudioFormat>,
}

impl SynthesisRequest {
    /// Creates a new request for `text` with provider defaults.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            voice: None,
            speed: None,
            pitch: None,
            volume: None,
            instructions: None,
            format: None,
        }
    }

    /// Sets the voice name / ID.
    #[must_use]
    pub fn voice(mut self, voice: impl Into<String>) -> Self {
        self.voice = Some(voice.into());
        self
    }

    /// Sets the speaking speed multiplier (`1.0` = normal).
    #[must_use]
    pub fn speed(mut self, speed: f32) -> Self {
        self.speed = Some(speed);
        self
    }

    /// Sets the pitch shift in Hz (`0.0` = neutral).
    #[must_use]
    pub fn pitch(mut self, pitch: f32) -> Self {
        self.pitch = Some(pitch);
        self
    }

    /// Sets the volume multiplier (`1.0` = normal, `0.0..=2.0`).
    #[must_use]
    pub fn volume(mut self, volume: f32) -> Self {
        self.volume = Some(volume);
        self
    }

    /// Sets delivery style instructions (supported by models like `gpt-4o-mini-tts`).
    #[must_use]
    pub fn instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(instructions.into());
        self
    }

    /// Requests output in a specific [`AudioFormat`].
    #[must_use]
    pub fn format(mut self, format: AudioFormat) -> Self {
        self.format = Some(format);
        self
    }
}

/// Voice gender metadata when reported by a provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Gender {
    Female,
    Male,
    Neutral,
    Unknown,
}

/// Metadata describing a voice available from a [`TtsProvider`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceInfo {
    /// Provider-specific voice ID (pass this into [`SynthesisRequest::voice`]).
    pub id: String,
    /// Human-friendly display name.
    pub name: String,
    /// BCP-47 locale code when known (e.g. `"en-US"`, `"de-DE"`).
    pub locale: Option<String>,
    /// Voice gender when known.
    pub gender: Gender,
    /// Provider identifier (`"openai"`, `"edge"`, `"elevenlabs"`, ...).
    pub provider: String,
}

/// Common async trait implemented by all Text-to-Speech providers.
#[async_trait]
pub trait TtsProvider: Send + Sync {
    /// Short stable provider identifier (e.g. `"openai"`, `"edge"`, `"elevenlabs"`).
    fn id(&self) -> &'static str;

    /// Provider-specific cache discriminator (model name, base URL, default voice) used by
    /// [`crate::CachedProvider`].
    fn cache_discriminator(&self) -> String {
        self.id().to_string()
    }

    /// Synthesizes `req` to a complete [`Audio`] clip (with exact duration and optional timings).
    async fn synthesize(&self, req: &SynthesisRequest) -> Result<Audio>;

    /// Streams synthesized [`AudioChunk`]s as they arrive from the provider.
    ///
    /// Default implementation wraps [`Self::synthesize`] into a single chunk.
    async fn synthesize_stream(&self, req: &SynthesisRequest) -> Result<AudioStream> {
        let audio = self.synthesize(req).await?;
        let chunk = AudioChunk {
            samples: audio.samples,
            format: audio.format,
            timings: audio.timings,
        };
        Ok(Box::pin(futures::stream::once(async move { Ok(chunk) })))
    }

    /// Lists available voices from this provider.
    async fn list_voices(&self) -> Result<Vec<VoiceInfo>>;
}
