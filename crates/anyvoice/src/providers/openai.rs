//! OpenAI and OpenAI-compatible (`/v1/audio/speech`) TTS provider.
//!
//! Works with OpenAI (`gpt-4o-mini-tts`, `tts-1`, `tts-1-hd`) as well as OpenAI-compatible
//! local servers such as Kokoro-FastAPI, Speaches, and OpenedAI Speech via `with_base_url`.

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};
use serde::Serialize;

use crate::audio::{Audio, AudioChunk, AudioFormat, estimate_word_timings, le_bytes_to_i16};
use crate::error::{Error, Result};
use crate::types::{AudioStream, Gender, SynthesisRequest, TtsProvider, VoiceInfo};

const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
const DEFAULT_MODEL: &str = "gpt-4o-mini-tts";
const DEFAULT_VOICE: &str = "coral";

/// Known built-in OpenAI TTS voices.
const OPENAI_VOICES: &[(&str, Gender)] = &[
    ("alloy", Gender::Neutral),
    ("ash", Gender::Male),
    ("ballad", Gender::Male),
    ("coral", Gender::Female),
    ("echo", Gender::Male),
    ("fable", Gender::Neutral),
    ("nova", Gender::Female),
    ("onyx", Gender::Male),
    ("sage", Gender::Female),
    ("shimmer", Gender::Female),
    ("verse", Gender::Male),
];

/// OpenAI / OpenAI-compatible Text-to-Speech provider.
#[derive(Debug, Clone)]
pub struct OpenAiProvider {
    client: Client,
    api_key: SecretString,
    base_url: String,
    model: String,
    default_voice: String,
}

impl OpenAiProvider {
    /// Creates a provider using an explicit API key.
    #[must_use]
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            api_key: SecretString::from(api_key.into()),
            base_url: DEFAULT_BASE_URL.to_string(),
            model: DEFAULT_MODEL.to_string(),
            default_voice: DEFAULT_VOICE.to_string(),
        }
    }

    /// Creates a provider reading `OPENAI_API_KEY` from the environment.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("OPENAI_API_KEY")
            .map_err(|_| Error::MissingApiKey("OPENAI_API_KEY is not set".into()))?;
        if key.trim().is_empty() {
            return Err(Error::MissingApiKey("OPENAI_API_KEY is empty".into()));
        }
        Ok(Self::new(key))
    }

    /// Overrides the API base URL (e.g. `http://localhost:8880/v1` for Kokoro-FastAPI).
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    /// Sets the default TTS model (`gpt-4o-mini-tts`, `tts-1`, `tts-1-hd`, etc.).
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Sets the default voice name.
    #[must_use]
    pub fn with_default_voice(mut self, voice: impl Into<String>) -> Self {
        self.default_voice = voice.into();
        self
    }

    async fn send_speech_request(&self, req: &SynthesisRequest) -> Result<reqwest::Response> {
        if req.text.trim().is_empty() {
            return Err(Error::InvalidInput("text must not be empty".into()));
        }
        let voice = req.voice.as_deref().unwrap_or(&self.default_voice);
        let speed = req.speed.map(|s| s.clamp(0.25, 4.0));

        #[derive(Serialize)]
        struct Body<'a> {
            model: &'a str,
            input: &'a str,
            voice: &'a str,
            response_format: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            speed: Option<f32>,
            #[serde(skip_serializing_if = "Option::is_none")]
            instructions: Option<&'a str>,
        }

        let body = Body {
            model: &self.model,
            input: &req.text,
            voice,
            response_format: "pcm",
            speed,
            instructions: req.instructions.as_deref(),
        };

        let url = format!("{}/audio/speech", self.base_url);
        let resp = self
            .client
            .post(&url)
            .bearer_auth(self.api_key.expose_secret())
            .json(&body)
            .send()
            .await?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(Error::Provider {
                provider: "openai",
                message: format!("HTTP {status}: {text}"),
            });
        }
        Ok(resp)
    }
}

#[async_trait]
impl TtsProvider for OpenAiProvider {
    fn id(&self) -> &'static str {
        "openai"
    }

    fn cache_discriminator(&self) -> String {
        format!(
            "openai:{}:{}:{}",
            self.base_url, self.model, self.default_voice
        )
    }

    async fn synthesize(&self, req: &SynthesisRequest) -> Result<Audio> {
        let resp = self.send_speech_request(req).await?;
        let bytes = resp.bytes().await?;
        let mut audio = Audio::from_pcm_le(&bytes, AudioFormat::PCM_24KHZ_MONO);
        audio.timings = estimate_word_timings(&req.text, audio.duration_ms());
        if let Some(target) = req.format {
            audio = audio.convert_format(target);
        }
        Ok(audio)
    }

    async fn synthesize_stream(&self, req: &SynthesisRequest) -> Result<AudioStream> {
        let resp = self.send_speech_request(req).await?;
        let target_format = req.format;
        let byte_stream = resp.bytes_stream();

        let stream = futures::stream::unfold(
            (byte_stream, Vec::<u8>::new(), target_format),
            |(mut s, mut carry, target)| async move {
                while let Some(item) = s.next().await {
                    match item {
                        Ok(bytes) => {
                            if bytes.is_empty() {
                                continue;
                            }
                            let mut combined = if carry.is_empty() {
                                bytes.to_vec()
                            } else {
                                let mut v = std::mem::take(&mut carry);
                                v.extend_from_slice(&bytes);
                                v
                            };
                            if combined.len() % 2 == 1 {
                                carry.push(combined.pop().unwrap());
                            }
                            if combined.is_empty() {
                                continue;
                            }
                            let samples = le_bytes_to_i16(&combined);
                            let chunk = if let Some(fmt) = target {
                                let converted = Audio::new(samples, AudioFormat::PCM_24KHZ_MONO)
                                    .convert_format(fmt);
                                AudioChunk::new(converted.samples, converted.format)
                            } else {
                                AudioChunk::new(samples, AudioFormat::PCM_24KHZ_MONO)
                            };
                            return Some((Ok(chunk), (s, carry, target)));
                        }
                        Err(e) => return Some((Err(Error::Http(e)), (s, carry, target))),
                    }
                }
                None
            },
        );
        Ok(Box::pin(stream))
    }

    async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
        Ok(OPENAI_VOICES
            .iter()
            .map(|(name, gender)| VoiceInfo {
                id: (*name).to_string(),
                name: (*name).to_string(),
                locale: Some("en-US".to_string()),
                gender: *gender,
                provider: "openai".to_string(),
            })
            .collect())
    }
}
