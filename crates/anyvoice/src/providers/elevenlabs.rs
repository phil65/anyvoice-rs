//! ElevenLabs Text-to-Speech streaming provider.

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};

use crate::audio::{Audio, AudioChunk, AudioFormat, estimate_word_timings, le_bytes_to_i16};
use crate::error::{Error, Result};
use crate::types::{AudioStream, Gender, SynthesisRequest, TtsProvider, VoiceInfo};

const DEFAULT_BASE_URL: &str = "https://api.elevenlabs.io/v1";
const DEFAULT_MODEL: &str = "eleven_multilingual_v2";
const DEFAULT_VOICE_ID: &str = "JBFqnCBsd6RMkjVDRZzb"; // George

/// ElevenLabs streaming TTS provider (24 kHz 16-bit mono PCM).
#[derive(Debug, Clone)]
pub struct ElevenLabsProvider {
    client: Client,
    api_key: SecretString,
    base_url: String,
    model_id: String,
    default_voice: String,
}

impl ElevenLabsProvider {
    /// Creates an ElevenLabs provider with an explicit API key.
    #[must_use]
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            api_key: SecretString::from(api_key.into()),
            base_url: DEFAULT_BASE_URL.to_string(),
            model_id: DEFAULT_MODEL.to_string(),
            default_voice: DEFAULT_VOICE_ID.to_string(),
        }
    }

    /// Creates a provider reading `ELEVENLABS_API_KEY` from the environment.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("ELEVENLABS_API_KEY")
            .map_err(|_| Error::MissingApiKey("ELEVENLABS_API_KEY is not set".into()))?;
        if key.trim().is_empty() {
            return Err(Error::MissingApiKey("ELEVENLABS_API_KEY is empty".into()));
        }
        Ok(Self::new(key))
    }

    /// Sets the ElevenLabs model ID (`eleven_multilingual_v2`, `eleven_flash_v2_5`, etc.).
    #[must_use]
    pub fn with_model(mut self, model_id: impl Into<String>) -> Self {
        self.model_id = model_id.into();
        self
    }

    /// Sets the default voice ID.
    #[must_use]
    pub fn with_default_voice(mut self, voice_id: impl Into<String>) -> Self {
        self.default_voice = voice_id.into();
        self
    }

    /// Overrides the API base URL.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    async fn send_request(&self, req: &SynthesisRequest) -> Result<reqwest::Response> {
        if req.text.trim().is_empty() {
            return Err(Error::InvalidInput("text must not be empty".into()));
        }
        let voice = req.voice.as_deref().unwrap_or(&self.default_voice);
        let url = format!(
            "{}/text-to-speech/{voice}/stream?output_format=pcm_24000",
            self.base_url
        );

        #[derive(Serialize)]
        struct VoiceSettings {
            #[serde(skip_serializing_if = "Option::is_none")]
            speed: Option<f32>,
        }
        #[derive(Serialize)]
        struct Body<'a> {
            text: &'a str,
            model_id: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            voice_settings: Option<VoiceSettings>,
        }

        let body = Body {
            text: &req.text,
            model_id: &self.model_id,
            voice_settings: req.speed.map(|s| VoiceSettings {
                speed: Some(s.clamp(0.7, 1.2)),
            }),
        };

        let resp = self
            .client
            .post(&url)
            .header("xi-api-key", self.api_key.expose_secret())
            .json(&body)
            .send()
            .await?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(Error::Provider {
                provider: "elevenlabs",
                message: format!("HTTP {status}: {text}"),
            });
        }
        Ok(resp)
    }
}

#[async_trait]
impl TtsProvider for ElevenLabsProvider {
    fn id(&self) -> &'static str {
        "elevenlabs"
    }

    fn cache_discriminator(&self) -> String {
        format!(
            "elevenlabs:{}:{}:{}",
            self.base_url, self.model_id, self.default_voice
        )
    }

    async fn synthesize(&self, req: &SynthesisRequest) -> Result<Audio> {
        let resp = self.send_request(req).await?;
        let bytes = resp.bytes().await?;
        let mut audio = Audio::from_pcm_le(&bytes, AudioFormat::PCM_24KHZ_MONO);
        audio.timings = estimate_word_timings(&req.text, audio.duration_ms());
        if let Some(target) = req.format {
            audio = audio.convert_format(target);
        }
        Ok(audio)
    }

    async fn synthesize_stream(&self, req: &SynthesisRequest) -> Result<AudioStream> {
        let resp = self.send_request(req).await?;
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
        let url = format!("{}/voices", self.base_url);
        let resp = self
            .client
            .get(&url)
            .header("xi-api-key", self.api_key.expose_secret())
            .send()
            .await?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(Error::Provider {
                provider: "elevenlabs",
                message: format!("HTTP {status}: {text}"),
            });
        }

        #[derive(Deserialize)]
        struct VoicesResp {
            voices: Vec<ElVoice>,
        }
        #[derive(Deserialize)]
        struct ElVoice {
            voice_id: String,
            name: String,
            #[serde(default)]
            labels: std::collections::HashMap<String, String>,
        }

        let parsed: VoicesResp = resp.json().await?;
        Ok(parsed
            .voices
            .into_iter()
            .map(|v| {
                let gender = match v.labels.get("gender").map(String::as_str) {
                    Some("female") => Gender::Female,
                    Some("male") => Gender::Male,
                    _ => Gender::Unknown,
                };
                VoiceInfo {
                    id: v.voice_id,
                    name: v.name,
                    locale: v.labels.get("accent").cloned(),
                    gender,
                    provider: "elevenlabs".to_string(),
                }
            })
            .collect())
    }
}
