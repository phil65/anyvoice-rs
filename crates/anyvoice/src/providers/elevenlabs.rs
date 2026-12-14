//! ElevenLabs Text-to-Speech streaming provider.

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use futures::StreamExt;
use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};

use crate::audio::{
    Audio, AudioChunk, AudioFormat, WordTiming, estimate_word_timings, le_bytes_to_i16,
};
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

    /// Creates a provider from optional settings: without `api_key`, the key comes from the
    /// environment as in [`from_env`](Self::from_env), but only for the provider's own server. It is
    /// never sent to a custom `base_url`: that fails with [`Error::MissingApiKey`].
    pub fn configure(api_key: Option<String>, base_url: Option<String>) -> Result<Self> {
        let provider = match api_key {
            Some(key) => Self::new(key),
            None => {
                super::check_env_key("ELEVENLABS_API_KEY", DEFAULT_BASE_URL, base_url.as_deref())?;
                Self::from_env()?
            }
        };
        Ok(match base_url {
            Some(url) => provider.with_base_url(url),
            None => provider,
        })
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

    async fn send_request(
        &self,
        req: &SynthesisRequest,
        path_suffix: &str,
    ) -> Result<reqwest::Response> {
        if req.text.trim().is_empty() {
            return Err(Error::InvalidInput("text must not be empty".into()));
        }
        let voice = req.voice.as_deref().unwrap_or(&self.default_voice);
        let url = format!(
            "{}/text-to-speech/{voice}{path_suffix}?output_format=pcm_24000",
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
        #[derive(Deserialize)]
        struct WithTimestampsResp {
            audio_base64: String,
            #[serde(default)]
            alignment: Option<CharAlignment>,
            #[serde(default)]
            normalized_alignment: Option<CharAlignment>,
        }

        let resp = self.send_request(req, "/with-timestamps").await?;
        let parsed: WithTimestampsResp = resp.json().await?;
        let bytes = BASE64
            .decode(parsed.audio_base64.trim())
            .map_err(|e| Error::Codec(format!("invalid ElevenLabs base64 audio: {e}")))?;

        let mut audio = Audio::from_pcm_le(&bytes, AudioFormat::PCM_24KHZ_MONO);
        let native_timings = parsed
            .alignment
            .or(parsed.normalized_alignment)
            .map(|a| alignment_to_word_timings(&a))
            .unwrap_or_default();
        audio.timings = if native_timings.is_empty() {
            estimate_word_timings(&req.text, audio.duration_ms())
        } else {
            native_timings
        };
        if let Some(target) = req.format {
            audio = audio.convert_format(target);
        }
        Ok(audio)
    }

    async fn synthesize_stream(&self, req: &SynthesisRequest) -> Result<AudioStream> {
        let resp = self.send_request(req, "/stream").await?;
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

#[derive(Deserialize)]
struct CharAlignment {
    #[serde(default)]
    characters: Vec<String>,
    #[serde(default)]
    character_start_times_seconds: Vec<f64>,
    #[serde(default)]
    character_end_times_seconds: Vec<f64>,
}

/// Aggregates ElevenLabs character-level alignment arrays into word-level [`WordTiming`]s.
fn alignment_to_word_timings(align: &CharAlignment) -> Vec<WordTiming> {
    let n = align
        .characters
        .len()
        .min(align.character_start_times_seconds.len())
        .min(align.character_end_times_seconds.len());
    let mut out = Vec::new();
    let mut word = String::new();
    let mut start_s = 0.0f64;
    let mut end_s = 0.0f64;

    let flush = |out: &mut Vec<WordTiming>, word: &mut String, start_s: f64, end_s: f64| {
        if !word.is_empty() {
            let offset_ms = (start_s.max(0.0) * 1000.0).round() as u64;
            let end_ms = (end_s.max(0.0) * 1000.0).round() as u64;
            out.push(WordTiming {
                text: std::mem::take(word),
                offset_ms,
                duration_ms: end_ms.saturating_sub(offset_ms),
                estimated: false,
            });
        }
    };

    for i in 0..n {
        let ch = &align.characters[i];
        if ch.trim().is_empty() {
            flush(&mut out, &mut word, start_s, end_s);
        } else {
            if word.is_empty() {
                start_s = align.character_start_times_seconds[i];
            }
            word.push_str(ch);
            end_s = align.character_end_times_seconds[i];
        }
    }
    flush(&mut out, &mut word, start_s, end_s);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregates_character_alignment_into_word_timings() {
        let align = CharAlignment {
            characters: vec!["H", "i", ",", " ", "g", "o", "!"]
                .into_iter()
                .map(String::from)
                .collect(),
            character_start_times_seconds: vec![0.0, 0.08, 0.16, 0.20, 0.30, 0.38, 0.45],
            character_end_times_seconds: vec![0.08, 0.16, 0.20, 0.30, 0.38, 0.45, 0.52],
        };
        let words = alignment_to_word_timings(&align);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "Hi,");
        assert_eq!(words[0].offset_ms, 0);
        assert_eq!(words[0].duration_ms, 200);
        assert!(!words[0].estimated);
        assert_eq!(words[1].text, "go!");
        assert_eq!(words[1].offset_ms, 300);
        assert_eq!(words[1].duration_ms, 220);
    }
}
