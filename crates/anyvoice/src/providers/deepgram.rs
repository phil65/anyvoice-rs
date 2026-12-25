//! Deepgram Aura-2 Text-to-Speech streaming provider (`POST /v1/speak`).
//!
//! Streams raw 24 kHz 16-bit signed little-endian PCM (`encoding=linear16&container=none`)
//! directly over HTTP with low time-to-first-byte.

use std::time::Duration;

use async_trait::async_trait;
use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};
use serde::Serialize;

use crate::audio::{Audio, AudioFormat, estimate_word_timings};
use crate::error::{Error, Result};
use crate::types::{AudioStream, Gender, SynthesisRequest, TtsProvider, VoiceInfo};

const DEFAULT_BASE_URL: &str = "https://api.deepgram.com/v1";
const DEFAULT_VOICE: &str = "aura-2-thalia-en";

/// Popular Deepgram Aura-2 voices (`(model_id, display_name, locale, gender)`).
const AURA2_VOICES: &[(&str, &str, &str, Gender)] = &[
    (
        "aura-2-thalia-en",
        "Thalia (Aura-2)",
        "en-US",
        Gender::Female,
    ),
    (
        "aura-2-andromeda-en",
        "Andromeda (Aura-2)",
        "en-US",
        Gender::Female,
    ),
    (
        "aura-2-helena-en",
        "Helena (Aura-2)",
        "en-US",
        Gender::Female,
    ),
    ("aura-2-apollo-en", "Apollo (Aura-2)", "en-US", Gender::Male),
    ("aura-2-arcas-en", "Arcas (Aura-2)", "en-US", Gender::Male),
    ("aura-2-aries-en", "Aries (Aura-2)", "en-US", Gender::Male),
    ("aura-2-orion-en", "Orion (Aura-2)", "en-US", Gender::Male),
    ("aura-2-luna-en", "Luna (Aura-2)", "en-US", Gender::Female),
    (
        "aura-2-athena-en",
        "Athena (Aura-2)",
        "en-GB",
        Gender::Female,
    ),
    ("aura-2-helios-en", "Helios (Aura-2)", "en-GB", Gender::Male),
    (
        "aura-2-viktoria-de",
        "Viktoria (Aura-2)",
        "de-DE",
        Gender::Female,
    ),
    ("aura-2-julius-de", "Julius (Aura-2)", "de-DE", Gender::Male),
];

/// Deepgram Aura-2 streaming TTS provider (`DEEPGRAM_API_KEY`).
#[derive(Debug, Clone)]
pub struct DeepgramProvider {
    client: Client,
    api_key: SecretString,
    base_url: String,
    default_voice: String,
}

impl DeepgramProvider {
    /// Creates a Deepgram TTS provider with an explicit API key.
    #[must_use]
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            client: super::default_http_client(),
            api_key: SecretString::from(api_key.into()),
            base_url: DEFAULT_BASE_URL.to_string(),
            default_voice: DEFAULT_VOICE.to_string(),
        }
    }

    /// Sets custom connect and per-read timeouts for HTTP requests.
    #[must_use]
    pub fn with_timeouts(mut self, connect_timeout: Duration, read_timeout: Duration) -> Self {
        self.client = super::build_http_client(connect_timeout, read_timeout);
        self
    }

    /// Creates a provider reading `DEEPGRAM_API_KEY` from the environment.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("DEEPGRAM_API_KEY")
            .map_err(|_| Error::MissingApiKey("DEEPGRAM_API_KEY is not set".into()))?;
        if key.trim().is_empty() {
            return Err(Error::MissingApiKey("DEEPGRAM_API_KEY is empty".into()));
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
                super::check_env_key("DEEPGRAM_API_KEY", DEFAULT_BASE_URL, base_url.as_deref())?;
                Self::from_env()?
            }
        };
        Ok(match base_url {
            Some(url) => provider.with_base_url(url),
            None => provider,
        })
    }

    /// Sets the default Deepgram voice model (e.g. `"aura-2-thalia-en"`, `"aura-2-orion-en"`).
    #[must_use]
    pub fn with_default_voice(mut self, voice_model: impl Into<String>) -> Self {
        self.default_voice = voice_model.into();
        self
    }

    /// Overrides the API base URL.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    fn speak_url(&self, voice: &str) -> Result<String> {
        let mut parsed = url::Url::parse(&format!("{}/speak", self.base_url))
            .map_err(|e| Error::InvalidInput(format!("invalid Deepgram base_url: {e}")))?;
        parsed
            .query_pairs_mut()
            .append_pair("model", voice)
            .append_pair("encoding", "linear16")
            .append_pair("sample_rate", "24000")
            .append_pair("container", "none");
        Ok(parsed.to_string())
    }

    async fn send_request(&self, req: &SynthesisRequest) -> Result<reqwest::Response> {
        if req.text.trim().is_empty() {
            return Err(Error::InvalidInput("text must not be empty".into()));
        }
        let voice = req.voice.as_deref().unwrap_or(&self.default_voice);
        let url = self.speak_url(voice)?;

        #[derive(Serialize)]
        struct Body<'a> {
            text: &'a str,
        }

        let resp = self
            .client
            .post(&url)
            .header(
                "Authorization",
                format!("Token {}", self.api_key.expose_secret()),
            )
            .json(&Body { text: &req.text })
            .send()
            .await?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(Error::Provider {
                provider: "deepgram",
                message: format!("HTTP {status}: {text}"),
            });
        }
        Ok(resp)
    }
}

#[async_trait]
impl TtsProvider for DeepgramProvider {
    fn id(&self) -> &'static str {
        "deepgram"
    }

    fn cache_discriminator(&self) -> String {
        format!("deepgram:{}:{}", self.base_url, self.default_voice)
    }

    async fn synthesize(&self, req: &SynthesisRequest) -> Result<Audio> {
        let resp = self.send_request(req).await?;
        let ct = super::content_type_essence(&resp);
        let bytes = resp.bytes().await?;
        let mut audio = super::decode_pcm_or_container(
            "deepgram",
            ct.as_deref(),
            &bytes,
            AudioFormat::PCM_24KHZ_MONO,
        )?;
        audio.timings = estimate_word_timings(&req.text, audio.duration_ms());
        if let Some(target) = req.format {
            audio = audio.convert_format(target);
        }
        Ok(audio)
    }

    async fn synthesize_stream(&self, req: &SynthesisRequest) -> Result<AudioStream> {
        let resp = self.send_request(req).await?;
        super::pcm_response_to_stream(resp, "deepgram", AudioFormat::PCM_24KHZ_MONO, req.format)
            .await
    }

    async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
        Ok(AURA2_VOICES
            .iter()
            .map(|(id, name, locale, gender)| VoiceInfo {
                id: (*id).to_string(),
                name: (*name).to_string(),
                locale: Some((*locale).to_string()),
                gender: *gender,
                provider: "deepgram".to_string(),
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_speak_url_with_linear16_params() {
        let p = DeepgramProvider::new("test-key");
        let url = p.speak_url("aura-2-orion-en").unwrap();
        assert_eq!(
            url,
            "https://api.deepgram.com/v1/speak?model=aura-2-orion-en&encoding=linear16&sample_rate=24000&container=none"
        );
    }
}
