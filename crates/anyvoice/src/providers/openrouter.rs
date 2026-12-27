//! OpenRouter Text-to-Speech provider (`POST /api/v1/audio/speech`).
//!
//! Thin preset over [`OpenAiProvider`] targeting `https://openrouter.ai/api/v1` with SSE
//! streaming and native word timestamps enabled (automatically falling back to raw PCM when a
//! model does not support SSE) plus speech model / voice discovery via `/models?output_modalities=speech`.

use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::audio::Audio;
use crate::error::{Error, Result};
use crate::providers::openai::OpenAiProvider;
use crate::types::{AudioStream, Gender, SynthesisRequest, TtsProvider, VoiceInfo};

const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";
const DEFAULT_MODEL: &str = "hexgrad/kokoro-82m";
const DEFAULT_VOICE: &str = "af_heart";
const APP_URL: &str = "https://github.com/phil65/anyvoice-rs";
const APP_TITLE: &str = "anyvoice";

/// Summary of a speech-capable model returned by OpenRouter's `/models` endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenRouterModel {
    /// Model identifier (e.g. `"hexgrad/kokoro-82m"`, `"elevenlabs/eleven-flash-v2.5"`).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Number of voices advertised in `supported_voices` (`0` if the model needs no voice).
    pub voice_count: usize,
}

/// OpenRouter Text-to-Speech provider supporting 40+ speech models behind one API key.
#[derive(Debug, Clone)]
pub struct OpenRouterProvider {
    inner: OpenAiProvider,
}

impl OpenRouterProvider {
    /// Creates an OpenRouter provider using an explicit API key.
    #[must_use]
    pub fn new(api_key: impl Into<String>) -> Self {
        let inner = OpenAiProvider::new(api_key)
            .with_provider_id("openrouter")
            .with_base_url(DEFAULT_BASE_URL)
            .with_model(DEFAULT_MODEL)
            .with_default_voice(DEFAULT_VOICE)
            .with_sse(true)
            .with_word_timestamps(true);
        Self { inner }.with_app(APP_URL, APP_TITLE)
    }

    /// Names the app that `OpenRouter`'s activity page shows for the requests (default: anyvoice).
    ///
    /// The URL is the app's identity there, the title what is shown. Text that can't be sent as a
    /// header is left out.
    #[must_use]
    pub fn with_app(mut self, url: &str, title: &str) -> Self {
        self.inner = self
            .inner
            .with_header("http-referer", url)
            .with_header("x-openrouter-title", title);
        self
    }

    /// Creates a provider reading `OPENROUTER_API_KEY` from the environment.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("OPENROUTER_API_KEY")
            .map_err(|_| Error::MissingApiKey("OPENROUTER_API_KEY is not set".into()))?;
        if key.trim().is_empty() {
            return Err(Error::MissingApiKey("OPENROUTER_API_KEY is empty".into()));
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
                super::check_env_key("OPENROUTER_API_KEY", DEFAULT_BASE_URL, base_url.as_deref())?;
                Self::from_env()?
            }
        };
        Ok(match base_url {
            Some(url) => provider.with_base_url(url),
            None => provider,
        })
    }

    /// Sets the OpenRouter speech model ID (default `"hexgrad/kokoro-82m"`).
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.inner = self.inner.with_model(model);
        self
    }

    /// Sets the default voice name (default `"af_heart"`).
    #[must_use]
    pub fn with_default_voice(mut self, voice: impl Into<String>) -> Self {
        self.inner = self.inner.with_default_voice(voice);
        self
    }

    /// Overrides the API base URL (default `"https://openrouter.ai/api/v1"`).
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.inner = self.inner.with_base_url(base_url);
        self
    }

    /// Sets custom connect and per-read timeouts for HTTP requests.
    #[must_use]
    pub fn with_timeouts(mut self, connect_timeout: Duration, read_timeout: Duration) -> Self {
        self.inner = self.inner.with_timeouts(connect_timeout, read_timeout);
        self
    }

    /// Sets OpenRouter provider routing preferences (sent as the top-level `"provider"` JSON field).
    #[must_use]
    pub fn with_provider_routing(mut self, routing: Value) -> Self {
        self.inner = self.inner.with_extra_body_field("provider", routing);
        self
    }

    async fn fetch_speech_models_json(&self) -> Result<String> {
        let url = format!("{}/models?output_modalities=speech", self.inner.base_url());
        let resp = self.inner.client().get(&url).send().await?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(Error::Provider {
                provider: "openrouter",
                message: format!("HTTP {status}: {text}"),
            });
        }
        Ok(resp.text().await?)
    }

    /// Lists all speech-capable models available on OpenRouter along with their voice counts.
    pub async fn list_models(&self) -> Result<Vec<OpenRouterModel>> {
        let body = self.fetch_speech_models_json().await?;
        parse_models_json(&body)
    }
}

#[derive(Deserialize)]
struct ModelsResponse {
    #[serde(default)]
    data: Vec<RawModel>,
}

#[derive(Deserialize)]
struct RawModel {
    id: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    supported_voices: Option<Vec<String>>,
}

fn parse_models_response(json: &str) -> Result<ModelsResponse> {
    serde_json::from_str(json).map_err(|e| Error::Provider {
        provider: "openrouter",
        message: format!("failed to parse models response: {e}"),
    })
}

fn parse_models_json(json: &str) -> Result<Vec<OpenRouterModel>> {
    let parsed = parse_models_response(json)?;
    Ok(parsed
        .data
        .into_iter()
        .map(|m| {
            let voice_count = m.supported_voices.as_ref().map_or(0, Vec::len);
            let name = m.name.unwrap_or_else(|| m.id.clone());
            OpenRouterModel {
                id: m.id,
                name,
                voice_count,
            }
        })
        .collect())
}

fn parse_voices_for_model(json: &str, model: &str) -> Result<Vec<VoiceInfo>> {
    let parsed = parse_models_response(json)?;
    let entry = parsed
        .data
        .into_iter()
        .find(|m| m.id == model)
        .ok_or_else(|| Error::InvalidInput(format!("unknown OpenRouter speech model: {model}")))?;

    let voices = entry.supported_voices.unwrap_or_default();
    Ok(voices
        .into_iter()
        .map(|id| VoiceInfo {
            name: id.clone(),
            id,
            locale: None,
            gender: Gender::Unknown,
            provider: "openrouter".to_string(),
        })
        .collect())
}

#[async_trait]
impl TtsProvider for OpenRouterProvider {
    fn id(&self) -> &'static str {
        "openrouter"
    }

    fn cache_discriminator(&self) -> String {
        self.inner.cache_discriminator()
    }

    async fn synthesize(&self, req: &SynthesisRequest) -> Result<Audio> {
        self.inner.synthesize(req).await
    }

    async fn synthesize_stream(&self, req: &SynthesisRequest) -> Result<AudioStream> {
        self.inner.synthesize_stream(req).await
    }

    async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
        let body = self.fetch_speech_models_json().await?;
        parse_voices_for_model(&body, self.inner.model())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODELS_FIXTURE: &str = r#"{
        "data": [
            {
                "id": "elevenlabs/eleven-flash-v2.5",
                "name": "ElevenLabs: Eleven Flash v2.5",
                "description": "Fast TTS",
                "supported_voices": ["george", "sarah"],
                "pricing": {"prompt": "0.00004", "completion": "0"}
            },
            {
                "id": "hexgrad/kokoro-82m",
                "name": "Kokoro 82M",
                "supported_voices": ["af_heart", "am_adam"]
            },
            {
                "id": "example/voiceless-tts",
                "name": "Voiceless TTS"
            }
        ]
    }"#;

    #[test]
    fn parses_voices_for_known_and_unknown_models() {
        let voices =
            parse_voices_for_model(MODELS_FIXTURE, "elevenlabs/eleven-flash-v2.5").unwrap();
        assert_eq!(voices.len(), 2);
        assert_eq!(voices[0].id, "george");
        assert_eq!(voices[0].name, "george");
        assert_eq!(voices[0].locale, None);
        assert_eq!(voices[0].gender, Gender::Unknown);
        assert_eq!(voices[0].provider, "openrouter");
        assert_eq!(voices[1].id, "sarah");

        let empty = parse_voices_for_model(MODELS_FIXTURE, "example/voiceless-tts").unwrap();
        assert!(empty.is_empty());

        let err = parse_voices_for_model(MODELS_FIXTURE, "missing/model").unwrap_err();
        match err {
            Error::InvalidInput(msg) => assert!(msg.contains("missing/model")),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn parses_speech_models_list() {
        let models = parse_models_json(MODELS_FIXTURE).unwrap();
        assert_eq!(models.len(), 3);
        assert_eq!(
            models[0],
            OpenRouterModel {
                id: "elevenlabs/eleven-flash-v2.5".into(),
                name: "ElevenLabs: Eleven Flash v2.5".into(),
                voice_count: 2,
            }
        );
        assert_eq!(models[2].voice_count, 0);
    }

    #[tokio::test]
    async fn requests_name_the_app() {
        use std::io::{Read, Write};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            listener
                .incoming()
                .take(2)
                .map(|stream| {
                    let mut stream = stream.unwrap();
                    let mut head = Vec::new();
                    let mut byte = [0u8; 1];
                    while !head.ends_with(b"\r\n\r\n") {
                        stream.read_exact(&mut byte).unwrap();
                        head.push(byte[0]);
                    }
                    let _ = stream.write_all(
                        b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                    String::from_utf8(head).unwrap().to_ascii_lowercase()
                })
                .collect::<Vec<_>>()
        });
        let ours = OpenRouterProvider::new("key").with_base_url(url);
        let theirs = ours.clone().with_app("https://app.test", "Theirs");
        let request = SynthesisRequest::new("hi");
        assert!(ours.synthesize(&request).await.is_err());
        assert!(theirs.synthesize(&request).await.is_err());
        let heads = server.join().unwrap();
        assert!(heads[0].contains("http-referer: https://github.com/phil65/anyvoice-rs\r\n"));
        assert!(heads[0].contains("x-openrouter-title: anyvoice\r\n"));
        assert!(heads[1].contains("http-referer: https://app.test\r\n"));
        assert!(heads[1].contains("x-openrouter-title: theirs\r\n"));
    }

    #[test]
    fn provider_defaults_and_cache_discriminator() {
        let p = OpenRouterProvider::new("sk-or-test");
        assert_eq!(p.id(), "openrouter");
        assert_eq!(
            p.cache_discriminator(),
            "openrouter:https://openrouter.ai/api/v1:hexgrad/kokoro-82m:af_heart:word-timestamps"
        );

        let routed = p.with_provider_routing(serde_json::json!({"order": ["deepinfra"]}));
        assert!(routed.cache_discriminator().starts_with("openrouter:"));
        assert!(routed.cache_discriminator().contains("deepinfra"));
    }
}
