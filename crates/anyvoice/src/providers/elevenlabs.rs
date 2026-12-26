//! ElevenLabs Text-to-Speech streaming provider.

use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};

use crate::audio::{Audio, AudioFormat, WordTiming, estimate_word_timings};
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
            client: super::default_http_client(),
            api_key: SecretString::from(api_key.into()),
            base_url: DEFAULT_BASE_URL.to_string(),
            model_id: DEFAULT_MODEL.to_string(),
            default_voice: DEFAULT_VOICE_ID.to_string(),
        }
    }

    /// Sets custom connect and per-read timeouts for HTTP requests.
    #[must_use]
    pub fn with_timeouts(mut self, connect_timeout: Duration, read_timeout: Duration) -> Self {
        self.client = super::build_http_client(connect_timeout, read_timeout);
        self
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
        operation: &str,
    ) -> Result<reqwest::Response> {
        if req.text.trim().is_empty() {
            return Err(Error::InvalidInput("text must not be empty".into()));
        }
        let voice = req.voice.as_deref().unwrap_or(&self.default_voice);
        let mut url = super::endpoint(&self.base_url, &["text-to-speech", voice, operation])?;
        url.query_pairs_mut()
            .append_pair("output_format", "pcm_24000");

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
            .post(url)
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

        let resp = self.send_request(req, "with-timestamps").await?;
        let parsed: WithTimestampsResp = resp.json().await?;
        let bytes = BASE64
            .decode(parsed.audio_base64.trim())
            .map_err(|e| Error::Codec(format!("invalid ElevenLabs base64 audio: {e}")))?;

        let mut audio = Audio::from_pcm_le(&bytes, AudioFormat::PCM_24KHZ_MONO);
        if audio.is_empty() {
            return Err(Error::Provider {
                provider: "elevenlabs",
                message: "empty audio response".into(),
            });
        }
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
        let resp = self.send_request(req, "stream").await?;
        super::pcm_response_to_stream(resp, "elevenlabs", AudioFormat::PCM_24KHZ_MONO, req.format)
            .await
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
            #[serde(default)]
            verified_languages: Option<Vec<VerifiedLanguage>>,
        }
        #[derive(Deserialize)]
        struct VerifiedLanguage {
            language: String,
            #[serde(default)]
            locale: Option<String>,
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
                // The voice's own language; the others that it speaks don't count
                let language = v.labels.get("language").cloned();
                let locale = v
                    .verified_languages
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|verified| language.as_ref().is_none_or(|l| *l == verified.language))
                    .find_map(|verified| verified.locale);
                VoiceInfo {
                    id: v.voice_id,
                    name: v.name,
                    locale: locale.or(language),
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

    #[tokio::test]
    async fn locale_of_a_voice_is_its_language_not_the_accent() {
        use std::io::{Read, Write};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = stream.read(&mut [0u8; 2048]);
            let body = serde_json::json!({"voices": [
                {
                    "voice_id": "verified",
                    "name": "",
                    "labels": {"accent": "british", "language": "en"},
                    "verified_languages": [
                        {"language": "de", "model_id": "m", "locale": "de-DE"},
                        {"language": "en", "model_id": "m", "locale": "en-GB"},
                    ],
                },
                {"voice_id": "label", "name": "", "labels": {"accent": "berlin", "language": "de"}},
                {
                    "voice_id": "unknown",
                    "name": "",
                    "labels": {"accent": "american"},
                    "verified_languages": null,
                },
            ]})
            .to_string();
            let answer = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(answer.as_bytes()).unwrap();
        });
        let provider = ElevenLabsProvider::new("key").with_base_url(format!("http://{addr}"));
        let voices = provider.list_voices().await.unwrap();
        let locales: Vec<_> = voices.iter().map(|v| v.locale.as_deref()).collect();
        assert_eq!(locales, [Some("en-GB"), Some("de"), None]);
    }
}
