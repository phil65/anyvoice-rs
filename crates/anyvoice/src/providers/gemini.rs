//! Google Gemini Text-to-Speech provider (`gemini-2.5-flash-preview-tts`, `gemini-2.5-pro-preview-tts`).
//!
//! Uses the standard Gemini REST `generateContent` endpoint with `responseModalities: ["AUDIO"]`,
//! supports natural-language style directions via `SynthesisRequest::instructions`, and decodes
//! the returned 24 kHz 16-bit mono PCM directly with zero transcoding overhead.

use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};

use crate::audio::{Audio, AudioFormat, estimate_word_timings};
use crate::error::{Error, Result};
use crate::types::{Gender, SynthesisRequest, TtsProvider, VoiceInfo};

const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// `generateContent` answers only when the whole clip is ready, which takes minutes for long texts.
const DEFAULT_READ_TIMEOUT: Duration = Duration::from_mins(10);
const DEFAULT_MODEL: &str = "gemini-2.5-flash-preview-tts";
const DEFAULT_VOICE: &str = "Kore";

/// Prebuilt Gemini TTS voices (`(name, gender)`).
const GEMINI_VOICES: &[(&str, Gender)] = &[
    ("Zephyr", Gender::Female),
    ("Puck", Gender::Male),
    ("Charon", Gender::Male),
    ("Kore", Gender::Female),
    ("Fenrir", Gender::Male),
    ("Leda", Gender::Female),
    ("Orus", Gender::Male),
    ("Aoede", Gender::Female),
    ("Callirrhoe", Gender::Female),
    ("Autonoe", Gender::Female),
    ("Enceladus", Gender::Male),
    ("Iapetus", Gender::Male),
    ("Umbriel", Gender::Male),
    ("Algieba", Gender::Male),
    ("Despina", Gender::Female),
    ("Erinome", Gender::Female),
    ("Algenib", Gender::Male),
    ("Rasalgethi", Gender::Male),
    ("Laomedeia", Gender::Female),
    ("Achernar", Gender::Female),
    ("Alnilam", Gender::Male),
    ("Schedar", Gender::Male),
    ("Gacrux", Gender::Female),
    ("Pulcherrima", Gender::Female),
    ("Achird", Gender::Male),
    ("Zubenelgenubi", Gender::Male),
    ("Vindemiatrix", Gender::Female),
    ("Sadachbia", Gender::Male),
    ("Sadaltager", Gender::Male),
    ("Sulafat", Gender::Female),
];

/// Google Gemini Text-to-Speech provider (`GEMINI_API_KEY` or `GOOGLE_API_KEY`).
#[derive(Debug, Clone)]
pub struct GeminiProvider {
    client: Client,
    api_key: SecretString,
    base_url: String,
    model: String,
    default_voice: String,
    language_code: Option<String>,
}

impl GeminiProvider {
    /// Creates a Gemini TTS provider with an explicit API key.
    #[must_use]
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            client: super::build_http_client(super::DEFAULT_CONNECT_TIMEOUT, DEFAULT_READ_TIMEOUT),
            api_key: SecretString::from(api_key.into()),
            base_url: DEFAULT_BASE_URL.to_string(),
            model: DEFAULT_MODEL.to_string(),
            default_voice: DEFAULT_VOICE.to_string(),
            language_code: None,
        }
    }

    /// Sets custom connect and per-read timeouts for HTTP requests.
    #[must_use]
    pub fn with_timeouts(mut self, connect_timeout: Duration, read_timeout: Duration) -> Self {
        self.client = super::build_http_client(connect_timeout, read_timeout);
        self
    }

    /// Creates a provider reading `GEMINI_API_KEY` (or fallback `GOOGLE_API_KEY`) from the environment.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("GEMINI_API_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("GOOGLE_API_KEY")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
            .ok_or_else(|| {
                Error::MissingApiKey("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set".into())
            })?;
        Ok(Self::new(key))
    }

    /// Creates a provider from optional settings: without `api_key`, the key comes from the
    /// environment as in [`from_env`](Self::from_env), but only for the provider's own server. It is
    /// never sent to a custom `base_url`: that fails with [`Error::MissingApiKey`].
    pub fn configure(api_key: Option<String>, base_url: Option<String>) -> Result<Self> {
        let provider = match api_key {
            Some(key) => Self::new(key),
            None => {
                super::check_env_key("GEMINI_API_KEY", DEFAULT_BASE_URL, base_url.as_deref())?;
                Self::from_env()?
            }
        };
        Ok(match base_url {
            Some(url) => provider.with_base_url(url),
            None => provider,
        })
    }

    /// Sets the Gemini TTS model (`gemini-2.5-flash-preview-tts`, `gemini-2.5-pro-preview-tts`, ...).
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Sets the default prebuilt Gemini voice name (e.g. `"Kore"`, `"Puck"`, `"Fenrir"`).
    #[must_use]
    pub fn with_default_voice(mut self, voice: impl Into<String>) -> Self {
        self.default_voice = voice.into();
        self
    }

    /// Sets an optional BCP-47 language code hint (e.g. `"en-US"`, `"de-DE"`).
    #[must_use]
    pub fn with_language_code(mut self, lang: impl Into<String>) -> Self {
        self.language_code = Some(lang.into());
        self
    }

    /// Overrides the Gemini API base URL.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }
}

#[async_trait]
impl TtsProvider for GeminiProvider {
    fn id(&self) -> &'static str {
        "gemini"
    }

    fn cache_discriminator(&self) -> String {
        format!(
            "gemini:{}:{}:{}:{}",
            self.base_url,
            self.model,
            self.default_voice,
            self.language_code.as_deref().unwrap_or("")
        )
    }

    async fn synthesize(&self, req: &SynthesisRequest) -> Result<Audio> {
        if req.text.trim().is_empty() {
            return Err(Error::InvalidInput("text must not be empty".into()));
        }

        let prompt = match req.instructions.as_deref() {
            Some(inst) if !inst.trim().is_empty() => format!("{}:\n{}", inst.trim(), req.text),
            _ => req.text.clone(),
        };
        let voice_name = req.voice.as_deref().unwrap_or(&self.default_voice);
        let url = format!("{}/models/{}:generateContent", self.base_url, self.model);

        #[derive(Serialize)]
        struct Body<'a> {
            contents: [Content<'a>; 1],
            #[serde(rename = "generationConfig")]
            generation_config: GenerationConfig<'a>,
        }
        #[derive(Serialize)]
        struct Content<'a> {
            parts: [Part<'a>; 1],
        }
        #[derive(Serialize)]
        struct Part<'a> {
            text: &'a str,
        }
        #[derive(Serialize)]
        struct GenerationConfig<'a> {
            #[serde(rename = "responseModalities")]
            response_modalities: [&'static str; 1],
            #[serde(rename = "speechConfig")]
            speech_config: SpeechConfig<'a>,
        }
        #[derive(Serialize)]
        struct SpeechConfig<'a> {
            #[serde(rename = "languageCode", skip_serializing_if = "Option::is_none")]
            language_code: Option<&'a str>,
            #[serde(rename = "voiceConfig")]
            voice_config: VoiceConfig<'a>,
        }
        #[derive(Serialize)]
        struct VoiceConfig<'a> {
            #[serde(rename = "prebuiltVoiceConfig")]
            prebuilt_voice_config: PrebuiltVoiceConfig<'a>,
        }
        #[derive(Serialize)]
        struct PrebuiltVoiceConfig<'a> {
            #[serde(rename = "voiceName")]
            voice_name: &'a str,
        }

        let body = Body {
            contents: [Content {
                parts: [Part { text: &prompt }],
            }],
            generation_config: GenerationConfig {
                response_modalities: ["AUDIO"],
                speech_config: SpeechConfig {
                    language_code: self.language_code.as_deref(),
                    voice_config: VoiceConfig {
                        prebuilt_voice_config: PrebuiltVoiceConfig { voice_name },
                    },
                },
            },
        };

        let resp = self
            .client
            .post(&url)
            .header("x-goog-api-key", self.api_key.expose_secret())
            .json(&body)
            .send()
            .await?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(Error::Provider {
                provider: "gemini",
                message: format!("HTTP {status}: {text}"),
            });
        }

        #[derive(Deserialize)]
        struct Resp {
            #[serde(default)]
            candidates: Vec<Candidate>,
        }
        #[derive(Deserialize)]
        struct Candidate {
            content: Option<RespContent>,
        }
        #[derive(Deserialize)]
        struct RespContent {
            #[serde(default)]
            parts: Vec<RespPart>,
        }
        #[derive(Deserialize)]
        struct RespPart {
            #[serde(rename = "inlineData")]
            inline_data: Option<InlineData>,
        }
        #[derive(Deserialize)]
        struct InlineData {
            #[serde(rename = "mimeType", default)]
            mime_type: String,
            data: String,
        }

        let parsed: Resp = resp.json().await?;
        let inline = parsed
            .candidates
            .into_iter()
            .filter_map(|c| c.content)
            .flat_map(|c| c.parts)
            .find_map(|p| p.inline_data)
            .ok_or_else(|| Error::Provider {
                provider: "gemini",
                message: "Gemini response contained no inlineData audio part".into(),
            })?;

        let raw = BASE64
            .decode(inline.data.trim())
            .map_err(|e| Error::Codec(format!("invalid Gemini base64 audio: {e}")))?;
        let format = parse_pcm_mime_format(&inline.mime_type);
        let mut audio = Audio::from_pcm_le(&raw, format);
        if audio.is_empty() {
            return Err(Error::Provider {
                provider: "gemini",
                message: "empty audio response".into(),
            });
        }
        audio.timings = estimate_word_timings(&req.text, audio.duration_ms());
        if let Some(target) = req.format {
            audio = audio.convert_format(target);
        }
        Ok(audio)
    }

    async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
        Ok(GEMINI_VOICES
            .iter()
            .map(|(name, gender)| VoiceInfo {
                id: (*name).to_string(),
                name: (*name).to_string(),
                locale: self.language_code.clone(),
                gender: *gender,
                provider: "gemini".to_string(),
            })
            .collect())
    }
}

/// Parses `audio/L16;codec=pcm;rate=24000` (and optional `channels=N`) into an [`AudioFormat`].
fn parse_pcm_mime_format(mime: &str) -> AudioFormat {
    let mut sample_rate = 24_000u32;
    let mut channels = 1u16;
    for part in mime.split(';') {
        if let Some((k, v)) = part.trim().split_once('=') {
            if k.eq_ignore_ascii_case("rate")
                && let Ok(r) = v.trim().parse::<u32>()
                && r > 0
            {
                sample_rate = r;
            } else if k.eq_ignore_ascii_case("channels")
                && let Ok(c) = v.trim().parse::<u16>()
                && c > 0
            {
                channels = c;
            }
        }
    }
    AudioFormat::new(sample_rate, channels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pcm_mime_parameters() {
        assert_eq!(
            parse_pcm_mime_format("audio/L16;codec=pcm;rate=24000"),
            AudioFormat::new(24_000, 1)
        );
        assert_eq!(
            parse_pcm_mime_format("audio/pcm; rate=16000; channels=2"),
            AudioFormat::new(16_000, 2)
        );
        assert_eq!(parse_pcm_mime_format(""), AudioFormat::PCM_24KHZ_MONO);
    }

    #[tokio::test(start_paused = true)]
    async fn waits_longer_than_a_minute_for_the_whole_clip() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let provider = GeminiProvider::new("key")
            .with_base_url(format!("http://{}", listener.local_addr().unwrap()));
        let request = SynthesisRequest::new("a long text");
        // Nobody answers; the paused clock jumps to the first timeout.
        let result =
            tokio::time::timeout(Duration::from_mins(5), provider.synthesize(&request)).await;
        assert!(result.is_err(), "gave up early: {result:?}");
    }
}
