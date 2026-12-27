//! OpenAI and OpenAI-compatible (`/v1/audio/speech`) TTS provider.
//!
//! Works with OpenAI (`gpt-4o-mini-tts`, `tts-1`, `tts-1-hd`) as well as OpenAI-compatible
//! servers such as OpenRouter, Kokoro-FastAPI, Speaches, and OpenedAI Speech via `with_base_url`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use futures::StreamExt;
use reqwest::header::HeaderMap;
#[cfg(feature = "openrouter")]
use reqwest::header::{HeaderName, HeaderValue};
use reqwest::{Client, StatusCode};
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::audio::{Audio, AudioChunk, AudioFormat, WordTiming, estimate_word_timings};
use crate::error::{Error, Result};
use crate::providers::pcm_delta_to_samples;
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

/// How the audio is asked for, the simplest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Framing {
    Raw,
    Sse,
    SseWithWordTimes,
}

impl Framing {
    /// What to try next after an error that says that the model doesn't support this.
    ///
    /// OpenRouter's docs give the text for `stream_format`, but not for `timestamp_granularities`,
    /// so any text of that kind leads to the next simpler request.
    fn fallback(self, status: StatusCode, body: &str) -> Option<Self> {
        let body = body.to_ascii_lowercase();
        if status != StatusCode::NOT_FOUND || self == Self::Raw {
            None
        } else if body.contains("stream_format") {
            Some(Self::Raw)
        } else if body.contains("timestamp_granularities")
            || body.contains("no endpoints found that support")
        {
            Some(match self {
                Self::SseWithWordTimes => Self::Sse,
                _ => Self::Raw,
            })
        } else {
            None
        }
    }
}

/// OpenAI / OpenAI-compatible Text-to-Speech provider.
#[derive(Debug, Clone)]
pub struct OpenAiProvider {
    client: Client,
    api_key: SecretString,
    provider_id: &'static str,
    base_url: String,
    model: String,
    default_voice: String,
    sse: bool,
    word_timestamps: bool,
    extra_body: Map<String, Value>,
    /// Sent with each speech request
    headers: HeaderMap,
    /// The models that turned out to support less than what is asked for
    known_limits: Arc<Mutex<HashMap<String, Framing>>>,
}

impl OpenAiProvider {
    /// Creates a provider using an explicit API key.
    #[must_use]
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            client: super::default_http_client(),
            api_key: SecretString::from(api_key.into()),
            provider_id: "openai",
            base_url: DEFAULT_BASE_URL.to_string(),
            model: DEFAULT_MODEL.to_string(),
            default_voice: DEFAULT_VOICE.to_string(),
            sse: false,
            word_timestamps: false,
            extra_body: Map::new(),
            headers: HeaderMap::new(),
            known_limits: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Sets custom connect and per-read timeouts for HTTP requests.
    #[must_use]
    pub fn with_timeouts(mut self, connect_timeout: Duration, read_timeout: Duration) -> Self {
        self.client = super::build_http_client(connect_timeout, read_timeout);
        self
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

    /// Creates a provider from optional settings: without `api_key`, the key comes from
    /// `OPENAI_API_KEY`, but only for OpenAI's own server. It is never sent to a custom `base_url`:
    /// such a server gets the placeholder `"local"`, as local ones need no key.
    pub fn configure(api_key: Option<String>, base_url: Option<String>) -> Result<Self> {
        let provider = match api_key {
            Some(key) => Self::new(key),
            None if super::is_own_api(DEFAULT_BASE_URL, base_url.as_deref()) => Self::from_env()?,
            None => Self::new("local"),
        };
        Ok(match base_url {
            Some(url) => provider.with_base_url(url),
            None => provider,
        })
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

    /// Enables or disables SSE streaming (`stream_format: "sse"`, default `false`).
    #[must_use]
    pub fn with_sse(mut self, enabled: bool) -> Self {
        self.sse = enabled;
        self
    }

    /// Enables or disables native word-level timestamps (`timestamp_granularities: ["word"]`,
    /// default `false`). Only sent when SSE streaming is also active.
    #[must_use]
    pub fn with_word_timestamps(mut self, enabled: bool) -> Self {
        self.word_timestamps = enabled;
        self
    }

    /// Sets additional top-level JSON fields merged into every `/audio/speech` request body.
    #[must_use]
    pub fn with_extra_body(mut self, extra: Map<String, Value>) -> Self {
        self.extra_body = extra;
        self
    }

    #[cfg(any(feature = "openrouter", test))]
    #[must_use]
    pub(crate) fn with_provider_id(mut self, provider_id: &'static str) -> Self {
        self.provider_id = provider_id;
        self
    }

    #[cfg(feature = "openrouter")]
    #[must_use]
    pub(crate) fn with_extra_body_field(mut self, key: impl Into<String>, value: Value) -> Self {
        self.extra_body.insert(key.into(), value);
        self
    }

    /// Sends the header with each speech request; a value that can't be one is left out.
    #[cfg(feature = "openrouter")]
    #[must_use]
    pub(crate) fn with_header(mut self, name: &'static str, value: &str) -> Self {
        let name = HeaderName::from_static(name);
        match HeaderValue::from_str(value) {
            Ok(value) => self.headers.insert(name, value),
            Err(_) => self.headers.remove(name),
        };
        self
    }

    #[cfg(feature = "openrouter")]
    pub(crate) fn client(&self) -> &Client {
        &self.client
    }

    #[cfg(feature = "openrouter")]
    pub(crate) fn base_url(&self) -> &str {
        &self.base_url
    }

    #[cfg(feature = "openrouter")]
    pub(crate) fn model(&self) -> &str {
        &self.model
    }

    /// What to ask the model for: what is configured, or less if it is known not to support that.
    fn framing(&self) -> Framing {
        let configured = match (self.sse, self.word_timestamps) {
            (false, _) => Framing::Raw,
            (true, false) => Framing::Sse,
            (true, true) => Framing::SseWithWordTimes,
        };
        self.known_limits
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&self.model)
            .map_or(configured, |&limit| configured.min(limit))
    }

    fn remember_limit(&self, limit: Framing) {
        self.known_limits
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(self.model.clone(), limit);
    }

    fn build_request_body(&self, req: &SynthesisRequest, framing: Framing) -> Value {
        let voice = req.voice.as_deref().unwrap_or(&self.default_voice);
        let speed = req.speed.map(|s| s.clamp(0.25, 4.0));

        let mut body = Map::new();
        body.insert("model".into(), Value::String(self.model.clone()));
        body.insert("input".into(), Value::String(req.text.clone()));
        body.insert("voice".into(), Value::String(voice.to_string()));
        body.insert("response_format".into(), Value::String("pcm".into()));
        if let Some(s) = speed {
            body.insert("speed".into(), serde_json::json!(s));
        }
        if let Some(instr) = req.instructions.as_deref() {
            body.insert("instructions".into(), Value::String(instr.to_string()));
        }
        if framing != Framing::Raw {
            body.insert("stream_format".into(), Value::String("sse".into()));
        }
        if framing == Framing::SseWithWordTimes {
            body.insert(
                "timestamp_granularities".into(),
                serde_json::json!(["word"]),
            );
        }
        for (k, v) in &self.extra_body {
            body.insert(k.clone(), v.clone());
        }
        Value::Object(body)
    }

    async fn post_speech(&self, body: &Value) -> Result<reqwest::Response> {
        let url = format!("{}/audio/speech", self.base_url);
        Ok(self
            .client
            .post(&url)
            .headers(self.headers.clone())
            .bearer_auth(self.api_key.expose_secret())
            .json(body)
            .send()
            .await?)
    }

    async fn send_speech_request(
        &self,
        req: &SynthesisRequest,
    ) -> Result<(reqwest::Response, bool)> {
        if req.text.trim().is_empty() {
            return Err(Error::InvalidInput("text must not be empty".into()));
        }

        let mut framing = self.framing();
        let resp = loop {
            let body = self.build_request_body(req, framing);
            let resp = self.post_speech(&body).await?;
            if resp.status().is_success() {
                break resp;
            }
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            let Some(simpler) = framing.fallback(status, &text) else {
                return Err(Error::Provider {
                    provider: self.provider_id,
                    message: format!("HTTP {status}: {text}"),
                });
            };
            self.remember_limit(simpler);
            framing = simpler;
        };

        // A server that ignores `stream_format` sends raw audio (any content type).
        let resp_is_sse = framing != Framing::Raw
            && resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("text/event-stream"));
        Ok((resp, resp_is_sse))
    }
}

/// Parses `rate` and `channels` parameters from a PCM media type value such as
/// `"audio/pcm;rate=24000;channels=1"`.
///
/// Returns `None` when the media type is not PCM or omits both `rate` and `channels`, so callers
/// can fall back to [`AudioFormat::PCM_24KHZ_MONO`].
fn parse_pcm_media_type(media_type: &str) -> Option<AudioFormat> {
    let mut parts = media_type.split(';');
    let essence = parts.next()?.trim().to_ascii_lowercase();
    // Only little-endian `audio/pcm` (`audio/L16` is big-endian by RFC 2586).
    if essence != "audio/pcm" {
        return None;
    }
    let mut rate: Option<u32> = None;
    let mut channels: Option<u16> = None;
    for param in parts {
        let Some((k, v)) = param.split_once('=') else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim().trim_matches('"');
        match key.as_str() {
            "rate" => {
                if let Ok(r) = val.parse::<u32>()
                    && r > 0
                {
                    rate = Some(r);
                }
            }
            "channels" => {
                if let Ok(c) = val.parse::<u16>()
                    && c > 0
                {
                    channels = Some(c);
                }
            }
            _ => {}
        }
    }
    if rate.is_none() && channels.is_none() {
        return None;
    }
    Some(AudioFormat::new(
        rate.unwrap_or(AudioFormat::PCM_24KHZ_MONO.sample_rate),
        channels.unwrap_or(AudioFormat::PCM_24KHZ_MONO.channels),
    ))
}

fn header_pcm_format(resp: &reqwest::Response, header_name: &str) -> Option<AudioFormat> {
    resp.headers()
        .get(header_name)
        .and_then(|v| v.to_str().ok())
        .and_then(parse_pcm_media_type)
}

fn canonical_json(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = String::from("{");
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push(':');
                out.push_str(&canonical_json(&map[k]));
            }
            out.push('}');
            out
        }
        Value::Array(arr) => {
            let mut out = String::from("[");
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&canonical_json(item));
            }
            out.push(']');
            out
        }
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

#[derive(Deserialize)]
struct SseEvent {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    audio: Option<String>,
    #[serde(default)]
    words: Option<Vec<SseWord>>,
    #[serde(default)]
    media_type: Option<String>,
    #[serde(default)]
    error: Option<Value>,
}

#[derive(Deserialize)]
struct SseWord {
    text: String,
    start: f64,
    end: f64,
}

#[derive(Debug, PartialEq)]
enum ParsedSse {
    Audio(Vec<u8>),
    Timings(Vec<WordTiming>),
    Done { media_type: Option<String> },
    Ignore,
}

fn extract_sse_error_message(error: Option<Value>) -> String {
    match error {
        Some(Value::Object(map)) => map
            .get("message")
            .and_then(Value::as_str)
            .map(ToString::to_string)
            .unwrap_or_else(|| Value::Object(map).to_string()),
        Some(Value::String(s)) => s,
        Some(other) => other.to_string(),
        None => "unknown SSE error".to_string(),
    }
}

fn parse_sse_data_line(json_str: &str, provider: &'static str) -> Result<ParsedSse> {
    let trimmed = json_str.trim();
    if trimmed.is_empty() {
        return Ok(ParsedSse::Ignore);
    }
    // How some compatible servers mark the end
    if trimmed == "[DONE]" {
        return Ok(ParsedSse::Done { media_type: None });
    }
    let invalid = |e: serde_json::Error| Error::Provider {
        provider,
        message: format!("failed to parse SSE event: {e}"),
    };
    let raw: Value = serde_json::from_str(trimmed).map_err(invalid)?;
    let kind = raw.get("type").and_then(Value::as_str).unwrap_or_default();
    let known = matches!(
        kind,
        "error" | "speech.audio.delta" | "speech.timestamps.delta" | "speech.audio.done"
    ) || (kind.is_empty() && raw.get("error").is_some());
    if !known {
        return Ok(ParsedSse::Ignore);
    }
    let ev: SseEvent = serde_json::from_value(raw).map_err(invalid)?;
    if ev.kind == "error" || (ev.kind.is_empty() && ev.error.is_some()) {
        return Err(Error::Provider {
            provider,
            message: extract_sse_error_message(ev.error),
        });
    }
    match ev.kind.as_str() {
        "speech.audio.delta" => {
            if let Some(b64) = ev.audio {
                let bytes = BASE64
                    .decode(b64.trim())
                    .map_err(|e| Error::Codec(format!("invalid SSE audio base64: {e}")))?;
                return Ok(ParsedSse::Audio(bytes));
            }
            Ok(ParsedSse::Ignore)
        }
        "speech.timestamps.delta" => {
            if let Some(words) = ev.words {
                let mut out = Vec::with_capacity(words.len());
                for w in words {
                    let word = w.text.trim();
                    if word.is_empty() {
                        continue;
                    }
                    let start_ms = (w.start.max(0.0) * 1000.0).round() as u64;
                    let end_ms = (w.end.max(0.0) * 1000.0).round() as u64;
                    out.push(WordTiming {
                        text: word.to_string(),
                        offset_ms: start_ms,
                        duration_ms: end_ms.saturating_sub(start_ms),
                        estimated: false,
                    });
                }
                return Ok(ParsedSse::Timings(out));
            }
            Ok(ParsedSse::Ignore)
        }
        "speech.audio.done" => Ok(ParsedSse::Done {
            media_type: ev.media_type,
        }),
        _ => Ok(ParsedSse::Ignore),
    }
}

fn make_chunk(
    samples: Vec<i16>,
    source_format: AudioFormat,
    timings: Vec<WordTiming>,
) -> AudioChunk {
    let mut chunk = AudioChunk::new(samples, source_format);
    chunk.timings = timings;
    chunk
}

/// A chunk without audio carrying word timings that arrived after the last audio delta.
fn trailing_timings_chunk(
    pending: &mut Vec<WordTiming>,
    source_format: AudioFormat,
) -> Option<AudioChunk> {
    if pending.is_empty() {
        return None;
    }
    let mut chunk = AudioChunk::new(Vec::new(), source_format);
    chunk.timings = std::mem::take(pending);
    Some(chunk)
}

#[async_trait]
impl TtsProvider for OpenAiProvider {
    fn id(&self) -> &'static str {
        self.provider_id
    }

    fn cache_discriminator(&self) -> String {
        let mut key = format!(
            "{}:{}:{}:{}",
            self.provider_id, self.base_url, self.model, self.default_voice
        );
        // Native timings differ from estimated ones, and the cache keeps the timings
        if self.sse && self.word_timestamps {
            key.push_str(":word-timestamps");
        }
        if !self.extra_body.is_empty() {
            key.push(':');
            key.push_str(&canonical_json(&Value::Object(self.extra_body.clone())));
        }
        key
    }

    async fn synthesize(&self, req: &SynthesisRequest) -> Result<Audio> {
        let (resp, is_sse) = self.send_speech_request(req).await?;
        let mut audio = if is_sse {
            let header_format = header_pcm_format(&resp, "x-audio-media-type");
            let text = resp.text().await?;
            let mut pcm_bytes = Vec::new();
            let mut timings = Vec::new();
            let mut done_format = None;
            let mut done = false;

            for line in text.lines() {
                if let Some(payload) = line.strip_prefix("data:") {
                    match parse_sse_data_line(payload, self.provider_id)? {
                        ParsedSse::Audio(b) => pcm_bytes.extend_from_slice(&b),
                        ParsedSse::Timings(t) => timings.extend(t),
                        ParsedSse::Done { media_type } => {
                            done_format = media_type.as_deref().and_then(parse_pcm_media_type);
                            done = true;
                            break;
                        }
                        ParsedSse::Ignore => {}
                    }
                }
            }

            if !done {
                return Err(super::incomplete_stream(self.provider_id));
            }
            let format = done_format
                .or(header_format)
                .unwrap_or(AudioFormat::PCM_24KHZ_MONO);
            let mut audio = Audio::from_pcm_le(&pcm_bytes, format);
            if audio.is_empty() {
                return Err(Error::Provider {
                    provider: self.provider_id,
                    message: "empty audio response".into(),
                });
            }
            audio.timings = if timings.is_empty() {
                estimate_word_timings(&req.text, audio.duration_ms())
            } else {
                timings
            };
            audio
        } else {
            let ct = super::content_type_essence(&resp);
            let format =
                header_pcm_format(&resp, "content-type").unwrap_or(AudioFormat::PCM_24KHZ_MONO);
            let bytes = resp.bytes().await?;
            let mut audio =
                super::decode_pcm_or_container(self.provider_id, ct.as_deref(), &bytes, format)?;
            audio.timings = estimate_word_timings(&req.text, audio.duration_ms());
            audio
        };

        if let Some(target) = req.format {
            audio = audio.convert_format(target);
        }
        Ok(audio)
    }

    async fn synthesize_stream(&self, req: &SynthesisRequest) -> Result<AudioStream> {
        let (resp, is_sse) = self.send_speech_request(req).await?;
        let target_format = req.format;

        if !is_sse {
            let source_format =
                header_pcm_format(&resp, "content-type").unwrap_or(AudioFormat::PCM_24KHZ_MONO);
            return super::pcm_response_to_stream(
                resp,
                self.provider_id,
                source_format,
                target_format,
            )
            .await;
        }

        let source_format =
            header_pcm_format(&resp, "x-audio-media-type").unwrap_or(AudioFormat::PCM_24KHZ_MONO);
        let provider_id = self.provider_id;
        let byte_stream = resp.bytes_stream();

        struct State<S> {
            stream: S,
            line_buf: Vec<u8>,
            pcm_carry: Vec<u8>,
            pending_timings: Vec<WordTiming>,
            emitted_audio: bool,
            done: bool,
            source_format: AudioFormat,
            provider_id: &'static str,
        }

        let state = State {
            stream: byte_stream,
            line_buf: Vec::new(),
            pcm_carry: Vec::new(),
            pending_timings: Vec::new(),
            emitted_audio: false,
            done: false,
            source_format,
            provider_id,
        };

        let out = futures::stream::unfold(state, |mut st| async move {
            loop {
                if st.done {
                    return None;
                }
                while let Some(nl) = st.line_buf.iter().position(|&b| b == b'\n') {
                    let raw_line: Vec<u8> = st.line_buf.drain(..=nl).collect();
                    let line_str = String::from_utf8_lossy(&raw_line);
                    let line = line_str.trim_end_matches(['\r', '\n']);
                    let Some(payload) = line.strip_prefix("data:") else {
                        continue;
                    };
                    match parse_sse_data_line(payload, st.provider_id) {
                        Ok(ParsedSse::Audio(bytes)) => {
                            let samples =
                                pcm_delta_to_samples(&bytes, &mut st.pcm_carry, st.source_format);
                            if samples.is_empty() {
                                continue;
                            }
                            st.emitted_audio = true;
                            let timings = std::mem::take(&mut st.pending_timings);
                            let chunk = make_chunk(samples, st.source_format, timings);
                            return Some((Ok(chunk), st));
                        }
                        Ok(ParsedSse::Timings(t)) => st.pending_timings.extend(t),
                        Ok(ParsedSse::Done { .. }) => {
                            st.done = true;
                            if !st.emitted_audio {
                                return Some((
                                    Err(Error::Provider {
                                        provider: st.provider_id,
                                        message: "empty audio response".into(),
                                    }),
                                    st,
                                ));
                            }
                            if let Some(chunk) =
                                trailing_timings_chunk(&mut st.pending_timings, st.source_format)
                            {
                                return Some((Ok(chunk), st));
                            }
                            return None;
                        }
                        Ok(ParsedSse::Ignore) => {}
                        Err(e) => {
                            st.done = true;
                            return Some((Err(e), st));
                        }
                    }
                }

                match st.stream.next().await {
                    Some(Ok(bytes)) => st.line_buf.extend_from_slice(&bytes),
                    Some(Err(e)) => {
                        st.done = true;
                        return Some((Err(Error::Http(e)), st));
                    }
                    // The last line may come without a line break
                    None if !st.line_buf.is_empty() => st.line_buf.push(b'\n'),
                    None => {
                        st.done = true;
                        return Some((Err(super::incomplete_stream(st.provider_id)), st));
                    }
                }
            }
        });
        let stream: AudioStream = Box::pin(out);
        Ok(match target_format {
            Some(target) => crate::audio::resample_stream(stream, target),
            None => stream,
        })
    }

    async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
        Ok(OPENAI_VOICES
            .iter()
            .map(|(name, gender)| VoiceInfo {
                id: (*name).to_string(),
                name: (*name).to_string(),
                locale: Some("en-US".to_string()),
                gender: *gender,
                provider: self.provider_id.to_string(),
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_deltas_split_mid_frame_keep_whole_frames() {
        let stereo = AudioFormat::new(48_000, 2);
        let mut carry = Vec::new();
        // 10 bytes: two whole frames (L0 R0 L1 R1) and half of the third
        let first = pcm_delta_to_samples(&[1, 0, 2, 0, 3, 0, 4, 0, 5, 0], &mut carry, stereo);
        assert_eq!(first, vec![1, 2, 3, 4]);
        let second = pcm_delta_to_samples(&[6, 0], &mut carry, stereo);
        assert_eq!(second, vec![5, 6]);
        assert!(carry.is_empty());
    }

    #[test]
    fn timings_after_the_last_audio_get_their_own_chunk() {
        let mut pending = vec![WordTiming {
            text: "end".into(),
            offset_ms: 900,
            duration_ms: 200,
            estimated: false,
        }];
        let chunk = trailing_timings_chunk(&mut pending, AudioFormat::PCM_24KHZ_MONO)
            .expect("a chunk for the pending timings");
        assert!(chunk.samples.is_empty());
        assert_eq!(chunk.timings.len(), 1);
        assert!(pending.is_empty());
        assert!(trailing_timings_chunk(&mut pending, AudioFormat::PCM_24KHZ_MONO).is_none());
    }

    #[test]
    fn parses_pcm_media_type_with_and_without_params() {
        assert_eq!(
            parse_pcm_media_type("audio/pcm;rate=24000;channels=1"),
            Some(AudioFormat::new(24_000, 1))
        );
        assert_eq!(
            parse_pcm_media_type("audio/pcm; rate=48000; channels=2"),
            Some(AudioFormat::new(48_000, 2))
        );
        assert_eq!(
            parse_pcm_media_type("audio/pcm; rate=\"16000\""),
            Some(AudioFormat::new(16_000, 1))
        );
        // Big-endian by RFC 2586: not read as little-endian PCM
        assert_eq!(parse_pcm_media_type("audio/L16; rate=16000"), None);
        assert_eq!(
            parse_pcm_media_type("audio/pcm; channels=2"),
            Some(AudioFormat::new(24_000, 2))
        );
        // Without rate/channels, returns None so caller falls back to PCM_24KHZ_MONO.
        assert_eq!(parse_pcm_media_type("audio/pcm"), None);
        assert_eq!(parse_pcm_media_type("audio/pcm;rate=0"), None);
        assert_eq!(parse_pcm_media_type("audio/mpeg"), None);
        assert_eq!(parse_pcm_media_type("text/event-stream"), None);
        assert_eq!(parse_pcm_media_type(""), None);
    }

    #[test]
    fn parses_sse_events_and_timings() {
        let b64 = BASE64.encode([0x34u8, 0x12, 0x78, 0x56]);
        let delta = format!(r#"{{"type":"speech.audio.delta","audio":"{b64}"}}"#);
        assert_eq!(
            parse_sse_data_line(&delta, "openrouter").unwrap(),
            ParsedSse::Audio(vec![0x34, 0x12, 0x78, 0x56])
        );

        let ts = r#"{"type":"speech.timestamps.delta","words":[{"text":"Hello","start":0,"end":0.29},{"text":" ","start":0.29,"end":0.36},{"text":"there,","start":0.36,"end":0.662}]}"#;
        assert_eq!(
            parse_sse_data_line(ts, "openrouter").unwrap(),
            ParsedSse::Timings(vec![
                WordTiming {
                    text: "Hello".into(),
                    offset_ms: 0,
                    duration_ms: 290,
                    estimated: false,
                },
                WordTiming {
                    text: "there,".into(),
                    offset_ms: 360,
                    duration_ms: 302,
                    estimated: false,
                },
            ])
        );

        let done = r#"{"type":"speech.audio.done","media_type":"audio/pcm;rate=24000;channels=1","usage":{"input_characters":20}}"#;
        assert_eq!(
            parse_sse_data_line(done, "openrouter").unwrap(),
            ParsedSse::Done {
                media_type: Some("audio/pcm;rate=24000;channels=1".into()),
            }
        );

        let unknown = r#"{"type":"speech.debug","foo":"bar"}"#;
        assert_eq!(
            parse_sse_data_line(unknown, "openrouter").unwrap(),
            ParsedSse::Ignore
        );
        // Unknown events are ignored even when they reuse a known field name differently
        let reshaped = r#"{"type":"speech.stats","words":14,"audio":{"bytes":4800}}"#;
        assert_eq!(
            parse_sse_data_line(reshaped, "openrouter").unwrap(),
            ParsedSse::Ignore
        );
        assert_eq!(
            parse_sse_data_line("[DONE]", "openrouter").unwrap(),
            ParsedSse::Done { media_type: None }
        );
        assert_eq!(
            parse_sse_data_line("   ", "openrouter").unwrap(),
            ParsedSse::Ignore
        );

        let err = r#"{"type":"error","error":{"message":"upstream failed"}}"#;
        match parse_sse_data_line(err, "openrouter").unwrap_err() {
            Error::Provider { provider, message } => {
                assert_eq!(provider, "openrouter");
                assert_eq!(message, "upstream failed");
            }
            other => panic!("expected Provider error, got {other:?}"),
        }
    }

    #[test]
    fn carries_odd_byte_across_pcm_deltas() {
        let mut carry = Vec::new();
        // 3 bytes: [0x01, 0x00] => 1, carry [0x02]
        assert_eq!(
            pcm_delta_to_samples(&[0x01, 0x00, 0x02], &mut carry, AudioFormat::PCM_24KHZ_MONO),
            vec![1]
        );
        assert_eq!(carry, vec![0x02]);
        // 1 byte: [0x02, 0x00] => 2, carry empty
        assert_eq!(
            pcm_delta_to_samples(&[0x00], &mut carry, AudioFormat::PCM_24KHZ_MONO),
            vec![2]
        );
        assert!(carry.is_empty());
        // 1 byte alone: nothing emitted yet, carry [0xFF]
        assert!(pcm_delta_to_samples(&[0xFF], &mut carry, AudioFormat::PCM_24KHZ_MONO).is_empty());
        assert_eq!(carry, vec![0xFF]);
        // 3 bytes: [0xFF, 0x7F] => i16::MAX, [0x00, 0x80] => i16::MIN
        assert_eq!(
            pcm_delta_to_samples(&[0x7F, 0x00, 0x80], &mut carry, AudioFormat::PCM_24KHZ_MONO),
            vec![i16::MAX, i16::MIN]
        );
        assert!(carry.is_empty());
    }

    #[test]
    fn falls_back_to_what_the_model_supports_and_remembers_it() {
        use Framing::{Raw, Sse, SseWithWordTimes};

        // The text for `sse` is from OpenRouter's docs; those for word times are assumptions
        let sse = "No endpoints found that support stream_format sse.";
        let words = "No endpoints found that support timestamp_granularities word.";
        let other = "No endpoints found that support the requested parameters.";
        for (framing, message, expected) in [
            (SseWithWordTimes, sse, Some(Raw)),
            (Sse, sse, Some(Raw)),
            (SseWithWordTimes, words, Some(Sse)),
            (SseWithWordTimes, other, Some(Sse)),
            (Sse, other, Some(Raw)),
            (Raw, other, None),
            (SseWithWordTimes, "Model not found", None),
            (SseWithWordTimes, "No endpoints found for some/model.", None),
        ] {
            let body = format!(r#"{{"error":{{"message":"{message}","code":404}}}}"#);
            let fallback = framing.fallback(StatusCode::NOT_FOUND, &body);
            assert_eq!(fallback, expected, "{framing:?}: {message}");
            assert_eq!(framing.fallback(StatusCode::BAD_REQUEST, &body), None);
        }

        let p = OpenAiProvider::new("key")
            .with_model("model-a")
            .with_sse(true)
            .with_word_timestamps(true);
        assert_eq!(p.framing(), SseWithWordTimes);
        p.remember_limit(Sse);
        assert_eq!(p.framing(), Sse);
        assert_eq!(p.clone().with_sse(false).framing(), Raw);

        // Clone shares learned fallback state for the same model, but a different model still tries all.
        let p_other = p.clone().with_model("model-b");
        assert_eq!(p_other.framing(), SseWithWordTimes);
    }

    #[tokio::test]
    async fn models_without_word_times_still_work() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut with_words = Vec::new();
            for stream in listener.incoming().take(3) {
                let mut s = stream.unwrap();
                let mut request = Vec::new();
                let mut buf = [0u8; 2048];
                while !request.ends_with(b"}") {
                    let n = s.read(&mut buf).unwrap();
                    request.extend_from_slice(&buf[..n]);
                }
                let has_words =
                    String::from_utf8_lossy(&request).contains("timestamp_granularities");
                with_words.push(has_words);
                let (head, body) = if has_words {
                    (
                        "404 Not Found\r\nContent-Type: application/json",
                        r#"{"error":{"message":"No endpoints found that support timestamp_granularities word."}}"#.to_string(),
                    )
                } else {
                    let b64 = BASE64.encode([1u8, 0, 2, 0]);
                    (
                        "200 OK\r\nContent-Type: text/event-stream",
                        format!(
                            "data: {{\"type\":\"speech.audio.delta\",\"audio\":\"{b64}\"}}\n\ndata: {{\"type\":\"speech.audio.done\"}}\n\n"
                        ),
                    )
                };
                let answer = format!(
                    "HTTP/1.1 {head}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                s.write_all(answer.as_bytes()).unwrap();
            }
            with_words
        });

        let provider = OpenAiProvider::new("key")
            .with_base_url(format!("http://{addr}"))
            .with_sse(true)
            .with_word_timestamps(true);
        for _ in 0..2 {
            let audio = provider
                .synthesize(&SynthesisRequest::new("hello"))
                .await
                .unwrap();
            assert_eq!(audio.samples, [1, 2]);
        }
        assert_eq!(server.join().unwrap(), [true, false, false]);
    }

    #[test]
    fn request_body_and_cache_discriminator() {
        let req = SynthesisRequest::new("Hello");

        // Default OpenAI sends no SSE or extra fields.
        let default_p = OpenAiProvider::new("key");
        let default_body = default_p.build_request_body(&req, default_p.framing());
        assert!(default_body.get("stream_format").is_none());
        assert!(default_body.get("timestamp_granularities").is_none());
        assert_eq!(
            default_p.cache_discriminator(),
            "openai:https://api.openai.com/v1:gpt-4o-mini-tts:coral"
        );

        // Word timestamps without SSE must NOT send timestamp_granularities.
        let ts_only = OpenAiProvider::new("key").with_word_timestamps(true);
        let ts_only_body = ts_only.build_request_body(&req, ts_only.framing());
        assert!(ts_only_body.get("stream_format").is_none());
        assert!(ts_only_body.get("timestamp_granularities").is_none());

        // SSE + word timestamps sends both; native timings get their own cache entries.
        let sse_p = OpenAiProvider::new("key")
            .with_sse(true)
            .with_word_timestamps(true);
        let sse_body = sse_p.build_request_body(&req, sse_p.framing());
        assert_eq!(sse_body["stream_format"], "sse");
        assert_eq!(
            sse_body["timestamp_granularities"],
            serde_json::json!(["word"])
        );
        assert_ne!(sse_p.cache_discriminator(), default_p.cache_discriminator());

        // Extra body merges at top level and produces a stable cache discriminator.
        let mut extra_a = Map::new();
        extra_a.insert("b".into(), serde_json::json!(2));
        extra_a.insert(
            "provider".into(),
            serde_json::json!({"zdr": true, "allow_fallbacks": false}),
        );
        let mut extra_b = Map::new();
        extra_b.insert(
            "provider".into(),
            serde_json::json!({"allow_fallbacks": false, "zdr": true}),
        );
        extra_b.insert("b".into(), serde_json::json!(2));

        let pa = OpenAiProvider::new("key")
            .with_provider_id("openrouter")
            .with_extra_body(extra_a);
        let pb = OpenAiProvider::new("key")
            .with_provider_id("openrouter")
            .with_extra_body(extra_b);
        assert_eq!(pa.cache_discriminator(), pb.cache_discriminator());
        assert!(pa.cache_discriminator().starts_with("openrouter:"));
        let body_a = pa.build_request_body(&req, pa.framing());
        assert_eq!(body_a["b"], 2);
        assert_eq!(body_a["provider"]["zdr"], true);
    }

    #[tokio::test]
    async fn rejects_non_audio_200_and_empty_body_and_decodes_wav_200() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let wav_audio = Audio::new(vec![1234, -1234, 5678, -5678], AudioFormat::new(44_100, 2));
        let wav_bytes = wav_audio.to_wav_bytes();
        let wav_bytes_clone = wav_bytes.clone();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for (idx, stream) in listener.incoming().take(5).enumerate() {
                let mut s = stream.unwrap();
                let mut buf = [0u8; 2048];
                let _ = s.read(&mut buf);
                match idx {
                    // 0: 200 application/json error
                    0 => {
                        let body = br#"{"error":"bad proxy response"}"#;
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = s.write_all(hdr.as_bytes());
                        let _ = s.write_all(body);
                    }
                    // 1: 200 empty body
                    1 => {
                        let _ = s.write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    }
                    // 2: 200 WAV with audio/wav content type (synthesize)
                    2 => {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            wav_bytes_clone.len()
                        );
                        let _ = s.write_all(hdr.as_bytes());
                        let _ = s.write_all(&wav_bytes_clone);
                    }
                    // 3: 200 WAV with application/octet-stream (magic sniffing in synthesize_stream)
                    3 => {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            wav_bytes_clone.len()
                        );
                        let _ = s.write_all(hdr.as_bytes());
                        let _ = s.write_all(&wav_bytes_clone);
                    }
                    // 4: 200 empty body in synthesize_stream
                    _ => {
                        let _ = s.write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    }
                }
            }
        });

        let provider = OpenAiProvider::new("key").with_base_url(format!("http://{addr}"));
        let req = SynthesisRequest::new("hello");

        let err_json = provider.synthesize(&req).await.unwrap_err();
        assert!(
            err_json.to_string().contains("application/json")
                && err_json.to_string().contains("bad proxy response"),
            "got {err_json}"
        );

        let err_empty = provider.synthesize(&req).await.unwrap_err();
        assert!(err_empty.to_string().contains("empty"), "got {err_empty}");

        let decoded = provider.synthesize(&req).await.unwrap();
        assert_eq!(decoded.format, AudioFormat::new(44_100, 2));
        assert_eq!(decoded.samples, wav_audio.samples);

        let mut stream = provider.synthesize_stream(&req).await.unwrap();
        let chunk = stream.next().await.unwrap().unwrap();
        assert_eq!(chunk.format, AudioFormat::new(44_100, 2));
        assert_eq!(chunk.samples, wav_audio.samples);

        let mut empty_stream = provider.synthesize_stream(&req).await.unwrap();
        let err_stream_empty = empty_stream.next().await.unwrap().unwrap_err();
        assert!(
            err_stream_empty.to_string().contains("empty"),
            "got {err_stream_empty}"
        );
    }

    #[tokio::test]
    async fn stalled_http_server_fails_with_read_timeout() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for (idx, stream) in listener.incoming().take(2).enumerate() {
                let mut s = stream.unwrap();
                let mut buf = [0u8; 1024];
                let _ = s.read(&mut buf);
                if idx == 1 {
                    // Send headers and partial body, then stall.
                    let _ = s.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nContent-Length: 48000\r\n\r\n\x00\x01\x02\x03",
                    );
                    let _ = s.flush();
                }
                std::thread::sleep(Duration::from_secs(5));
            }
        });

        let provider = OpenAiProvider::new("key")
            .with_base_url(format!("http://{addr}"))
            .with_timeouts(Duration::from_millis(100), Duration::from_millis(100));

        // 1. Server accepts and never sends headers.
        let err1 = provider
            .synthesize(&SynthesisRequest::new("hello"))
            .await
            .unwrap_err();
        assert!(
            matches!(err1, Error::Http(ref e) if e.is_timeout()),
            "got {err1:?}"
        );

        // 2. Server stalls mid-body.
        let err2 = provider
            .synthesize(&SynthesisRequest::new("hello"))
            .await
            .unwrap_err();
        assert!(
            matches!(err2, Error::Http(ref e) if e.is_timeout()),
            "got {err2:?}"
        );
    }

    #[tokio::test]
    async fn a_stream_without_its_last_event_is_an_error() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for (idx, stream) in listener.incoming().take(4).enumerate() {
                let mut s = stream.unwrap();
                let mut buf = [0u8; 2048];
                let _ = s.read(&mut buf);
                let b64 = BASE64.encode([1u8, 0, 2, 0]);
                let audio =
                    format!("data: {{\"type\":\"speech.audio.delta\",\"audio\":\"{b64}\"}}\n\n");
                // The last line has no line break
                let done = if idx < 2 {
                    ""
                } else {
                    "data: {\"type\":\"speech.audio.done\"}"
                };
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                let _ = s.write_all(format!("{head}{audio}{done}").as_bytes());
            }
        });

        let provider = OpenAiProvider::new("key")
            .with_sse(true)
            .with_base_url(format!("http://{addr}"));
        let request = SynthesisRequest::new("hello");
        for complete in [false, true] {
            let whole = provider.synthesize(&request).await;
            assert_eq!(whole.is_ok(), complete, "{whole:?}");

            let mut stream = provider.synthesize_stream(&request).await.unwrap();
            assert_eq!(stream.next().await.unwrap().unwrap().samples, [1, 2]);
            match stream.next().await {
                None => assert!(complete),
                Some(end) => {
                    let error = end.unwrap_err().to_string();
                    assert!(!complete && error.contains("before the end"), "{error}");
                    assert!(stream.next().await.is_none());
                }
            }
        }
    }
}
