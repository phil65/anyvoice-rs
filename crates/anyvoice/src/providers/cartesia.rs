//! Cartesia Sonic Text-to-Speech streaming provider (`sonic-3`, `sonic-2`, ...).
//!
//! Uses `POST /tts/sse` with `add_timestamps: true` and raw 24 kHz `pcm_s16le` audio, providing
//! both ultra-low-latency streaming chunks and native word-level timestamps (`estimated: false`).

use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use futures::StreamExt;
use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::audio::{
    Audio, AudioChunk, AudioFormat, WordTiming, estimate_word_timings, le_bytes_to_i16,
};
use crate::error::{Error, Result};
use crate::types::{AudioStream, Gender, SynthesisRequest, TtsProvider, VoiceInfo};

const DEFAULT_BASE_URL: &str = "https://api.cartesia.ai";
const DEFAULT_MODEL: &str = "sonic-3";
const DEFAULT_API_VERSION: &str = "2025-04-16";
const DEFAULT_VOICE_ID: &str = "a0e99841-438c-4a64-b679-ae501e7d6091"; // Barbershop Man

/// Cartesia Sonic streaming TTS provider with native word timestamps.
#[derive(Debug, Clone)]
pub struct CartesiaProvider {
    client: Client,
    api_key: SecretString,
    base_url: String,
    api_version: String,
    model_id: String,
    default_voice: String,
    language: Option<String>,
}

impl CartesiaProvider {
    /// Creates a Cartesia provider with an explicit API key.
    #[must_use]
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            client: super::default_http_client(),
            api_key: SecretString::from(api_key.into()),
            base_url: DEFAULT_BASE_URL.to_string(),
            api_version: DEFAULT_API_VERSION.to_string(),
            model_id: DEFAULT_MODEL.to_string(),
            default_voice: DEFAULT_VOICE_ID.to_string(),
            language: None,
        }
    }

    /// Sets custom connect and per-read timeouts for HTTP requests.
    #[must_use]
    pub fn with_timeouts(mut self, connect_timeout: Duration, read_timeout: Duration) -> Self {
        self.client = super::build_http_client(connect_timeout, read_timeout);
        self
    }

    /// Creates a provider reading `CARTESIA_API_KEY` from the environment.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("CARTESIA_API_KEY")
            .map_err(|_| Error::MissingApiKey("CARTESIA_API_KEY is not set".into()))?;
        if key.trim().is_empty() {
            return Err(Error::MissingApiKey("CARTESIA_API_KEY is empty".into()));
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
                super::check_env_key("CARTESIA_API_KEY", DEFAULT_BASE_URL, base_url.as_deref())?;
                Self::from_env()?
            }
        };
        Ok(match base_url {
            Some(url) => provider.with_base_url(url),
            None => provider,
        })
    }

    /// Sets the Cartesia model ID (`sonic-3`, `sonic-2`, `sonic-3.6`, ...).
    #[must_use]
    pub fn with_model(mut self, model_id: impl Into<String>) -> Self {
        self.model_id = model_id.into();
        self
    }

    /// Sets the default Cartesia voice UUID.
    #[must_use]
    pub fn with_default_voice(mut self, voice_id: impl Into<String>) -> Self {
        self.default_voice = voice_id.into();
        self
    }

    /// Sets an optional ISO-639-1 language code (`"en"`, `"de"`, `"fr"`, ...).
    #[must_use]
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Overrides the `Cartesia-Version` header (default `"2025-04-16"`).
    #[must_use]
    pub fn with_api_version(mut self, version: impl Into<String>) -> Self {
        self.api_version = version.into();
        self
    }

    /// Overrides the API base URL.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    async fn send_sse_request(&self, req: &SynthesisRequest) -> Result<reqwest::Response> {
        if req.text.trim().is_empty() {
            return Err(Error::InvalidInput("text must not be empty".into()));
        }
        let voice_id = req.voice.as_deref().unwrap_or(&self.default_voice);
        let url = format!("{}/tts/sse", self.base_url);

        #[derive(Serialize)]
        struct VoiceSpec<'a> {
            mode: &'static str,
            id: &'a str,
        }
        #[derive(Serialize)]
        struct OutputFormat {
            container: &'static str,
            encoding: &'static str,
            sample_rate: u32,
        }
        #[derive(Serialize)]
        struct GenerationConfig {
            #[serde(skip_serializing_if = "Option::is_none")]
            speed: Option<f32>,
            #[serde(skip_serializing_if = "Option::is_none")]
            volume: Option<f32>,
        }
        #[derive(Serialize)]
        struct Body<'a> {
            model_id: &'a str,
            transcript: &'a str,
            voice: VoiceSpec<'a>,
            output_format: OutputFormat,
            #[serde(skip_serializing_if = "Option::is_none")]
            language: Option<&'a str>,
            add_timestamps: bool,
            #[serde(skip_serializing_if = "Option::is_none")]
            generation_config: Option<GenerationConfig>,
        }

        let gen_cfg = if req.speed.is_some() || req.volume.is_some() {
            Some(GenerationConfig {
                speed: req.speed.map(|s| s.clamp(0.6, 1.5)),
                volume: req.volume.map(|v| v.clamp(0.5, 2.0)),
            })
        } else {
            None
        };

        let body = Body {
            model_id: &self.model_id,
            transcript: &req.text,
            voice: VoiceSpec {
                mode: "id",
                id: voice_id,
            },
            output_format: OutputFormat {
                container: "raw",
                encoding: "pcm_s16le",
                sample_rate: 24_000,
            },
            language: self.language.as_deref(),
            add_timestamps: true,
            generation_config: gen_cfg,
        };

        let resp = self
            .client
            .post(&url)
            .header("X-API-Key", self.api_key.expose_secret())
            .header("Cartesia-Version", &self.api_version)
            .json(&body)
            .send()
            .await?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(Error::Provider {
                provider: "cartesia",
                message: format!("HTTP {status}: {text}"),
            });
        }
        if let Some(ct) = super::content_type_essence(&resp)
            && ct != "text/event-stream"
        {
            let text = resp.text().await.unwrap_or_default();
            return Err(Error::Provider {
                provider: "cartesia",
                message: format!(
                    "unexpected Content-Type {ct}: {}",
                    super::preview_str(&text)
                ),
            });
        }
        Ok(resp)
    }
}

#[derive(Deserialize)]
struct SseEvent {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    data: Option<String>,
    #[serde(default)]
    word_timestamps: Option<CartesiaWordTimestamps>,
    #[serde(default)]
    error: Option<Value>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    message: Option<String>,
}

#[derive(Deserialize)]
struct CartesiaWordTimestamps {
    #[serde(default)]
    words: Vec<String>,
    #[serde(default)]
    start: Vec<f64>,
    #[serde(default)]
    end: Vec<f64>,
}

#[derive(Debug)]
enum ParsedSse {
    Audio(Vec<u8>),
    Timings(Vec<WordTiming>),
    Done,
    Ignore,
}

fn format_cartesia_sse_error(ev: &SseEvent, raw: &str) -> String {
    if let Some(err) = &ev.error {
        match err {
            Value::String(s) if !s.trim().is_empty() => return s.clone(),
            Value::Object(map) => {
                if let Some(msg) = map.get("message").and_then(Value::as_str)
                    && !msg.trim().is_empty()
                {
                    return msg.to_string();
                }
                return err.to_string();
            }
            other if !other.is_null() => return other.to_string(),
            _ => {}
        }
    }
    match (
        ev.title.as_deref().map(str::trim).filter(|s| !s.is_empty()),
        ev.message
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty()),
    ) {
        (Some(t), Some(m)) => format!("{t}: {m}"),
        (Some(t), None) => t.to_string(),
        (None, Some(m)) => m.to_string(),
        (None, None) => raw.to_string(),
    }
}

fn parse_sse_data_line(json_str: &str) -> Result<ParsedSse> {
    let trimmed = json_str.trim();
    if trimmed.is_empty() || trimmed == "[DONE]" {
        return Ok(ParsedSse::Ignore);
    }
    let ev: SseEvent = serde_json::from_str(trimmed).map_err(|e| Error::Provider {
        provider: "cartesia",
        message: format!("failed to parse SSE event: {e}"),
    })?;
    if ev.kind == "error" || ev.error.as_ref().is_some_and(|v| !v.is_null()) {
        return Err(Error::Provider {
            provider: "cartesia",
            message: format_cartesia_sse_error(&ev, trimmed),
        });
    }
    match ev.kind.as_str() {
        "chunk" => {
            if let Some(b64) = ev.data {
                let bytes = BASE64
                    .decode(b64.trim())
                    .map_err(|e| Error::Codec(format!("invalid Cartesia base64: {e}")))?;
                return Ok(ParsedSse::Audio(bytes));
            }
            Ok(ParsedSse::Ignore)
        }
        "timestamps" => {
            if let Some(wt) = ev.word_timestamps {
                let n = wt.words.len().min(wt.start.len()).min(wt.end.len());
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let word = wt.words[i].trim();
                    if word.is_empty() {
                        continue;
                    }
                    let start_ms = (wt.start[i].max(0.0) * 1000.0).round() as u64;
                    let end_ms = (wt.end[i].max(0.0) * 1000.0).round() as u64;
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
        "done" => Ok(ParsedSse::Done),
        _ => Ok(ParsedSse::Ignore),
    }
}

fn trailing_timings_chunk(
    pending: &mut Vec<WordTiming>,
    target: Option<AudioFormat>,
) -> Option<AudioChunk> {
    if pending.is_empty() {
        return None;
    }
    let format = target.unwrap_or(AudioFormat::PCM_24KHZ_MONO);
    let mut chunk = AudioChunk::new(Vec::new(), format);
    chunk.timings = std::mem::take(pending);
    Some(chunk)
}

#[derive(Deserialize)]
struct CartesiaVoice {
    id: String,
    name: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    gender: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum VoicesResponse {
    Page {
        data: Vec<CartesiaVoice>,
        #[serde(default)]
        has_more: bool,
    },
    List(Vec<CartesiaVoice>),
}

fn cartesia_voice_to_info(v: CartesiaVoice) -> VoiceInfo {
    VoiceInfo {
        id: v.id,
        name: v.name,
        locale: v.language,
        gender: match v.gender.as_deref() {
            Some("feminine" | "female") => Gender::Female,
            Some("masculine" | "male") => Gender::Male,
            _ => Gender::Unknown,
        },
        provider: "cartesia".to_string(),
    }
}

#[async_trait]
impl TtsProvider for CartesiaProvider {
    fn id(&self) -> &'static str {
        "cartesia"
    }

    fn cache_discriminator(&self) -> String {
        format!(
            "cartesia:{}:{}:{}:{}",
            self.base_url,
            self.model_id,
            self.default_voice,
            self.language.as_deref().unwrap_or("")
        )
    }

    async fn synthesize(&self, req: &SynthesisRequest) -> Result<Audio> {
        let resp = self.send_sse_request(req).await?;
        let text = resp.text().await?;
        let mut pcm_bytes = Vec::new();
        let mut timings = Vec::new();

        for line in text.lines() {
            if let Some(payload) = line.strip_prefix("data:") {
                match parse_sse_data_line(payload)? {
                    ParsedSse::Audio(b) => pcm_bytes.extend_from_slice(&b),
                    ParsedSse::Timings(t) => timings.extend(t),
                    ParsedSse::Done => break,
                    ParsedSse::Ignore => {}
                }
            }
        }

        let mut audio = Audio::from_pcm_le(&pcm_bytes, AudioFormat::PCM_24KHZ_MONO);
        if audio.is_empty() {
            return Err(Error::Provider {
                provider: "cartesia",
                message: "empty audio response".into(),
            });
        }
        audio.timings = if timings.is_empty() {
            estimate_word_timings(&req.text, audio.duration_ms())
        } else {
            timings
        };
        if let Some(target) = req.format {
            audio = audio.convert_format(target);
        }
        Ok(audio)
    }

    async fn synthesize_stream(&self, req: &SynthesisRequest) -> Result<AudioStream> {
        let resp = self.send_sse_request(req).await?;
        let target_format = req.format;
        let byte_stream = resp.bytes_stream();

        struct State<S> {
            stream: S,
            line_buf: Vec<u8>,
            pcm_carry: Vec<u8>,
            pending_timings: Vec<WordTiming>,
            emitted_audio: bool,
            done: bool,
            target: Option<AudioFormat>,
        }

        let state = State {
            stream: byte_stream,
            line_buf: Vec::new(),
            pcm_carry: Vec::new(),
            pending_timings: Vec::new(),
            emitted_audio: false,
            done: false,
            target: target_format,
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
                    match parse_sse_data_line(payload) {
                        Ok(ParsedSse::Audio(bytes)) => {
                            let mut combined = if st.pcm_carry.is_empty() {
                                bytes
                            } else {
                                let mut v = std::mem::take(&mut st.pcm_carry);
                                v.extend_from_slice(&bytes);
                                v
                            };
                            if combined.len() % 2 == 1 {
                                st.pcm_carry.push(combined.pop().unwrap());
                            }
                            if combined.is_empty() {
                                continue;
                            }
                            let samples = le_bytes_to_i16(&combined);
                            let mut chunk = if let Some(fmt) = st.target {
                                let converted = Audio::new(samples, AudioFormat::PCM_24KHZ_MONO)
                                    .convert_format(fmt);
                                AudioChunk::new(converted.samples, converted.format)
                            } else {
                                AudioChunk::new(samples, AudioFormat::PCM_24KHZ_MONO)
                            };
                            if !st.pending_timings.is_empty() {
                                chunk.timings = std::mem::take(&mut st.pending_timings);
                            }
                            st.emitted_audio = true;
                            return Some((Ok(chunk), st));
                        }
                        Ok(ParsedSse::Timings(t)) => st.pending_timings.extend(t),
                        Ok(ParsedSse::Done) => {
                            st.done = true;
                            if !st.emitted_audio {
                                return Some((
                                    Err(Error::Provider {
                                        provider: "cartesia",
                                        message: "empty audio response".into(),
                                    }),
                                    st,
                                ));
                            }
                            if let Some(chunk) =
                                trailing_timings_chunk(&mut st.pending_timings, st.target)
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
                    None => {
                        if !st.line_buf.is_empty() {
                            let raw_line = std::mem::take(&mut st.line_buf);
                            let line_str = String::from_utf8_lossy(&raw_line);
                            let line = line_str.trim_end_matches(['\r', '\n']);
                            if let Some(payload) = line.strip_prefix("data:") {
                                match parse_sse_data_line(payload) {
                                    Ok(ParsedSse::Audio(bytes)) => {
                                        let mut combined = if st.pcm_carry.is_empty() {
                                            bytes
                                        } else {
                                            let mut v = std::mem::take(&mut st.pcm_carry);
                                            v.extend_from_slice(&bytes);
                                            v
                                        };
                                        if combined.len() % 2 == 1 {
                                            st.pcm_carry.push(combined.pop().unwrap());
                                        }
                                        if !combined.is_empty() {
                                            st.done = true;
                                            st.emitted_audio = true;
                                            let samples = le_bytes_to_i16(&combined);
                                            let mut chunk = if let Some(fmt) = st.target {
                                                let converted = Audio::new(
                                                    samples,
                                                    AudioFormat::PCM_24KHZ_MONO,
                                                )
                                                .convert_format(fmt);
                                                AudioChunk::new(converted.samples, converted.format)
                                            } else {
                                                AudioChunk::new(
                                                    samples,
                                                    AudioFormat::PCM_24KHZ_MONO,
                                                )
                                            };
                                            if !st.pending_timings.is_empty() {
                                                chunk.timings =
                                                    std::mem::take(&mut st.pending_timings);
                                            }
                                            return Some((Ok(chunk), st));
                                        }
                                    }
                                    Ok(ParsedSse::Timings(t)) => st.pending_timings.extend(t),
                                    Err(e) => {
                                        st.done = true;
                                        return Some((Err(e), st));
                                    }
                                    _ => {}
                                }
                            }
                        }
                        st.done = true;
                        if !st.emitted_audio {
                            return Some((
                                Err(Error::Provider {
                                    provider: "cartesia",
                                    message: "empty audio response".into(),
                                }),
                                st,
                            ));
                        }
                        if let Some(chunk) =
                            trailing_timings_chunk(&mut st.pending_timings, st.target)
                        {
                            return Some((Ok(chunk), st));
                        }
                        return None;
                    }
                }
            }
        });
        Ok(Box::pin(out))
    }

    async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
        let mut voices = Vec::new();
        let mut starting_after: Option<String> = None;

        loop {
            let mut url = reqwest::Url::parse(&format!("{}/voices", self.base_url))
                .map_err(|e| Error::InvalidInput(format!("invalid Cartesia base_url: {e}")))?;
            {
                let mut pairs = url.query_pairs_mut();
                pairs.append_pair("limit", "100");
                if let Some(after) = starting_after.as_deref() {
                    pairs.append_pair("starting_after", after);
                }
            }

            let resp = self
                .client
                .get(url)
                .header("X-API-Key", self.api_key.expose_secret())
                .header("Cartesia-Version", &self.api_version)
                .send()
                .await?;

            if !resp.status().is_success() {
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                return Err(Error::Provider {
                    provider: "cartesia",
                    message: format!("HTTP {status}: {text}"),
                });
            }

            match resp.json::<VoicesResponse>().await? {
                VoicesResponse::List(items) => {
                    voices.extend(items.into_iter().map(cartesia_voice_to_info));
                    break;
                }
                VoicesResponse::Page { data, has_more } => {
                    if data.is_empty() {
                        break;
                    }
                    let last_id = data.last().map(|v| v.id.clone());
                    voices.extend(data.into_iter().map(cartesia_voice_to_info));
                    if !has_more || starting_after == last_id {
                        break;
                    }
                    starting_after = last_id;
                }
            }
        }
        Ok(voices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cartesia_sse_chunk_and_timestamps() {
        let b64 = BASE64.encode([1u8, 0, 2, 0]);
        let chunk_json = format!(r#"{{"type":"chunk","data":"{b64}","done":false}}"#);
        match parse_sse_data_line(&chunk_json).unwrap() {
            ParsedSse::Audio(bytes) => assert_eq!(bytes, vec![1, 0, 2, 0]),
            _ => panic!("expected audio chunk"),
        }

        let ts_json = r#"{"type":"timestamps","word_timestamps":{"words":["Hello,","world!"],"start":[0.0,0.45],"end":[0.35,0.85]}}"#;
        match parse_sse_data_line(ts_json).unwrap() {
            ParsedSse::Timings(t) => {
                assert_eq!(t.len(), 2);
                assert_eq!(t[0].text, "Hello,");
                assert_eq!(t[0].offset_ms, 0);
                assert_eq!(t[0].duration_ms, 350);
                assert!(!t[0].estimated);
                assert_eq!(t[1].text, "world!");
                assert_eq!(t[1].offset_ms, 450);
                assert_eq!(t[1].duration_ms, 400);
            }
            _ => panic!("expected timestamps"),
        }
    }

    #[test]
    fn parses_cartesia_sse_errors_in_both_old_and_new_formats() {
        let legacy = r#"{"type":"error","error":"generation failed"}"#;
        let err1 = parse_sse_data_line(legacy).unwrap_err();
        assert!(err1.to_string().contains("generation failed"));

        let new_fmt = r#"{"type":"error","title":"Bad Request","message":"invalid voice"}"#;
        let err2 = parse_sse_data_line(new_fmt).unwrap_err();
        assert!(
            err2.to_string().contains("Bad Request") && err2.to_string().contains("invalid voice"),
            "got {err2}"
        );

        let bare_err = r#"{"type":"error","status_code":500}"#;
        assert!(parse_sse_data_line(bare_err).is_err());
    }

    #[tokio::test]
    async fn stream_preserves_split_utf8_trailing_timings_and_rejects_non_sse() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for (idx, stream) in listener.incoming().take(2).enumerate() {
                let mut s = stream.unwrap();
                let mut buf = [0u8; 2048];
                let _ = s.read(&mut buf);
                if idx == 0 {
                    // SSE response with:
                    // 1) UTF-8 word "Schöne" split mid-character across TCP writes
                    // 2) trailing word timestamp arriving AFTER the last audio chunk before `done`
                    let b64 = BASE64.encode([1u8, 0, 2, 0, 3, 0, 4, 0]);
                    let ts1 = "data: {\"type\":\"timestamps\",\"word_timestamps\":{\"words\":[\"Schöne\"],\"start\":[0.0],\"end\":[0.5]}}\n";
                    let chunk = format!("data: {{\"type\":\"chunk\",\"data\":\"{b64}\"}}\n");
                    let ts2 = "data: {\"type\":\"timestamps\",\"word_timestamps\":{\"words\":[\"Grüße\"],\"start\":[0.5],\"end\":[0.9]}}\n";
                    let done = "data: {\"type\":\"done\"}\n";

                    let _ = s.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    );
                    // Split right inside the 2-byte UTF-8 sequence of 'ö' (0xC3 0xB6).
                    let split_at = ts1.find('ö').unwrap() + 1;
                    let _ = s.write_all(&ts1.as_bytes()[..split_at]);
                    let _ = s.flush();
                    std::thread::sleep(Duration::from_millis(15));
                    let _ = s.write_all(&ts1.as_bytes()[split_at..]);
                    let _ = s.write_all(chunk.as_bytes());
                    let _ = s.write_all(ts2.as_bytes());
                    let _ = s.write_all(done.as_bytes());
                    let _ = s.flush();
                } else {
                    let body = r#"{"error":"not sse"}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = s.write_all(resp.as_bytes());
                }
            }
        });

        let provider = CartesiaProvider::new("key").with_base_url(format!("http://{addr}"));
        let mut stream = provider
            .synthesize_stream(&SynthesisRequest::new("Schöne Grüße"))
            .await
            .unwrap();
        let mut samples = Vec::new();
        let mut timings = Vec::new();
        while let Some(item) = stream.next().await {
            let chunk = item.unwrap();
            samples.extend_from_slice(&chunk.samples);
            timings.extend(chunk.timings);
        }
        assert_eq!(samples, vec![1, 2, 3, 4]);
        let words: Vec<&str> = timings.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(words, vec!["Schöne", "Grüße"]);

        // Second request returns 200 application/json and must fail.
        let err = provider
            .synthesize(&SynthesisRequest::new("hello"))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("application/json"), "got {err}");
    }

    #[tokio::test]
    async fn list_voices_handles_paginated_object_and_legacy_array() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for (idx, stream) in listener.incoming().take(3).enumerate() {
                let mut s = stream.unwrap();
                let mut req_buf = [0u8; 1024];
                let n = s.read(&mut req_buf).unwrap_or(0);
                let req_str = String::from_utf8_lossy(&req_buf[..n]);
                let body = match idx {
                    0 => {
                        r#"{"data":[{"id":"v1","name":"Voice One","language":"en","gender":"feminine"}],"has_more":true}"#
                    }
                    1 => {
                        assert!(
                            req_str.contains("starting_after=v1"),
                            "expected cursor in second request: {req_str}"
                        );
                        r#"{"data":[{"id":"v2","name":"Voice Two","language":"de","gender":"masculine"}],"has_more":false}"#
                    }
                    _ => r#"[{"id":"legacy","name":"Legacy Voice"}]"#,
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = s.write_all(resp.as_bytes());
            }
        });

        let provider = CartesiaProvider::new("key").with_base_url(format!("http://{addr}"));
        let voices = provider.list_voices().await.unwrap();
        let ids: Vec<&str> = voices.iter().map(|v| v.id.as_str()).collect();
        assert_eq!(ids, vec!["v1", "v2"]);
        assert_eq!(voices[0].gender, Gender::Female);
        assert_eq!(voices[1].gender, Gender::Male);

        let legacy_voices = provider.list_voices().await.unwrap();
        assert_eq!(legacy_voices.len(), 1);
        assert_eq!(legacy_voices[0].id, "legacy");
    }
}
