//! Microsoft Edge Neural TTS provider (free, no API key required).
//!
//! Native Rust WebSocket implementation with `Sec-MS-GEC` clock-skew token generation,
//! `WordBoundary` timestamp extraction, `symphonia` MP3-to-PCM decoding, and live voice discovery.

use std::sync::atomic::{AtomicI64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use futures::{SinkExt, StreamExt};
use rand::Rng;
use reqwest::Client;
use serde::Deserialize;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use uuid::Uuid;

use crate::audio::{Audio, WordTiming, decode_audio_bytes};
use crate::error::{Error, Result};
use crate::providers::edge_drm::generate_sec_ms_gec_v2;
use crate::types::{Gender, SynthesisRequest, TtsProvider, VoiceInfo};

const BASE_HOST: &str = "speech.platform.bing.com/consumer/speech/synthesize/readaloud";
const TRUSTED_CLIENT_TOKEN: &str = "6A5AA1D4EAFF4E9FB37E23D68491D6F4";
const CHROMIUM_FULL_VERSION: &str = "143.0.3650.75";
const CHROMIUM_MAJOR_VERSION: &str = "143";
const DEFAULT_VOICE: &str = "en-US-EmmaMultilingualNeural";

/// Global clock skew offset (seconds) auto-adjusted if Microsoft returns HTTP 403 with `Date`.
static CLOCK_SKEW_SECS: AtomicI64 = AtomicI64::new(0);

/// Free Microsoft Edge Neural Text-to-Speech provider (no API key needed).
#[derive(Debug, Clone)]
pub struct EdgeProvider {
    client: Client,
    default_voice: String,
    connect_timeout: Duration,
    read_timeout: Duration,
    #[cfg(test)]
    ws_endpoint: Option<String>,
}

impl Default for EdgeProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl EdgeProvider {
    /// Creates an Edge TTS provider with default voice `en-US-EmmaMultilingualNeural`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            client: super::default_http_client(),
            default_voice: DEFAULT_VOICE.to_string(),
            connect_timeout: super::DEFAULT_CONNECT_TIMEOUT,
            read_timeout: super::DEFAULT_READ_TIMEOUT,
            #[cfg(test)]
            ws_endpoint: None,
        }
    }

    /// Sets custom connect and per-read timeouts for WebSocket and HTTP requests.
    #[must_use]
    pub fn with_timeouts(mut self, connect_timeout: Duration, read_timeout: Duration) -> Self {
        self.connect_timeout = connect_timeout;
        self.read_timeout = read_timeout;
        self.client = super::build_http_client(connect_timeout, read_timeout);
        self
    }

    /// Sets the default Edge voice (e.g. `"en-US-AndrewMultilingualNeural"`, `"de-DE-KatjaNeural"`).
    #[must_use]
    pub fn with_default_voice(mut self, voice: impl Into<String>) -> Self {
        self.default_voice = voice.into();
        self
    }

    #[cfg(test)]
    fn with_ws_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.ws_endpoint = Some(endpoint.into());
        self
    }

    async fn synthesize_once(&self, req: &SynthesisRequest) -> Result<Audio> {
        let connection_id = Uuid::new_v4().simple().to_string();
        let sec_ms_gec = generate_sec_ms_gec();
        let ws_url = {
            #[cfg(test)]
            let override_url = self.ws_endpoint.as_deref();
            #[cfg(not(test))]
            let override_url: Option<&str> = None;
            match override_url {
                Some(ep) => format!(
                    "{ep}?TrustedClientToken={TRUSTED_CLIENT_TOKEN}&ConnectionId={connection_id}&Sec-MS-GEC={sec_ms_gec}&Sec-MS-GEC-Version=2-{CHROMIUM_FULL_VERSION}"
                ),
                None => format!(
                    "wss://{BASE_HOST}/edge/v1?TrustedClientToken={TRUSTED_CLIENT_TOKEN}&ConnectionId={connection_id}&Sec-MS-GEC={sec_ms_gec}&Sec-MS-GEC-Version=2-{CHROMIUM_FULL_VERSION}"
                ),
            }
        };

        let mut ws_req = ws_url
            .into_client_request()
            .map_err(|e| Error::WebSocket(format!("invalid ws url: {e}")))?;
        let headers = ws_req.headers_mut();
        headers.insert(
            "User-Agent",
            HeaderValue::from_str(&user_agent()).map_err(|e| Error::WebSocket(e.to_string()))?,
        );
        headers.insert(
            "Origin",
            HeaderValue::from_static("chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold"),
        );
        headers.insert("Pragma", HeaderValue::from_static("no-cache"));
        headers.insert("Cache-Control", HeaderValue::from_static("no-cache"));
        headers.insert(
            "Accept-Language",
            HeaderValue::from_static("en-US,en;q=0.9"),
        );
        headers.insert(
            "Cookie",
            HeaderValue::from_str(&format!("muid={};", generate_muid()))
                .map_err(|e| Error::WebSocket(e.to_string()))?,
        );

        let (mut ws, _resp) = tokio::time::timeout(self.connect_timeout, connect_async(ws_req))
            .await
            .map_err(|_| Error::WebSocket("Edge TTS handshake timed out".into()))?
            .map_err(|e| {
                // If server returned HTTP 403 with Date header, adjust global clock skew.
                if let tokio_tungstenite::tungstenite::Error::Http(resp) = &e
                    && let Some(date_hdr) = resp.headers().get("date").and_then(|v| v.to_str().ok())
                    && let Ok(server_dt) = DateTime::parse_from_rfc2822(date_hdr)
                {
                    let now = Utc::now().timestamp();
                    CLOCK_SKEW_SECS.store(server_dt.timestamp() - now, Ordering::Relaxed);
                }
                Error::WebSocket(format!("Edge TTS handshake failed: {e}"))
            })?;

        let ts = edge_timestamp();
        let config_msg = format!(
            "X-Timestamp:{ts}\r\nContent-Type:application/json; charset=utf-8\r\nPath:speech.config\r\n\r\n\
            {{\"context\":{{\"synthesis\":{{\"audio\":{{\"metadataoptions\":{{\"sentenceBoundaryEnabled\":\"false\",\"wordBoundaryEnabled\":\"true\"}},\"outputFormat\":\"audio-24khz-48kbitrate-mono-mp3\"}}}}}}}}\r\n"
        );
        tokio::time::timeout(self.read_timeout, ws.send(Message::Text(config_msg.into())))
            .await
            .map_err(|_| Error::WebSocket("timed out sending speech.config".into()))?
            .map_err(|e| Error::WebSocket(format!("failed sending speech.config: {e}")))?;

        let voice = req.voice.as_deref().unwrap_or(&self.default_voice);
        let rate = format_rate(req.speed.unwrap_or(1.0));
        let pitch = format_pitch(req.pitch.unwrap_or(0.0));
        let volume = format_volume(req.volume.unwrap_or(1.0));
        let voice = xml_escape(&strip_control_chars(voice));
        let escaped = xml_escape(&strip_control_chars(&req.text));
        let ssml = format!(
            "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>\
             <voice name='{voice}'><prosody pitch='{pitch}' rate='{rate}' volume='{volume}'>{escaped}</prosody></voice></speak>"
        );
        let request_id = Uuid::new_v4().simple().to_string();
        let ssml_msg = format!(
            "X-RequestId:{request_id}\r\nContent-Type:application/ssml+xml\r\nX-Timestamp:{ts}Z\r\nPath:ssml\r\n\r\n{ssml}"
        );
        tokio::time::timeout(self.read_timeout, ws.send(Message::Text(ssml_msg.into())))
            .await
            .map_err(|_| Error::WebSocket("timed out sending ssml".into()))?
            .map_err(|e| Error::WebSocket(format!("failed sending ssml: {e}")))?;

        let mut mp3_bytes = Vec::new();
        let mut timings = Vec::new();
        let mut turn_ended = false;
        let mut close_reason: Option<String> = None;

        loop {
            let next = tokio::time::timeout(self.read_timeout, ws.next())
                .await
                .map_err(|_| Error::WebSocket("Edge TTS read timed out".into()))?;
            let Some(frame) = next else {
                break;
            };
            let msg = frame.map_err(|e| Error::WebSocket(format!("ws read error: {e}")))?;
            match msg {
                Message::Binary(data) => {
                    if data.len() < 2 {
                        continue;
                    }
                    let header_len = u16::from_be_bytes([data[0], data[1]]) as usize;
                    let audio_start = 2 + header_len;
                    if audio_start < data.len() {
                        mp3_bytes.extend_from_slice(&data[audio_start..]);
                    }
                }
                Message::Text(text) => {
                    let s = text.as_str();
                    if let Some((hdrs, body)) = s.split_once("\r\n\r\n") {
                        if hdrs.contains("Path:turn.end") {
                            turn_ended = true;
                            break;
                        }
                        if hdrs.contains("Path:audio.metadata") {
                            parse_metadata_timings(body, &mut timings);
                        }
                    }
                }
                Message::Close(cf) => {
                    close_reason = Some(match cf {
                        Some(f) if !f.reason.is_empty() => format!("{} ({})", f.code, f.reason),
                        Some(f) => f.code.to_string(),
                        None => "no close code".to_string(),
                    });
                    break;
                }
                _ => {}
            }
        }
        let _ = ws.close(None).await;

        if !turn_ended {
            let detail = close_reason.unwrap_or_else(|| "unexpected EOF".to_string());
            return Err(Error::WebSocket(format!(
                "Edge TTS connection closed before turn.end: {detail}"
            )));
        }

        if mp3_bytes.is_empty() {
            return Err(Error::Provider {
                provider: "edge",
                message: "no audio received from Edge TTS (verify voice name and text)".into(),
            });
        }

        let mut audio = decode_audio_bytes(&mp3_bytes, Some("mp3"))?;
        audio.timings = timings;
        if let Some(target) = req.format {
            audio = audio.convert_format(target);
        }
        Ok(audio)
    }
}

#[async_trait]
impl TtsProvider for EdgeProvider {
    fn id(&self) -> &'static str {
        "edge"
    }

    fn cache_discriminator(&self) -> String {
        format!("edge:{}", self.default_voice)
    }

    async fn synthesize(&self, req: &SynthesisRequest) -> Result<Audio> {
        if req.text.trim().is_empty() {
            return Err(Error::InvalidInput("text must not be empty".into()));
        }
        // Retry transient WebSocket errors (e.g. clock-skew 403 Date adjustments or
        // `Connection reset by peer` from Microsoft Edge endpoints) with backoff.
        const BACKOFF_MS: [u64; 3] = [250, 750, 1500];
        let mut last_err = None;
        for attempt in 0..=BACKOFF_MS.len() {
            match self.synthesize_once(req).await {
                Ok(audio) => return Ok(audio),
                Err(err @ Error::WebSocket(_)) => {
                    last_err = Some(err);
                    if let Some(&delay_ms) = BACKOFF_MS.get(attempt) {
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or_else(|| Error::WebSocket("Edge TTS failed after retries".into())))
    }

    async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
        let sec_ms_gec = generate_sec_ms_gec();
        let url = format!(
            "https://{BASE_HOST}/voices/list?trustedclienttoken={TRUSTED_CLIENT_TOKEN}&Sec-MS-GEC={sec_ms_gec}&Sec-MS-GEC-Version=2-{CHROMIUM_FULL_VERSION}"
        );
        let resp = self
            .client
            .get(&url)
            .header("User-Agent", user_agent())
            .header("Accept", "*/*")
            .header("Accept-Language", "en-US,en;q=0.9")
            .send()
            .await?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(Error::Provider {
                provider: "edge",
                message: format!("voice list HTTP {status}: {body}"),
            });
        }

        #[derive(Deserialize)]
        struct EdgeVoice {
            #[serde(rename = "ShortName")]
            short_name: String,
            #[serde(rename = "FriendlyName")]
            friendly_name: Option<String>,
            #[serde(rename = "Locale")]
            locale: Option<String>,
            #[serde(rename = "Gender")]
            gender: Option<String>,
        }

        let raw: Vec<EdgeVoice> = resp.json().await?;
        Ok(raw
            .into_iter()
            .map(|v| VoiceInfo {
                name: v.friendly_name.unwrap_or_else(|| v.short_name.clone()),
                id: v.short_name,
                locale: v.locale,
                gender: match v.gender.as_deref() {
                    Some("Female") => Gender::Female,
                    Some("Male") => Gender::Male,
                    _ => Gender::Unknown,
                },
                provider: "edge".to_string(),
            })
            .collect())
    }
}

fn user_agent() -> String {
    format!(
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) \
         Chrome/{CHROMIUM_MAJOR_VERSION}.0.0.0 Safari/537.36 Edg/{CHROMIUM_MAJOR_VERSION}.0.0.0"
    )
}

fn generate_muid() -> String {
    let mut bytes = [0u8; 16];
    rand::rng().fill_bytes(&mut bytes);
    hex::encode_upper(bytes)
}

/// Computes Microsoft's `Sec-MS-GEC` v2 token from current UTC time rounded to 5 minutes.
pub(crate) fn generate_sec_ms_gec() -> String {
    let unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
        + CLOCK_SKEW_SECS.load(Ordering::Relaxed);
    generate_sec_ms_gec_v2(unix)
}

fn edge_timestamp() -> String {
    Utc::now()
        .format("%a %b %d %Y %H:%M:%S GMT+0000 (Coordinated Universal Time)")
        .to_string()
}

fn format_rate(speed: f32) -> String {
    let pct = ((speed.clamp(0.25, 3.0) - 1.0) * 100.0).round() as i32;
    if pct >= 0 {
        format!("+{pct}%")
    } else {
        format!("{pct}%")
    }
}

fn format_pitch(pitch_hz: f32) -> String {
    let hz = pitch_hz.clamp(-100.0, 100.0).round() as i32;
    if hz >= 0 {
        format!("+{hz}Hz")
    } else {
        format!("{hz}Hz")
    }
}

fn format_volume(volume: f32) -> String {
    let pct = ((volume.clamp(0.0, 2.0) - 1.0) * 100.0).round() as i32;
    if pct >= 0 {
        format!("+{pct}%")
    } else {
        format!("{pct}%")
    }
}

fn strip_control_chars(s: &str) -> String {
    s.chars()
        .map(|c| {
            let code = c as u32;
            if (code <= 0x08) || (0x0B..=0x0C).contains(&code) || (0x0E..=0x1F).contains(&code) {
                ' '
            } else {
                c
            }
        })
        .collect()
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn xml_unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

fn parse_metadata_timings(body: &str, out: &mut Vec<WordTiming>) {
    #[derive(Deserialize)]
    struct MetaEnvelope {
        #[serde(rename = "Metadata", default)]
        metadata: Vec<MetaItem>,
    }
    #[derive(Deserialize)]
    struct MetaItem {
        #[serde(rename = "Type")]
        kind: String,
        #[serde(rename = "Data")]
        data: MetaData,
    }
    #[derive(Deserialize)]
    struct MetaData {
        #[serde(rename = "Offset", default)]
        offset: u64,
        #[serde(rename = "Duration", default)]
        duration: u64,
        #[serde(default)]
        text: Option<MetaText>,
    }
    #[derive(Deserialize)]
    struct MetaText {
        #[serde(rename = "Text", default)]
        text: String,
    }

    if let Ok(env) = serde_json::from_str::<MetaEnvelope>(body) {
        for item in env.metadata {
            if matches!(item.kind.as_str(), "WordBoundary" | "SentenceBoundary")
                && let Some(t) = item.data.text
                && !t.text.is_empty()
            {
                out.push(WordTiming {
                    text: xml_unescape(&t.text),
                    // Edge reports 100-nanosecond ticks -> divide by 10_000 for ms.
                    offset_ms: item.data.offset / 10_000,
                    duration_ms: item.data.duration / 10_000,
                    estimated: false,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_and_xml_escape_work() {
        assert_eq!(format_rate(1.0), "+0%");
        assert_eq!(format_rate(1.25), "+25%");
        assert_eq!(format_rate(0.8), "-20%");
        assert_eq!(format_volume(1.0), "+0%");
        assert_eq!(format_volume(1.5), "+50%");
        assert_eq!(format_volume(0.5), "-50%");
        assert_eq!(format_pitch(25.0), "+25Hz");
        assert_eq!(format_pitch(-25.0), "-25Hz");
        assert_eq!(xml_escape("a < b & 'c'"), "a &lt; b &amp; &apos;c&apos;");
        assert_eq!(
            xml_unescape("Q&amp;A &lt;now&gt; it&apos;s &quot;ok&quot; &amp;lt;"),
            "Q&A <now> it's \"ok\" &lt;"
        );
    }

    #[test]
    fn metadata_timings_unescape_xml_entities() {
        let body = r#"{"Metadata":[{"Type":"WordBoundary","Data":{"Offset":1000000,"Duration":2500000,"text":{"Text":"Q&amp;A"}}},{"Type":"WordBoundary","Data":{"Offset":4000000,"Duration":1500000,"text":{"Text":"&lt;now&gt;"}}},{"Type":"WordBoundary","Data":{"Offset":6000000,"Duration":1000000,"text":{"Text":"it&apos;s"}}}]}"#;
        let mut out = Vec::new();
        parse_metadata_timings(body, &mut out);
        let words: Vec<&str> = out.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(words, vec!["Q&A", "<now>", "it's"]);
    }

    #[tokio::test]
    async fn close_before_turn_end_returns_websocket_error_instead_of_partial_audio() {
        use std::net::TcpListener;
        use tokio_tungstenite::tungstenite::protocol::CloseFrame;
        use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming().take(2) {
                let mut ws = tokio_tungstenite::tungstenite::accept(stream.unwrap()).unwrap();
                // Read speech.config and ssml
                let _ = ws.read();
                let ssml_text = ws.read().unwrap().to_string();
                if ssml_text.contains("mid-audio") {
                    // Send a binary audio frame, then close(1011) without turn.end
                    let mut frame = vec![0u8, 2, b'a', b'b'];
                    frame.extend_from_slice(&[0xFF, 0xFB, 0x90, 0x00]);
                    let _ = ws.send(Message::Binary(frame.into()));
                }
                let _ = ws.close(Some(CloseFrame {
                    code: CloseCode::Error,
                    reason: "internal error".into(),
                }));
                let _ = ws.flush();
            }
        });

        let provider = EdgeProvider::new().with_ws_endpoint(format!("ws://{addr}/edge/v1"));

        let err_mid = provider
            .synthesize_once(&SynthesisRequest::new("cut mid-audio"))
            .await
            .unwrap_err();
        assert!(
            matches!(err_mid, Error::WebSocket(ref msg) if msg.contains("1011") && msg.contains("internal error")),
            "expected WebSocket close error, got {err_mid:?}"
        );

        let err_before = provider
            .synthesize_once(&SynthesisRequest::new("drop before audio"))
            .await
            .unwrap_err();
        assert!(
            matches!(err_before, Error::WebSocket(ref msg) if msg.contains("1011")),
            "expected WebSocket close error before audio, got {err_before:?}"
        );
    }

    #[tokio::test]
    async fn voice_is_escaped_in_the_ssml() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut ws = tokio_tungstenite::tungstenite::accept(stream).unwrap();
            let _ = ws.read();
            ws.read().unwrap().to_string()
        });
        let provider = EdgeProvider::new().with_ws_endpoint(format!("ws://{addr}/edge/v1"));
        let request = SynthesisRequest::new("hello").voice("x'>other text<a b='");
        provider.synthesize_once(&request).await.unwrap_err();
        let ssml = server.join().unwrap();
        assert!(
            ssml.contains("<voice name='x&apos;&gt;other text&lt;a b=&apos;'>"),
            "{ssml}"
        );
    }

    #[tokio::test]
    async fn handshake_and_read_timeouts_return_websocket_error() {
        use std::io::Read;
        use std::net::TcpListener;

        // 1. Server accepts TCP connection and never completes WS handshake.
        let silent = TcpListener::bind("127.0.0.1:0").unwrap();
        let silent_addr = silent.local_addr().unwrap();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = silent.accept() {
                let mut buf = [0u8; 64];
                let _ = stream.read(&mut buf);
                std::thread::sleep(Duration::from_secs(5));
            }
        });

        let provider = EdgeProvider::new()
            .with_ws_endpoint(format!("ws://{silent_addr}/edge/v1"))
            .with_timeouts(Duration::from_millis(80), Duration::from_millis(80));
        let err = provider
            .synthesize_once(&SynthesisRequest::new("hello"))
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::WebSocket(ref msg) if msg.contains("timed out")),
            "expected handshake timeout, got {err:?}"
        );

        // 2. Server completes WS handshake and stalls before sending turn.end.
        let stalled = TcpListener::bind("127.0.0.1:0").unwrap();
        let stalled_addr = stalled.local_addr().unwrap();
        std::thread::spawn(move || {
            if let Ok((stream, _)) = stalled.accept() {
                let mut ws = tokio_tungstenite::tungstenite::accept(stream).unwrap();
                let _ = ws.read();
                let _ = ws.read();
                std::thread::sleep(Duration::from_secs(5));
            }
        });

        let provider2 = EdgeProvider::new()
            .with_ws_endpoint(format!("ws://{stalled_addr}/edge/v1"))
            .with_timeouts(Duration::from_secs(2), Duration::from_millis(80));
        let err2 = provider2
            .synthesize_once(&SynthesisRequest::new("hello"))
            .await
            .unwrap_err();
        assert!(
            matches!(err2, Error::WebSocket(ref msg) if msg.contains("timed out")),
            "expected read timeout, got {err2:?}"
        );
    }
}
