//! Built-in Text-to-Speech providers.

#[cfg(feature = "cartesia")]
pub mod cartesia;
#[cfg(feature = "deepgram")]
pub mod deepgram;
#[cfg(feature = "edge")]
pub mod edge;
#[cfg(feature = "edge")]
mod edge_drm;
#[cfg(feature = "elevenlabs")]
pub mod elevenlabs;
#[cfg(feature = "gemini")]
pub mod gemini;
#[cfg(feature = "openai")]
pub mod openai;
#[cfg(feature = "openrouter")]
pub mod openrouter;

#[cfg(feature = "cartesia")]
pub use cartesia::CartesiaProvider;
#[cfg(feature = "deepgram")]
pub use deepgram::DeepgramProvider;
#[cfg(feature = "edge")]
pub use edge::EdgeProvider;
#[cfg(feature = "elevenlabs")]
pub use elevenlabs::ElevenLabsProvider;
#[cfg(feature = "gemini")]
pub use gemini::GeminiProvider;
#[cfg(feature = "openai")]
pub use openai::OpenAiProvider;
#[cfg(feature = "openrouter")]
pub use openrouter::{OpenRouterModel, OpenRouterProvider};

/// Default TCP/TLS connect timeout for provider HTTP/WebSocket clients.
#[cfg(any(
    feature = "cartesia",
    feature = "deepgram",
    feature = "edge",
    feature = "elevenlabs",
    feature = "gemini",
    feature = "openai"
))]
pub(crate) const DEFAULT_CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Default per-read timeout for provider HTTP/WebSocket clients (resets on every received chunk,
/// so long audio clips still succeed while stalled connections fail promptly).
#[cfg(any(
    feature = "cartesia",
    feature = "deepgram",
    feature = "edge",
    feature = "elevenlabs",
    feature = "gemini",
    feature = "openai"
))]
pub(crate) const DEFAULT_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// Builds a `reqwest::Client` configured with connect and per-read timeouts.
#[cfg(any(
    feature = "cartesia",
    feature = "deepgram",
    feature = "edge",
    feature = "elevenlabs",
    feature = "gemini",
    feature = "openai"
))]
pub(crate) fn build_http_client(
    connect_timeout: std::time::Duration,
    read_timeout: std::time::Duration,
) -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(connect_timeout)
        .read_timeout(read_timeout)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

/// Creates a `reqwest::Client` with the library's default connect (10 s) and read (60 s) timeouts.
#[cfg(any(
    feature = "cartesia",
    feature = "deepgram",
    feature = "edge",
    feature = "elevenlabs",
    feature = "gemini",
    feature = "openai"
))]
pub(crate) fn default_http_client() -> reqwest::Client {
    build_http_client(DEFAULT_CONNECT_TIMEOUT, DEFAULT_READ_TIMEOUT)
}

/// Extracts the lowercased media type essence (before `;`) from a `Content-Type` header.
#[cfg(any(
    feature = "cartesia",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "openai"
))]
pub(crate) fn content_type_essence(resp: &reqwest::Response) -> Option<String> {
    resp.headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|ct| ct.split(';').next())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
}

#[cfg(any(
    feature = "cartesia",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "openai"
))]
pub(crate) fn preview_str(s: &str) -> String {
    const MAX: usize = 256;
    let trimmed = s.trim();
    if trimmed.chars().count() <= MAX {
        trimmed.to_string()
    } else {
        let mut out: String = trimmed.chars().take(MAX).collect();
        out.push('…');
        out
    }
}

#[cfg(any(feature = "deepgram", feature = "elevenlabs", feature = "openai"))]
fn is_non_audio_content_type(ct: &str) -> bool {
    ct == "application/json"
        || ct.ends_with("+json")
        || ct.starts_with("text/")
        || ct == "application/xml"
        || ct.ends_with("+xml")
}

#[cfg(any(feature = "deepgram", feature = "elevenlabs", feature = "openai"))]
fn audio_container_ext_from_content_type(ct: &str) -> Option<&'static str> {
    match ct {
        "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => Some("wav"),
        "audio/mpeg" | "audio/mp3" => Some("mp3"),
        _ => None,
    }
}

#[cfg(any(feature = "deepgram", feature = "elevenlabs", feature = "openai"))]
fn detect_container_magic(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        Some("wav")
    } else if bytes.starts_with(b"ID3") {
        Some("mp3")
    } else {
        None
    }
}

/// Validates and decodes an HTTP 200 audio payload that is expected to be raw PCM, while handling
/// non-audio error payloads (`application/json`, `text/*`), WAV/MP3 containers, and empty bodies.
#[cfg(any(feature = "deepgram", feature = "elevenlabs", feature = "openai"))]
pub(crate) fn decode_pcm_or_container(
    provider: &'static str,
    ct: Option<&str>,
    bytes: &[u8],
    pcm_format: crate::audio::AudioFormat,
) -> crate::Result<crate::audio::Audio> {
    if let Some(media) = ct
        && is_non_audio_content_type(media)
    {
        let body = String::from_utf8_lossy(bytes);
        return Err(crate::Error::Provider {
            provider,
            message: format!("unexpected Content-Type {media}: {}", preview_str(&body)),
        });
    }
    if bytes.is_empty() {
        return Err(crate::Error::Provider {
            provider,
            message: "empty audio response".into(),
        });
    }
    let container_ext = ct
        .and_then(audio_container_ext_from_content_type)
        .or_else(|| {
            if ct == Some("audio/pcm") {
                None
            } else {
                detect_container_magic(bytes)
            }
        });
    let audio = if let Some(ext) = container_ext {
        crate::audio::decode_audio_bytes(bytes, Some(ext))?
    } else {
        crate::audio::Audio::from_pcm_le(bytes, pcm_format)
    };
    if audio.is_empty() {
        return Err(crate::Error::Provider {
            provider,
            message: "empty audio response".into(),
        });
    }
    Ok(audio)
}

/// Whole frames of 16-bit samples from `bytes`; a partial frame waits in `carry`.
#[cfg(any(feature = "deepgram", feature = "elevenlabs", feature = "openai"))]
pub(crate) fn pcm_delta_to_samples(
    bytes: &[u8],
    carry: &mut Vec<u8>,
    format: crate::audio::AudioFormat,
) -> Vec<i16> {
    if bytes.is_empty() {
        return Vec::new();
    }
    let mut combined = if carry.is_empty() {
        bytes.to_vec()
    } else {
        let mut v = std::mem::take(carry);
        v.extend_from_slice(bytes);
        v
    };
    let frame_bytes = 2 * usize::from(format.channels.max(1));
    let whole = combined.len() - combined.len() % frame_bytes;
    carry.extend_from_slice(&combined[whole..]);
    combined.truncate(whole);
    if combined.is_empty() {
        return Vec::new();
    }
    crate::audio::le_bytes_to_i16(&combined)
}

#[cfg(any(feature = "deepgram", feature = "elevenlabs", feature = "openai"))]
fn make_pcm_chunk(
    samples: Vec<i16>,
    source_format: crate::audio::AudioFormat,
    target_format: Option<crate::audio::AudioFormat>,
) -> crate::audio::AudioChunk {
    if let Some(fmt) = target_format {
        let converted = crate::audio::Audio::new(samples, source_format).convert_format(fmt);
        crate::audio::AudioChunk::new(converted.samples, converted.format)
    } else {
        crate::audio::AudioChunk::new(samples, source_format)
    }
}

/// Converts a raw-PCM HTTP 200 response into an [`AudioStream`], rejecting JSON/text error
/// payloads and empty bodies and transparently decoding WAV/MP3 containers when servers ignore
/// PCM format requests.
#[cfg(any(feature = "deepgram", feature = "elevenlabs", feature = "openai"))]
pub(crate) async fn pcm_response_to_stream(
    resp: reqwest::Response,
    provider: &'static str,
    source_format: crate::audio::AudioFormat,
    target_format: Option<crate::audio::AudioFormat>,
) -> crate::Result<crate::types::AudioStream> {
    use futures::StreamExt;

    let ct = content_type_essence(&resp);
    if let Some(ref media) = ct
        && is_non_audio_content_type(media)
    {
        let body = resp.text().await.unwrap_or_default();
        return Err(crate::Error::Provider {
            provider,
            message: format!("unexpected Content-Type {media}: {}", preview_str(&body)),
        });
    }

    if ct
        .as_deref()
        .and_then(audio_container_ext_from_content_type)
        .is_some()
    {
        let bytes = resp.bytes().await?;
        let mut audio = decode_pcm_or_container(provider, ct.as_deref(), &bytes, source_format)?;
        if let Some(target) = target_format {
            audio = audio.convert_format(target);
        }
        let chunk = crate::audio::AudioChunk::new(audio.samples, audio.format);
        return Ok(Box::pin(futures::stream::once(async move { Ok(chunk) })));
    }

    let is_explicit_pcm = ct.as_deref() == Some("audio/pcm");
    let byte_stream = resp.bytes_stream();

    enum Phase {
        Sniffing(Vec<u8>),
        RawPcm { carry: Vec<u8>, emitted: bool },
        Done,
    }

    struct State<S> {
        stream: S,
        phase: Phase,
        ct: Option<String>,
        provider: &'static str,
        source_format: crate::audio::AudioFormat,
        target: Option<crate::audio::AudioFormat>,
    }

    let state = State {
        stream: byte_stream,
        phase: if is_explicit_pcm {
            Phase::RawPcm {
                carry: Vec::new(),
                emitted: false,
            }
        } else {
            Phase::Sniffing(Vec::new())
        },
        ct,
        provider,
        source_format,
        target: target_format,
    };

    let out = futures::stream::unfold(state, |mut st| async move {
        loop {
            match &mut st.phase {
                Phase::Done => return None,
                Phase::Sniffing(buf) => {
                    if buf.len() < 12 {
                        match st.stream.next().await {
                            Some(Ok(chunk)) => {
                                buf.extend_from_slice(&chunk);
                                continue;
                            }
                            Some(Err(e)) => {
                                st.phase = Phase::Done;
                                return Some((Err(crate::Error::Http(e)), st));
                            }
                            None => {
                                let bytes = std::mem::take(buf);
                                st.phase = Phase::Done;
                                let decoded = decode_pcm_or_container(
                                    st.provider,
                                    st.ct.as_deref(),
                                    &bytes,
                                    st.source_format,
                                );
                                return match decoded {
                                    Ok(mut audio) => {
                                        if let Some(target) = st.target {
                                            audio = audio.convert_format(target);
                                        }
                                        let chunk = crate::audio::AudioChunk::new(
                                            audio.samples,
                                            audio.format,
                                        );
                                        Some((Ok(chunk), st))
                                    }
                                    Err(e) => Some((Err(e), st)),
                                };
                            }
                        }
                    }

                    if detect_container_magic(buf).is_some() {
                        let mut all = std::mem::take(buf);
                        while let Some(item) = st.stream.next().await {
                            match item {
                                Ok(chunk) => all.extend_from_slice(&chunk),
                                Err(e) => {
                                    st.phase = Phase::Done;
                                    return Some((Err(crate::Error::Http(e)), st));
                                }
                            }
                        }
                        st.phase = Phase::Done;
                        let decoded = decode_pcm_or_container(
                            st.provider,
                            st.ct.as_deref(),
                            &all,
                            st.source_format,
                        );
                        return match decoded {
                            Ok(mut audio) => {
                                if let Some(target) = st.target {
                                    audio = audio.convert_format(target);
                                }
                                let chunk =
                                    crate::audio::AudioChunk::new(audio.samples, audio.format);
                                Some((Ok(chunk), st))
                            }
                            Err(e) => Some((Err(e), st)),
                        };
                    }

                    let initial = std::mem::take(buf);
                    let mut carry = Vec::new();
                    let samples = pcm_delta_to_samples(&initial, &mut carry, st.source_format);
                    let emitted = !samples.is_empty();
                    st.phase = Phase::RawPcm { carry, emitted };
                    if emitted {
                        let chunk = make_pcm_chunk(samples, st.source_format, st.target);
                        return Some((Ok(chunk), st));
                    }
                }
                Phase::RawPcm { carry, emitted } => match st.stream.next().await {
                    Some(Ok(bytes)) => {
                        let samples = pcm_delta_to_samples(&bytes, carry, st.source_format);
                        if samples.is_empty() {
                            continue;
                        }
                        *emitted = true;
                        let chunk = make_pcm_chunk(samples, st.source_format, st.target);
                        return Some((Ok(chunk), st));
                    }
                    Some(Err(e)) => {
                        st.phase = Phase::Done;
                        return Some((Err(crate::Error::Http(e)), st));
                    }
                    None => {
                        let had_audio = *emitted;
                        st.phase = Phase::Done;
                        if !had_audio {
                            return Some((
                                Err(crate::Error::Provider {
                                    provider: st.provider,
                                    message: "empty audio response".into(),
                                }),
                                st,
                            ));
                        }
                        return None;
                    }
                },
            }
        }
    });

    Ok(Box::pin(out))
}

/// Whether `base_url` (if any) is on the server of the provider's own API, the only one that may
/// get the API key of the environment.
#[cfg(any(
    feature = "cartesia",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "gemini",
    feature = "openai"
))]
fn is_own_api(default_base_url: &str, base_url: Option<&str>) -> bool {
    let origin = |url: &str| reqwest::Url::parse(url).map(|u| u.origin());
    match base_url {
        None => true,
        Some(url) => match (origin(url), origin(default_base_url)) {
            (Ok(custom), Ok(default)) => custom == default,
            _ => false,
        },
    }
}

/// Fails when the key in `variable` would go to another server than the provider's.
#[cfg(any(
    feature = "cartesia",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "gemini",
    feature = "openrouter"
))]
fn check_env_key(
    variable: &str,
    default_base_url: &str,
    base_url: Option<&str>,
) -> crate::Result<()> {
    if is_own_api(default_base_url, base_url) {
        return Ok(());
    }
    Err(crate::Error::MissingApiKey(format!(
        "{variable} is not sent to a custom base URL; pass the API key for that server explicitly"
    )))
}

#[cfg(all(test, feature = "openai"))]
mod tests {
    use super::is_own_api;

    #[test]
    fn only_the_same_server_is_the_own_api() {
        let own = |url| is_own_api("https://api.openai.com/v1", Some(url));
        assert!(is_own_api("https://api.openai.com/v1", None));
        assert!(own("https://api.openai.com/v1/"));
        assert!(own("https://API.openai.com:443/v2"));
        for other in [
            "http://api.openai.com/v1",
            "https://api.openai.com:8443/v1",
            "https://api.openai.com.example.com/v1",
            "https://api.openai.com@example.com/v1",
            "http://localhost:8880/v1",
            "api.openai.com/v1",
            "",
        ] {
            assert!(!own(other), "{other}");
        }
    }
}
