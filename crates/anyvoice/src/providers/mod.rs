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
    // The key and the text are only meant for the server that was chosen (reqwest would drop no more
    // than the `Authorization` header). A redirect to another one is an error with its status.
    let same_server = reqwest::redirect::Policy::custom(|attempt| {
        let is_same = attempt
            .previous()
            .last()
            .is_some_and(|previous| is_same_server(previous, attempt.url()));
        if !is_same {
            attempt.stop()
        } else if attempt.previous().len() > 10 {
            attempt.error("too many redirects")
        } else {
            attempt.follow()
        }
    });
    reqwest::Client::builder()
        .connect_timeout(connect_timeout)
        .read_timeout(read_timeout)
        .redirect(same_server)
        .build()
        .expect("the TLS backend can be initialized")
}

/// Whether `next` is on the server of `previous`, or on the same one with HTTPS instead of HTTP.
#[cfg(any(
    feature = "cartesia",
    feature = "deepgram",
    feature = "edge",
    feature = "elevenlabs",
    feature = "gemini",
    feature = "openai"
))]
fn is_same_server(previous: &reqwest::Url, next: &reqwest::Url) -> bool {
    let is_upgrade = || {
        previous.host() == next.host()
            && (previous.scheme(), next.scheme()) == ("http", "https")
            && (previous.port(), next.port()) == (None, None)
    };
    previous.origin() == next.origin() || is_upgrade()
}

/// The URL of `segments` below `base_url`. They may come from users of the app, so none of them can
/// lead to another path.
#[cfg(any(feature = "elevenlabs", feature = "gemini"))]
pub(crate) fn endpoint(base_url: &str, segments: &[&str]) -> crate::Result<reqwest::Url> {
    for segment in segments {
        if matches!(*segment, "" | "." | "..") || segment.contains(['/', '\\']) {
            return Err(crate::Error::InvalidInput(format!(
                "{segment:?} is not a valid name in a URL"
            )));
        }
    }
    let invalid = || crate::Error::InvalidInput(format!("invalid base URL: {base_url}"));
    let mut url = reqwest::Url::parse(base_url).map_err(|_| invalid())?;
    url.path_segments_mut()
        .map_err(|()| invalid())?
        .pop_if_empty()
        .extend(segments);
    Ok(url)
}

/// Creates a `reqwest::Client` with the library's default connect (10 s) and read (60 s) timeouts.
#[cfg(any(
    feature = "cartesia",
    feature = "deepgram",
    feature = "edge",
    feature = "elevenlabs",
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
    feature = "gemini",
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

#[cfg(any(
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "gemini",
    feature = "openai"
))]
fn is_non_audio_content_type(ct: &str) -> bool {
    ct == "application/json"
        || ct.ends_with("+json")
        || ct.starts_with("text/")
        || ct == "application/xml"
        || ct.ends_with("+xml")
}

#[cfg(any(
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "gemini",
    feature = "openai"
))]
fn audio_container_ext_from_content_type(ct: &str) -> Option<&'static str> {
    match ct {
        "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => Some("wav"),
        "audio/mpeg" | "audio/mp3" => Some("mp3"),
        _ => None,
    }
}

#[cfg(any(
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "gemini",
    feature = "openai"
))]
fn detect_container_magic(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        Some("wav")
    } else if bytes.starts_with(b"ID3") {
        Some("mp3")
    } else {
        None
    }
}

/// The error for a stream of events that ends without the event that marks the end of the audio.
#[cfg(any(feature = "cartesia", feature = "openai"))]
pub(crate) fn incomplete_stream(provider: &'static str) -> crate::Error {
    crate::Error::Provider {
        provider,
        message: "the connection was closed before the end of the audio".into(),
    }
}

/// Validates and decodes an HTTP 200 audio payload that is expected to be raw PCM, while handling
/// non-audio error payloads (`application/json`, `text/*`), WAV/MP3 containers, and empty bodies.
#[cfg(any(
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "gemini",
    feature = "openai"
))]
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
                                    Ok(audio) => {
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
                            Ok(audio) => {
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
                        let chunk = crate::audio::AudioChunk::new(samples, st.source_format);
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
                        let chunk = crate::audio::AudioChunk::new(samples, st.source_format);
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

    // Raw PCM comes in chunks: one resampler for the whole stream, so that nothing clicks where they meet.
    let stream: crate::types::AudioStream = Box::pin(out);
    Ok(match target_format {
        Some(target) => crate::audio::resample_stream(stream, target),
        None => stream,
    })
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

#[cfg(all(
    test,
    feature = "cartesia",
    feature = "elevenlabs",
    feature = "gemini",
    feature = "openai"
))]
mod request_tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc::{Receiver, channel};

    use super::*;
    use crate::{SynthesisRequest, TtsProvider};

    /// Answers every request with what `answer` returns for its path. Gives the URL and the heads of
    /// the requests.
    fn serve(answer: impl Fn(&str) -> String + Send + 'static) -> (String, Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut head = Vec::new();
                let mut byte = [0];
                while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) > 0 {
                    head.push(byte[0]);
                }
                let head = String::from_utf8(head).unwrap();
                let Some(path) = head.split(' ').nth(1) else {
                    continue;
                };
                let answer = answer(path);
                let _ = tx.send(head);
                let _ = stream.write_all(
                    format!("HTTP/1.1 {answer}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .as_bytes(),
                );
            }
        });
        (url, rx)
    }

    fn providers(base_url: &str) -> [Box<dyn TtsProvider>; 4] {
        [
            Box::new(ElevenLabsProvider::new("my-key").with_base_url(base_url)),
            Box::new(CartesiaProvider::new("my-key").with_base_url(base_url)),
            Box::new(GeminiProvider::new("my-key").with_base_url(base_url)),
            Box::new(OpenAiProvider::new("my-key").with_base_url(base_url)),
        ]
    }

    #[tokio::test]
    async fn a_redirect_to_another_server_is_not_followed() {
        for status in ["302 Found", "307 Temporary Redirect"] {
            let (other, other_requests) = serve(|_| "400 Bad Request".into());
            let (url, _requests) = serve(move |_| format!("{status}\r\nLocation: {other}/x"));
            for provider in providers(&url) {
                let request = SynthesisRequest::new("private text");
                let error = provider.synthesize(&request).await.unwrap_err().to_string();
                assert!(error.contains(status), "{}: {error}", provider.id());
            }
            assert!(other_requests.try_recv().is_err(), "{status}");
        }
    }

    #[tokio::test]
    async fn a_redirect_on_the_same_server_is_followed() {
        let (url, requests) = serve(|path| match path.strip_prefix("/new") {
            Some(_) => "400 Bad Request".into(),
            None => format!("307 Temporary Redirect\r\nLocation: /new{path}"),
        });
        for provider in providers(&url) {
            let request = SynthesisRequest::new("text");
            let error = provider.synthesize(&request).await.unwrap_err().to_string();
            assert!(error.contains("400"), "{}: {error}", provider.id());
            requests.try_recv().unwrap();
            let second = requests.try_recv().unwrap();
            assert!(
                second.contains(" /new/") && second.contains("my-key"),
                "{second}"
            );
        }
    }

    #[test]
    fn only_an_upgrade_to_https_counts_as_the_same_server() {
        let same = |previous: &str, next: &str| {
            is_same_server(&previous.parse().unwrap(), &next.parse().unwrap())
        };
        assert!(same("https://a.example/v1", "https://a.example:443/v2"));
        assert!(same("http://a.example/v1", "https://a.example/v1"));
        for next in [
            "http://a.example/v1",
            "https://b.example/v1",
            "https://a.example:8443/v1",
            "https://a.example.b.example/v1",
        ] {
            assert!(!same("https://a.example/v1", next), "{next}");
        }
        assert!(!same("http://a.example:8080/", "https://a.example/"));
    }

    #[tokio::test]
    async fn a_name_stays_in_its_place_in_the_url() {
        let (url, requests) = serve(|_| "400 Bad Request".into());
        let base_url = format!("{url}/v1");
        for name in ["../other", "..", ".", "", "a/b", "a\\b", "../../v2/x?y="] {
            let request = SynthesisRequest::new("text").voice(name);
            let elevenlabs = ElevenLabsProvider::new("my-key").with_base_url(&base_url);
            let error = elevenlabs.synthesize(&request).await.unwrap_err();
            assert!(matches!(error, crate::Error::InvalidInput(_)), "{error}");
            assert!(elevenlabs.synthesize_stream(&request).await.is_err());
        }
        let gemini = GeminiProvider::new("my-key").with_base_url(&base_url);
        let request = SynthesisRequest::new("text");
        let error = gemini.clone().with_model("../x").synthesize(&request).await;
        assert!(matches!(error, Err(crate::Error::InvalidInput(_))));
        assert!(requests.try_recv().is_err());

        for (name, path) in [
            ("JBFqnCBsd6RMkjVDRZzb", "JBFqnCBsd6RMkjVDRZzb"),
            ("a?b#c %2F", "a%3Fb%23c%20%252F"),
        ] {
            let request = SynthesisRequest::new("text").voice(name);
            let elevenlabs = ElevenLabsProvider::new("my-key").with_base_url(&base_url);
            let _ = elevenlabs.synthesize(&request).await;
            let _ = elevenlabs.synthesize_stream(&request).await;
            let _ = gemini.clone().with_model(name).synthesize(&request).await;
            for expected in [
                format!("POST /v1/text-to-speech/{path}/with-timestamps?output_format=pcm_24000 "),
                format!("POST /v1/text-to-speech/{path}/stream?output_format=pcm_24000 "),
                format!("POST /v1/models/{path}:generateContent "),
            ] {
                let head = requests.try_recv().unwrap();
                assert!(head.starts_with(&expected), "{head}");
            }
        }
    }
}
