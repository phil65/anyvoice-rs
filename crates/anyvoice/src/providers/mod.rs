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
