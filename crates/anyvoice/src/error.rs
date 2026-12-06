//! Error types for `anyvoice`.

use thiserror::Error;

/// Unified error type returned by all `anyvoice` operations.
#[derive(Debug, Error)]
pub enum Error {
    /// Missing required credential (e.g. `OPENAI_API_KEY` or `ELEVENLABS_API_KEY`).
    #[error("missing API key: {0}")]
    MissingApiKey(String),

    /// Caller supplied invalid input (e.g. empty text, invalid speed or voice).
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Upstream provider returned an error status or unexpected payload.
    #[error("provider {provider} error: {message}")]
    Provider {
        /// Provider identifier (`"openai"`, `"edge"`, `"elevenlabs"`, ...).
        provider: &'static str,
        /// Human-readable error details.
        message: String,
    },

    /// HTTP transport error.
    #[cfg(any(
        feature = "openai",
        feature = "edge",
        feature = "elevenlabs",
        feature = "gemini",
        feature = "cartesia",
        feature = "deepgram"
    ))]
    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),

    /// WebSocket transport error.
    #[cfg(feature = "edge")]
    #[error("websocket error: {0}")]
    WebSocket(String),

    /// Audio decoding / encoding error.
    #[error("audio codec error: {0}")]
    Codec(String),

    /// Audio playback device error.
    #[error("playback error: {0}")]
    Playback(String),

    /// Filesystem / I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// Serialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Stream or synthesis task was cancelled.
    #[error("synthesis cancelled")]
    Cancelled,
}

/// Convenience `Result` alias using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;
