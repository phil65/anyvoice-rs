//! Built-in Text-to-Speech providers.

#[cfg(feature = "edge")]
pub mod edge;
#[cfg(feature = "edge")]
mod edge_drm;
#[cfg(feature = "elevenlabs")]
pub mod elevenlabs;
#[cfg(feature = "openai")]
pub mod openai;

#[cfg(feature = "edge")]
pub use edge::EdgeProvider;
#[cfg(feature = "elevenlabs")]
pub use elevenlabs::ElevenLabsProvider;
#[cfg(feature = "openai")]
pub use openai::OpenAiProvider;
