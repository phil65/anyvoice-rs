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
