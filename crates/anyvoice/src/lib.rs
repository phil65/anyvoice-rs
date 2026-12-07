//! Unified async Text-to-Speech library with explicit audio formats, word timings,
//! pipelined sentence streaming, content-addressed disk caching, and multiple providers.

pub mod audio;
pub mod cache;
pub mod error;
pub mod providers;
pub mod sentence;
pub mod sink;
pub mod stream;
pub mod types;

pub use audio::{
    Audio, AudioChunk, AudioFormat, WordTiming, decode_audio_bytes, encode_wav,
    estimate_word_timings,
};
pub use cache::CachedProvider;
pub use error::{Error, Result};
#[cfg(feature = "cartesia")]
pub use providers::CartesiaProvider;
#[cfg(feature = "deepgram")]
pub use providers::DeepgramProvider;
#[cfg(feature = "edge")]
pub use providers::EdgeProvider;
#[cfg(feature = "elevenlabs")]
pub use providers::ElevenLabsProvider;
#[cfg(feature = "gemini")]
pub use providers::GeminiProvider;
#[cfg(feature = "openai")]
pub use providers::OpenAiProvider;
#[cfg(feature = "openrouter")]
pub use providers::{OpenRouterModel, OpenRouterProvider};
pub use sentence::{SentenceSplitter, split_sentences};
#[cfg(feature = "playback")]
pub use sink::SpeakerSink;
pub use sink::{AudioSink, CallbackSink, MemorySink, SharedMemorySink, WavFileSink};
pub use stream::{CancelHandle, SpeechStream, SpeechStreamOptions, StreamMode};
pub use types::{AudioStream, Gender, SynthesisRequest, TtsProvider, VoiceInfo};
