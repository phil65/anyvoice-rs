//! Content-addressed disk cache wrapper (`CachedProvider<P>`) for zero-cost repeated synthesis.

use std::path::{Path, PathBuf};

use async_trait::async_trait;
use sha2::{Digest, Sha256};

use crate::audio::{Audio, AudioChunk, WordTiming};
use crate::error::Result;
use crate::types::{AudioStream, SynthesisRequest, TtsProvider, VoiceInfo};

/// Wraps any [`TtsProvider`] with a content-addressed SHA-256 disk cache (`.wav` + `.timings.json`).
///
/// Ideal for offline pipelines (like scripted demo videos) where unchanged sentences should be
/// reused instantaneously without hitting the TTS API again.
#[derive(Debug, Clone)]
pub struct CachedProvider<P> {
    inner: P,
    cache_dir: PathBuf,
}

impl<P: TtsProvider> CachedProvider<P> {
    /// Creates a cached provider storing entries in `cache_dir`.
    #[must_use]
    pub fn new(inner: P, cache_dir: impl AsRef<Path>) -> Self {
        Self {
            inner,
            cache_dir: cache_dir.as_ref().to_path_buf(),
        }
    }

    /// Returns the underlying provider reference.
    #[must_use]
    pub fn inner(&self) -> &P {
        &self.inner
    }

    /// Returns the cache directory path.
    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Computes the deterministic SHA-256 hex key for `req`.
    #[must_use]
    pub fn cache_key(&self, req: &SynthesisRequest) -> String {
        let mut h = Sha256::new();
        h.update(self.inner.cache_discriminator().as_bytes());
        h.update(b"\0");
        h.update(req.voice.as_deref().unwrap_or("").as_bytes());
        h.update(b"\0");
        h.update(
            req.speed
                .map_or(String::new(), |v| format!("{v:.4}"))
                .as_bytes(),
        );
        h.update(b"\0");
        h.update(
            req.pitch
                .map_or(String::new(), |v| format!("{v:.4}"))
                .as_bytes(),
        );
        h.update(b"\0");
        h.update(
            req.volume
                .map_or(String::new(), |v| format!("{v:.4}"))
                .as_bytes(),
        );
        h.update(b"\0");
        h.update(req.instructions.as_deref().unwrap_or("").as_bytes());
        h.update(b"\0");
        if let Some(fmt) = req.format {
            h.update(format!("{}x{}", fmt.sample_rate, fmt.channels).as_bytes());
        }
        h.update(b"\0");
        h.update(req.text.as_bytes());
        hex::encode(h.finalize())
    }

    fn entry_paths(&self, key: &str) -> (PathBuf, PathBuf) {
        (
            self.cache_dir.join(format!("{key}.wav")),
            self.cache_dir.join(format!("{key}.timings.json")),
        )
    }

    /// The entry for `key`. None if there is none or if its file is damaged: it is then fetched again.
    fn read_cached(&self, key: &str) -> Result<Option<Audio>> {
        let (wav_path, timings_path) = self.entry_paths(key);
        if !wav_path.exists() {
            return Ok(None);
        }
        let wav_bytes = std::fs::read(&wav_path)?;
        if !is_whole_wav(&wav_bytes) {
            return Ok(None);
        }
        let mut audio = match Audio::from_wav_bytes(&wav_bytes) {
            Ok(audio) if !audio.is_empty() => audio,
            _ => return Ok(None),
        };
        if timings_path.exists()
            && let Ok(raw) = std::fs::read_to_string(&timings_path)
            && let Ok(timings) = serde_json::from_str::<Vec<WordTiming>>(&raw)
        {
            audio.timings = timings;
        }
        Ok(Some(audio))
    }

    fn write_cached(&self, key: &str, audio: &Audio) -> Result<()> {
        std::fs::create_dir_all(&self.cache_dir)?;
        let (wav_path, timings_path) = self.entry_paths(key);
        // Atomic write via temp file + rename so concurrent readers never see partial files.
        let tmp_wav = self
            .cache_dir
            .join(format!(".{key}.{}.wav.tmp", uuid::Uuid::new_v4()));
        std::fs::write(&tmp_wav, audio.to_wav_bytes())?;
        std::fs::rename(&tmp_wav, &wav_path)?;

        if !audio.timings.is_empty() {
            let tmp_json = self
                .cache_dir
                .join(format!(".{key}.{}.json.tmp", uuid::Uuid::new_v4()));
            std::fs::write(&tmp_json, serde_json::to_vec(&audio.timings)?)?;
            std::fs::rename(&tmp_json, &timings_path)?;
        }
        Ok(())
    }
}

/// Whether the file is as long as its RIFF header says (a file can be cut off by a crash).
fn is_whole_wav(bytes: &[u8]) -> bool {
    let size = bytes.get(4..8).and_then(|size| size.try_into().ok());
    size.is_some_and(|size| u32::from_le_bytes(size) as usize == bytes.len() - 8)
}

#[async_trait]
impl<P: TtsProvider> TtsProvider for CachedProvider<P> {
    fn id(&self) -> &'static str {
        self.inner.id()
    }

    fn cache_discriminator(&self) -> String {
        self.inner.cache_discriminator()
    }

    async fn synthesize(&self, req: &SynthesisRequest) -> Result<Audio> {
        let key = self.cache_key(req);
        if let Some(hit) = self.read_cached(&key)? {
            return Ok(hit);
        }
        let audio = self.inner.synthesize(req).await?;
        if audio.is_empty() {
            return Err(crate::error::Error::Provider {
                provider: self.inner.id(),
                message: "provider returned empty audio".into(),
            });
        }
        let _ = self.write_cached(&key, &audio);
        Ok(audio)
    }

    async fn synthesize_stream(&self, req: &SynthesisRequest) -> Result<AudioStream> {
        let key = self.cache_key(req);
        if let Some(hit) = self.read_cached(&key)? {
            let chunk = AudioChunk {
                samples: hit.samples,
                format: hit.format,
                timings: hit.timings,
            };
            return Ok(Box::pin(futures::stream::once(async move { Ok(chunk) })));
        }
        let audio = self.synthesize(req).await?;
        let chunk = AudioChunk {
            samples: audio.samples,
            format: audio.format,
            timings: audio.timings,
        };
        Ok(Box::pin(futures::stream::once(async move { Ok(chunk) })))
    }

    async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
        self.inner.list_voices().await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::audio::AudioFormat;

    struct CountingProvider(Arc<AtomicUsize>);

    #[async_trait]
    impl TtsProvider for CountingProvider {
        fn id(&self) -> &'static str {
            "counting"
        }

        async fn synthesize(&self, _req: &SynthesisRequest) -> Result<Audio> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(Audio::with_timings(
                vec![42; 240],
                AudioFormat::PCM_24KHZ_MONO,
                vec![WordTiming {
                    text: "hi".into(),
                    offset_ms: 0,
                    duration_ms: 10,
                    estimated: false,
                }],
            ))
        }

        async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
            Ok(vec![])
        }
    }

    #[tokio::test]
    async fn hits_disk_cache_on_repeated_requests() {
        let calls = Arc::new(AtomicUsize::new(0));
        let dir =
            std::env::temp_dir().join(format!("anyvoice-cache-test-{}", uuid::Uuid::new_v4()));
        let cached = CachedProvider::new(CountingProvider(Arc::clone(&calls)), &dir);

        let req = SynthesisRequest::new("Hello cached world").voice("nova");
        let a1 = cached.synthesize(&req).await.unwrap();
        let a2 = cached.synthesize(&req).await.unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(a1, a2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn fetches_damaged_entries_again() {
        let calls = Arc::new(AtomicUsize::new(0));
        let dir =
            std::env::temp_dir().join(format!("anyvoice-cache-damaged-{}", uuid::Uuid::new_v4()));
        let cached = CachedProvider::new(CountingProvider(Arc::clone(&calls)), &dir);
        let req = SynthesisRequest::new("hello");
        let expected = cached.synthesize(&req).await.unwrap();

        let (path, _) = cached.entry_paths(&cached.cache_key(&req));
        let whole = std::fs::read(&path).unwrap();
        let silent = Audio::new(Vec::new(), AudioFormat::PCM_24KHZ_MONO).to_wav_bytes();
        let zeros = vec![0; whole.len()];
        for damaged in [
            &[][..],
            b"garbage",
            &whole[..20],
            &whole[..200],
            &silent,
            &zeros,
        ] {
            std::fs::write(&path, damaged).unwrap();
            calls.store(0, Ordering::SeqCst);
            assert_eq!(cached.synthesize(&req).await.unwrap(), expected);
            assert_eq!(calls.load(Ordering::SeqCst), 1, "{} bytes", damaged.len());
            assert_eq!(std::fs::read(&path).unwrap(), whole);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    struct EmptyProvider;

    #[async_trait]
    impl TtsProvider for EmptyProvider {
        fn id(&self) -> &'static str {
            "empty"
        }

        async fn synthesize(&self, _req: &SynthesisRequest) -> Result<Audio> {
            Ok(Audio::new(Vec::new(), AudioFormat::PCM_24KHZ_MONO))
        }

        async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
            Ok(vec![])
        }
    }

    #[tokio::test]
    async fn refuses_to_cache_empty_audio() {
        let dir =
            std::env::temp_dir().join(format!("anyvoice-cache-empty-{}", uuid::Uuid::new_v4()));
        let cached = CachedProvider::new(EmptyProvider, &dir);
        let req = SynthesisRequest::new("hello");
        let err = cached.synthesize(&req).await.unwrap_err();
        assert!(err.to_string().contains("empty"), "got {err}");
        assert!(!dir.exists(), "empty audio must not be written to cache");
    }
}
