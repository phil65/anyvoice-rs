//! Pipelined streaming TTS orchestrator (`SpeechStream`).
//!
//! Unlike sequential sentence-by-sentence synthesis, `SpeechStream` prefetches upcoming
//! sentences concurrently (up to `prefetch` in-flight tasks) while delivering audio chunks
//! to the [`AudioSink`] strictly in sentence order — eliminating inter-sentence silence gaps.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures::StreamExt;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::audio::AudioChunk;
use crate::error::{Error, Result};
use crate::sentence::SentenceSplitter;
use crate::sink::AudioSink;
use crate::types::{SynthesisRequest, TtsProvider};

/// Configuration for [`SpeechStream`].
#[derive(Debug, Clone)]
pub struct SpeechStreamOptions {
    /// Base request template (voice, speed, pitch, instructions, format).
    pub template: SynthesisRequest,
    /// Minimum characters before splitting a sentence (default `20`).
    pub min_sentence_chars: usize,
    /// Number of sentences to prefetch concurrently ahead of playback (default `2`).
    pub prefetch: usize,
}

impl Default for SpeechStreamOptions {
    fn default() -> Self {
        Self {
            template: SynthesisRequest::new(""),
            min_sentence_chars: 20,
            prefetch: 2,
        }
    }
}

/// Pipelined streaming TTS orchestrator that accepts incremental text chunks (e.g. LLM tokens),
/// segments sentences, synthesizes them concurrently with bounded prefetch, and plays them in order.
pub struct SpeechStream<P: TtsProvider + 'static> {
    provider: Arc<P>,
    template: SynthesisRequest,
    splitter: SentenceSplitter,
    cancelled: Arc<AtomicBool>,
    // Bounded channel of per-sentence chunk receivers: bounds concurrency to `prefetch`
    // while strictly preserving sentence order in the sink task.
    sentence_tx: Option<mpsc::Sender<mpsc::Receiver<Result<AudioChunk>>>>,
    sink_task: Option<JoinHandle<Result<()>>>,
}

impl<P: TtsProvider + 'static> SpeechStream<P> {
    /// Starts a new pipelined speech stream feeding audio into `sink`.
    #[must_use]
    pub fn new<S: AudioSink + 'static>(
        provider: Arc<P>,
        mut sink: S,
        opts: SpeechStreamOptions,
    ) -> Self {
        let prefetch = opts.prefetch.max(1);
        let (sentence_tx, mut sentence_rx) =
            mpsc::channel::<mpsc::Receiver<Result<AudioChunk>>>(prefetch);
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancel_sink = Arc::clone(&cancelled);

        let sink_task = tokio::spawn(async move {
            while let Some(mut chunk_rx) = sentence_rx.recv().await {
                if cancel_sink.load(Ordering::Relaxed) {
                    return Err(Error::Cancelled);
                }
                while let Some(item) = chunk_rx.recv().await {
                    if cancel_sink.load(Ordering::Relaxed) {
                        return Err(Error::Cancelled);
                    }
                    let chunk = item?;
                    sink.write(chunk).await?;
                }
            }
            if cancel_sink.load(Ordering::Relaxed) {
                return Err(Error::Cancelled);
            }
            sink.finish().await?;
            Ok(())
        });

        Self {
            provider,
            template: opts.template,
            splitter: SentenceSplitter::new(opts.min_sentence_chars),
            cancelled,
            sentence_tx: Some(sentence_tx),
            sink_task: Some(sink_task),
        }
    }

    /// Feeds an arbitrary text chunk (e.g. an LLM token) into the sentence splitter and schedules
    /// any completed sentences for immediate background synthesis.
    pub async fn feed(&mut self, text: &str) -> Result<()> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let sentences = self.splitter.push(text);
        for sentence in sentences {
            self.enqueue_sentence(sentence).await?;
        }
        Ok(())
    }

    /// Flushes any buffered partial sentence, waits for all queued synthesis & playback to complete,
    /// and finalizes the sink.
    pub async fn finish(mut self) -> Result<()> {
        if let Some(rest) = self.splitter.flush() {
            self.enqueue_sentence(rest).await?;
        }
        self.sentence_tx.take();
        if let Some(handle) = self.sink_task.take() {
            handle
                .await
                .map_err(|e| Error::Provider {
                    provider: "stream",
                    message: format!("sink task failed: {e}"),
                })??;
        }
        Ok(())
    }

    /// Immediately cancels all pending synthesis and playback.
    pub fn cancel(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
        self.splitter.clear();
        self.sentence_tx.take();
        if let Some(handle) = self.sink_task.take() {
            handle.abort();
        }
    }

    async fn enqueue_sentence(&mut self, sentence: String) -> Result<()> {
        let Some(tx) = &self.sentence_tx else {
            return Err(Error::Cancelled);
        };
        let (chunk_tx, chunk_rx) = mpsc::channel::<Result<AudioChunk>>(8);
        // Backpressure happens here once `prefetch` sentences are already queued/running.
        tx.send(chunk_rx).await.map_err(|_| Error::Cancelled)?;

        let provider = Arc::clone(&self.provider);
        let mut req = self.template.clone();
        req.text = sentence;
        let cancelled = Arc::clone(&self.cancelled);

        tokio::spawn(async move {
            if cancelled.load(Ordering::Relaxed) {
                return;
            }
            match provider.synthesize_stream(&req).await {
                Ok(mut stream) => {
                    while let Some(item) = stream.next().await {
                        if cancelled.load(Ordering::Relaxed) {
                            break;
                        }
                        if chunk_tx.send(item).await.is_err() {
                            break;
                        }
                    }
                }
                Err(e) => {
                    let _ = chunk_tx.send(Err(e)).await;
                }
            }
        });
        Ok(())
    }
}

impl<P: TtsProvider + 'static> Drop for SpeechStream<P> {
    fn drop(&mut self) {
        if self.sink_task.is_some() {
            self.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;

    use super::*;
    use crate::audio::{Audio, AudioFormat};
    use crate::sink::CallbackSink;
    use crate::types::VoiceInfo;

    struct FakeProvider;

    #[async_trait]
    impl TtsProvider for FakeProvider {
        fn id(&self) -> &'static str {
            "fake"
        }

        async fn synthesize(&self, req: &SynthesisRequest) -> Result<Audio> {
            // Encode first char as sample value so we can verify strict playback ordering
            // even when sentence 1 takes longer than sentence 2.
            let marker = req.text.as_bytes().first().copied().unwrap_or(0) as i16;
            if marker == b'A' as i16 {
                tokio::time::sleep(std::time::Duration::from_millis(30)).await;
            }
            Ok(Audio::new(vec![marker; 4], AudioFormat::PCM_24KHZ_MONO))
        }

        async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
            Ok(vec![])
        }
    }

    #[tokio::test]
    async fn prefetches_concurrently_but_preserves_playback_order() {
        let seen = Arc::new(Mutex::new(Vec::<i16>::new()));
        let seen_cb = Arc::clone(&seen);
        let sink = CallbackSink::new(move |chunk: AudioChunk| {
            seen_cb.lock().unwrap().push(chunk.samples[0]);
            Ok(())
        });

        let mut stream = SpeechStream::new(
            Arc::new(FakeProvider),
            sink,
            SpeechStreamOptions {
                min_sentence_chars: 5,
                prefetch: 3,
                ..Default::default()
            },
        );
        stream.feed("Alpha sentence one. ").await.unwrap();
        stream.feed("Bravo sentence two. ").await.unwrap();
        stream.feed("Charlie final.").await.unwrap();
        stream.finish().await.unwrap();

        assert_eq!(*seen.lock().unwrap(), vec![b'A' as i16, b'B' as i16, b'C' as i16]);
    }
}
