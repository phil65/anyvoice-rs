//! Pipelined streaming TTS orchestrator (`SpeechStream`).
//!
//! Unlike sequential sentence-by-sentence synthesis, `SpeechStream` prefetches upcoming
//! sentences concurrently (up to `prefetch` in-flight tasks) while delivering audio chunks
//! to the [`AudioSink`] strictly in sentence order — eliminating inter-sentence silence gaps.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures::StreamExt;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::{AbortHandle, JoinHandle};

use crate::audio::AudioChunk;
use crate::error::{Error, Result};
use crate::sentence::SentenceSplitter;
use crate::sink::AudioSink;
use crate::types::{SynthesisRequest, TtsProvider};

/// Lock-free handle that can immediately cancel an active [`SpeechStream`] from any task.
#[derive(Debug, Clone)]
pub struct CancelHandle {
    cancelled: Arc<AtomicBool>,
    sink_abort: AbortHandle,
}

impl CancelHandle {
    /// Immediately cancels pending synthesis and aborts the sink playback task.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
        self.sink_abort.abort();
    }
}

/// Synchronization mode for [`SpeechStream`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StreamMode {
    /// Wait for each completed sentence to finish synthesizing and draining to the sink
    /// before `feed()` returns.
    SyncSentence,
    /// Prefetch sentences concurrently in the background and wait for all audio to finish
    /// on `finish()` (default).
    #[default]
    SyncRun,
    /// Prefetch sentences concurrently in the background and return immediately from `finish()`
    /// while remaining audio continues playing in the background (can still be cut off via `cancel()`,
    /// or awaited via `wait_closed()`).
    AsyncQueue,
}

/// Configuration for [`SpeechStream`].
#[derive(Debug, Clone)]
pub struct SpeechStreamOptions {
    /// Base request template (voice, speed, pitch, volume, instructions, format).
    pub template: SynthesisRequest,
    /// Minimum characters before splitting a sentence (default `20`).
    pub min_sentence_chars: usize,
    /// Number of sentences to prefetch concurrently ahead of playback (default `2`).
    pub prefetch: usize,
    /// Synchronization mode (default [`StreamMode::SyncRun`]).
    pub mode: StreamMode,
}

impl Default for SpeechStreamOptions {
    fn default() -> Self {
        Self {
            template: SynthesisRequest::new(""),
            min_sentence_chars: 20,
            prefetch: 2,
            mode: StreamMode::SyncRun,
        }
    }
}

struct QueuedSentence {
    chunks: mpsc::Receiver<Result<AudioChunk>>,
    done: Option<oneshot::Sender<Result<()>>>,
}

/// Pipelined streaming TTS orchestrator that accepts incremental text chunks (e.g. LLM tokens),
/// segments sentences, synthesizes them concurrently with bounded prefetch, and plays them in order.
pub struct SpeechStream<P: TtsProvider + 'static> {
    provider: Arc<P>,
    template: SynthesisRequest,
    splitter: SentenceSplitter,
    /// Complete sentences that are not yet scheduled for synthesis.
    waiting: VecDeque<String>,
    mode: StreamMode,
    detached: bool,
    cancelled: Arc<AtomicBool>,
    // Bounded channel of per-sentence chunk receivers: bounds concurrency to `prefetch`
    // while strictly preserving sentence order in the sink task.
    sentence_tx: Option<mpsc::Sender<QueuedSentence>>,
    sink_task: Option<JoinHandle<Result<()>>>,
    /// Closed as soon as the sink task has ended in any way (it owns the sender).
    sink_ended: watch::Receiver<()>,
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
        let (sentence_tx, mut sentence_rx) = mpsc::channel::<QueuedSentence>(prefetch);
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancel_sink = Arc::clone(&cancelled);

        let (ended_tx, sink_ended) = watch::channel(());

        let sink_task = tokio::spawn(async move {
            let _ended = ended_tx;
            // Audio written so far (µs): each sentence's timings are shifted by where it starts.
            let mut written_us: u64 = 0;
            while let Some(mut item) = sentence_rx.recv().await {
                let sentence_start_ms = written_us / 1000;
                if cancel_sink.load(Ordering::Relaxed) {
                    if let Some(done) = item.done {
                        let _ = done.send(Err(Error::Cancelled));
                    }
                    return Err(Error::Cancelled);
                }
                while let Some(chunk_res) = item.chunks.recv().await {
                    if cancel_sink.load(Ordering::Relaxed) {
                        if let Some(done) = item.done {
                            let _ = done.send(Err(Error::Cancelled));
                        }
                        return Err(Error::Cancelled);
                    }
                    let mut chunk = match chunk_res {
                        Ok(c) => c,
                        Err(e) => {
                            if let Some(done) = item.done {
                                let _ = done.send(Err(Error::Provider {
                                    provider: "stream",
                                    message: e.to_string(),
                                }));
                            }
                            return Err(e);
                        }
                    };
                    for timing in &mut chunk.timings {
                        timing.offset_ms = timing.offset_ms.saturating_add(sentence_start_ms);
                    }
                    written_us = written_us.saturating_add(chunk.duration().as_micros() as u64);
                    if let Err(e) = sink.write(chunk).await {
                        if let Some(done) = item.done {
                            let _ = done.send(Err(Error::Playback(e.to_string())));
                        }
                        return Err(e);
                    }
                }
                if let Some(done) = item.done {
                    let drain_res = sink.drain().await;
                    let notify_res = drain_res
                        .as_ref()
                        .map(|_| ())
                        .map_err(|e| Error::Playback(e.to_string()));
                    let _ = done.send(notify_res);
                    drain_res?;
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
            waiting: VecDeque::new(),
            mode: opts.mode,
            detached: false,
            cancelled,
            sentence_tx: Some(sentence_tx),
            sink_task: Some(sink_task),
            sink_ended,
        }
    }

    /// Feeds an arbitrary text chunk (e.g. an LLM token) into the sentence splitter and schedules
    /// any completed sentences for synthesis.
    ///
    /// If the future is dropped before it completes (a timeout, for example), no text is lost: the
    /// next `feed()` or `finish()` starts with the sentences that were still waiting.
    pub async fn feed(&mut self, text: &str) -> Result<()> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        self.waiting.extend(self.splitter.push(text));
        self.enqueue_waiting().await
    }

    /// Flushes any buffered partial sentence and closes text input.
    ///
    /// - In [`StreamMode::SyncSentence`] and [`StreamMode::SyncRun`], waits until all audio has
    ///   finished playing and the sink is finalized.
    /// - In [`StreamMode::AsyncQueue`], returns immediately while audio continues playing in the
    ///   background (call [`Self::cancel`] to cut it off or [`Self::wait_closed`] to await it).
    pub async fn finish_in_place(&mut self) -> Result<()> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Ok(());
        }
        self.waiting.extend(self.splitter.flush());
        self.enqueue_waiting().await?;
        self.sentence_tx.take();
        if self.mode == StreamMode::AsyncQueue {
            self.detached = true;
            return Ok(());
        }
        self.wait_closed().await
    }

    /// Consumes the stream, flushing any remaining text and finalizing according to [`StreamMode`].
    pub async fn finish(mut self) -> Result<()> {
        self.finish_in_place().await
    }

    /// Awaits completion of the background synthesis/playback task (useful after [`StreamMode::AsyncQueue`] `finish`).
    pub async fn wait_closed(&mut self) -> Result<()> {
        let Some(handle) = self.sink_task.as_mut() else {
            return Ok(());
        };
        let result = handle.await;
        self.sink_task = None;
        match result {
            Ok(Ok(())) => Ok(()),
            Ok(Err(Error::Cancelled)) if self.cancelled.load(Ordering::Relaxed) => Ok(()),
            Ok(Err(e)) => Err(e),
            Err(e) if e.is_cancelled() && self.cancelled.load(Ordering::Relaxed) => Ok(()),
            Err(e) => Err(Error::Provider {
                provider: "stream",
                message: format!("sink task failed: {e}"),
            }),
        }
    }

    /// Resolves when nothing more will be played: all is done, failed or cancelled.
    ///
    /// Unlike [`Self::wait_closed`], which then returns the result at once, the future doesn't borrow
    /// the stream, so that text can still be fed while something waits for it.
    pub fn closed(&self) -> impl Future<Output = ()> + Send + use<P> {
        let mut ended = self.sink_ended.clone();
        async move { while ended.changed().await.is_ok() {} }
    }

    /// Returns a lock-free [`CancelHandle`] that can abort this stream even while `feed()` is awaiting.
    #[must_use]
    pub fn cancel_handle(&self) -> Option<CancelHandle> {
        self.sink_task.as_ref().map(|h| CancelHandle {
            cancelled: Arc::clone(&self.cancelled),
            sink_abort: h.abort_handle(),
        })
    }

    /// Immediately cancels all pending synthesis and playback.
    pub fn cancel(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
        self.detached = false;
        self.splitter.clear();
        self.waiting.clear();
        self.sentence_tx.take();
        if let Some(handle) = self.sink_task.take() {
            handle.abort();
        }
    }

    /// Schedules the waiting sentences. Each one leaves `waiting` only when it is handed over, so
    /// that dropping the future loses none.
    async fn enqueue_waiting(&mut self) -> Result<()> {
        while !self.waiting.is_empty() {
            if let Err(e) = self.enqueue_next().await {
                self.waiting.clear(); // the stream has ended
                return Err(e);
            }
        }
        Ok(())
    }

    async fn enqueue_next(&mut self) -> Result<()> {
        let Some(tx) = self.sentence_tx.clone() else {
            if !self.cancelled.load(Ordering::Relaxed) {
                self.wait_closed().await?;
            }
            return Err(Error::Cancelled);
        };
        let (chunk_tx, chunk_rx) = mpsc::channel::<Result<AudioChunk>>(8);
        let (done_tx, done_rx) = if self.mode == StreamMode::SyncSentence {
            let (tx, rx) = oneshot::channel();
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };

        // Backpressure happens here once `prefetch` sentences are already queued/running.
        let Ok(place) = tx.reserve().await else {
            self.sentence_tx.take();
            if !self.cancelled.load(Ordering::Relaxed) {
                self.wait_closed().await?;
            }
            return Err(Error::Cancelled);
        };
        let Some(sentence) = self.waiting.pop_front() else {
            return Ok(());
        };
        place.send(QueuedSentence {
            chunks: chunk_rx,
            done: done_tx,
        });
        drop(tx);

        let provider = Arc::clone(&self.provider);
        let mut req = self.template.clone();
        req.text = sentence;
        let cancelled = Arc::clone(&self.cancelled);

        tokio::spawn(async move {
            if cancelled.load(Ordering::Relaxed) {
                return;
            }
            let work = async {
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
            };
            tokio::select! {
                biased;
                () = chunk_tx.closed() => {}
                () = work => {}
            }
        });

        if let Some(rx) = done_rx {
            match rx.await {
                Ok(res) => res?,
                Err(_) => {
                    self.sentence_tx.take();
                    if !self.cancelled.load(Ordering::Relaxed) {
                        self.wait_closed().await?;
                    }
                    return Err(Error::Cancelled);
                }
            }
        }
        Ok(())
    }
}

impl<P: TtsProvider + 'static> Drop for SpeechStream<P> {
    fn drop(&mut self) {
        if !self.detached && self.sink_task.is_some() {
            self.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;

    use super::*;
    use crate::audio::{Audio, AudioFormat, WordTiming};
    use crate::sink::{CallbackSink, SharedMemorySink};
    use crate::types::{AudioStream, VoiceInfo};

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

    /// Streams each sentence as two 100 ms chunks; the timing of its only word arrives with
    /// the second chunk, as providers report words after their audio.
    struct LateTimingsProvider;

    #[async_trait]
    impl TtsProvider for LateTimingsProvider {
        fn id(&self) -> &'static str {
            "late"
        }

        async fn synthesize(&self, _req: &SynthesisRequest) -> Result<Audio> {
            unreachable!("only streamed")
        }

        async fn synthesize_stream(&self, req: &SynthesisRequest) -> Result<AudioStream> {
            let format = AudioFormat::PCM_24KHZ_MONO;
            let first = AudioChunk::new(vec![0; 2400], format);
            let mut second = AudioChunk::new(vec![0; 2400], format);
            second.timings = vec![WordTiming {
                text: req.text.trim().to_string(),
                offset_ms: 50,
                duration_ms: 100,
                estimated: false,
            }];
            Ok(Box::pin(futures::stream::iter([Ok(first), Ok(second)])))
        }

        async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
            Ok(vec![])
        }
    }

    #[tokio::test]
    async fn timings_count_from_where_each_sentence_starts() {
        let sink = SharedMemorySink::new();
        let mut stream = SpeechStream::new(
            Arc::new(LateTimingsProvider),
            sink.clone(),
            SpeechStreamOptions {
                min_sentence_chars: 3,
                ..Default::default()
            },
        );
        stream.feed("One. Two.").await.unwrap();
        stream.finish().await.unwrap();

        let audio = sink.snapshot();
        assert_eq!(audio.duration_ms(), 400);
        let offsets: Vec<_> = audio
            .timings
            .iter()
            .map(|t| (t.text.as_str(), t.offset_ms))
            .collect();
        assert_eq!(offsets, vec![("One.", 50), ("Two.", 250)]);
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

        assert_eq!(
            *seen.lock().unwrap(),
            vec![b'A' as i16, b'B' as i16, b'C' as i16]
        );
    }

    #[tokio::test]
    async fn sync_sentence_waits_for_each_sentence_during_feed() {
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
                mode: StreamMode::SyncSentence,
                ..Default::default()
            },
        );
        stream.feed("Alpha sentence one. ").await.unwrap();
        // Must already have played before `feed` returned.
        assert_eq!(*seen.lock().unwrap(), vec![b'A' as i16]);
        stream.feed("Bravo final.").await.unwrap();
        stream.finish().await.unwrap();
        assert_eq!(*seen.lock().unwrap(), vec![b'A' as i16, b'B' as i16]);
    }

    #[tokio::test]
    async fn async_queue_returns_early_and_finishes_in_background() {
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
                mode: StreamMode::AsyncQueue,
                ..Default::default()
            },
        );
        stream.feed("Alpha sentence one.").await.unwrap();
        stream.finish_in_place().await.unwrap();
        // Returns immediately while Alpha is still sleeping 30ms.
        stream.wait_closed().await.unwrap();
        assert_eq!(*seen.lock().unwrap(), vec![b'A' as i16]);
    }

    struct FailingProvider;

    #[async_trait]
    impl TtsProvider for FailingProvider {
        fn id(&self) -> &'static str {
            "failing"
        }

        async fn synthesize(&self, _req: &SynthesisRequest) -> Result<Audio> {
            Err(Error::Provider {
                provider: "failing",
                message: "HTTP 401 Unauthorized".into(),
            })
        }

        async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
            Ok(vec![])
        }
    }

    #[tokio::test]
    async fn provider_error_is_not_masked_as_cancelled() {
        for mode in [
            StreamMode::SyncRun,
            StreamMode::AsyncQueue,
            StreamMode::SyncSentence,
        ] {
            let mut stream = SpeechStream::new(
                Arc::new(FailingProvider),
                SharedMemorySink::new(),
                SpeechStreamOptions {
                    min_sentence_chars: 5,
                    mode,
                    ..Default::default()
                },
            );
            let mut err = None;
            for tok in [
                "This is the first sentence. ",
                "This is the second sentence. ",
                "And the third.",
            ] {
                if let Err(e) = stream.feed(tok).await {
                    err = Some(e);
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            if err.is_none() {
                if let Err(e) = stream.finish_in_place().await {
                    err = Some(e);
                } else if let Err(e) = stream.wait_closed().await {
                    err = Some(e);
                }
            }
            let e = err.expect("stream must surface provider error");
            assert!(
                e.to_string().contains("401 Unauthorized"),
                "mode {mode:?}: expected 401 error, got: {e}"
            );
        }
    }

    struct SlowSink {
        dropped: Arc<AtomicBool>,
    }

    #[async_trait]
    impl AudioSink for SlowSink {
        async fn write(&mut self, _chunk: AudioChunk) -> Result<()> {
            Ok(())
        }

        async fn finish(&mut self) -> Result<()> {
            tokio::time::sleep(std::time::Duration::from_secs(10)).await;
            Ok(())
        }
    }

    impl Drop for SlowSink {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn timeout_in_finish_cancels_sink_and_timeout_in_wait_closed_keeps_handle() {
        // 1. Timeout on `finish()` drops `SpeechStream` and must cancel the sink task.
        let dropped = Arc::new(AtomicBool::new(false));
        let mut stream = SpeechStream::new(
            Arc::new(FakeProvider),
            SlowSink {
                dropped: Arc::clone(&dropped),
            },
            SpeechStreamOptions {
                min_sentence_chars: 5,
                ..Default::default()
            },
        );
        stream.feed("Hello world.").await.unwrap();
        let res = tokio::time::timeout(std::time::Duration::from_millis(50), stream.finish()).await;
        assert!(res.is_err(), "expected timeout");
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        assert!(
            dropped.load(Ordering::SeqCst),
            "sink task must be aborted when finish() future is dropped"
        );

        // 2. Timeout on `wait_closed()` must not detach the sink task.
        let dropped2 = Arc::new(AtomicBool::new(false));
        let mut stream2 = SpeechStream::new(
            Arc::new(FakeProvider),
            SlowSink {
                dropped: Arc::clone(&dropped2),
            },
            SpeechStreamOptions {
                min_sentence_chars: 5,
                mode: StreamMode::AsyncQueue,
                ..Default::default()
            },
        );
        stream2.feed("Hello world.").await.unwrap();
        stream2.finish_in_place().await.unwrap();
        let res =
            tokio::time::timeout(std::time::Duration::from_millis(50), stream2.wait_closed()).await;
        assert!(res.is_err(), "expected timeout on first wait_closed");
        // A second wait_closed() must still wait (not return Ok immediately while still playing).
        let res2 =
            tokio::time::timeout(std::time::Duration::from_millis(50), stream2.wait_closed()).await;
        assert!(
            res2.is_err(),
            "second wait_closed() must still wait on active sink task"
        );
        stream2.cancel();
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        assert!(dropped2.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn closed_does_not_keep_the_stream_from_going_on() {
        for cancel in [false, true] {
            let sink = SharedMemorySink::new();
            let mut stream = SpeechStream::new(
                Arc::new(FakeProvider),
                sink.clone(),
                SpeechStreamOptions {
                    min_sentence_chars: 3,
                    ..Default::default()
                },
            );
            let mut closed = Box::pin(stream.closed());
            stream.feed("One. ").await.unwrap();
            assert!(futures::poll!(&mut closed).is_pending());
            if cancel {
                stream.cancel();
            } else {
                stream.finish_in_place().await.unwrap();
                assert_eq!(sink.snapshot().samples.len(), 4);
            }
            let limit = std::time::Duration::from_secs(5);
            tokio::time::timeout(limit, closed).await.unwrap();
        }
    }

    /// Answers after 20 ms and notes the texts in the order of the requests.
    struct RecordingProvider(Arc<Mutex<Vec<String>>>);

    #[async_trait]
    impl TtsProvider for RecordingProvider {
        fn id(&self) -> &'static str {
            "recording"
        }

        async fn synthesize(&self, req: &SynthesisRequest) -> Result<Audio> {
            self.0.lock().unwrap().push(req.text.trim().to_string());
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            Ok(Audio::new(vec![1; 4], AudioFormat::PCM_24KHZ_MONO))
        }

        async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
            Ok(vec![])
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_dropped_feed_loses_no_sentence() {
        for mode in [StreamMode::SyncRun, StreamMode::SyncSentence] {
            let texts = Arc::new(Mutex::new(Vec::new()));
            let mut stream = SpeechStream::new(
                Arc::new(RecordingProvider(Arc::clone(&texts))),
                SharedMemorySink::new(),
                SpeechStreamOptions {
                    min_sentence_chars: 3,
                    prefetch: 1,
                    mode,
                    ..Default::default()
                },
            );
            let limit = std::time::Duration::from_millis(10);
            let feed = stream.feed("One. Two. Three. Four. Five. ");
            assert!(tokio::time::timeout(limit, feed).await.is_err());
            stream.feed("Six. ").await.unwrap();
            stream.finish().await.unwrap();
            let expected = ["One.", "Two.", "Three.", "Four.", "Five.", "Six."];
            let mut texts = texts.lock().unwrap().clone();
            texts.sort_by_key(|text| expected.iter().position(|e| e == text));
            assert_eq!(texts, expected, "{mode:?}");
        }
    }

    struct StalledProvider {
        in_flight: Arc<std::sync::atomic::AtomicUsize>,
    }

    struct InFlightGuard(Arc<std::sync::atomic::AtomicUsize>);
    impl Drop for InFlightGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl TtsProvider for StalledProvider {
        fn id(&self) -> &'static str {
            "stalled"
        }

        async fn synthesize(&self, _req: &SynthesisRequest) -> Result<Audio> {
            self.in_flight.fetch_add(1, Ordering::SeqCst);
            let _guard = InFlightGuard(Arc::clone(&self.in_flight));
            std::future::pending::<()>().await;
            unreachable!()
        }

        async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
            Ok(vec![])
        }
    }

    #[tokio::test]
    async fn cancel_aborts_in_flight_provider_requests() {
        let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut stream = SpeechStream::new(
            Arc::new(StalledProvider {
                in_flight: Arc::clone(&in_flight),
            }),
            SharedMemorySink::new(),
            SpeechStreamOptions {
                min_sentence_chars: 5,
                prefetch: 2,
                ..Default::default()
            },
        );
        stream.feed("First sentence here. ").await.unwrap();
        stream.feed("Second sentence here. ").await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        assert_eq!(in_flight.load(Ordering::SeqCst), 2);

        stream.cancel();
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        assert_eq!(
            in_flight.load(Ordering::SeqCst),
            0,
            "in-flight provider requests must be aborted on cancel()"
        );
    }
}
