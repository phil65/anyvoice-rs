//! Pluggable audio output sinks (in-memory buffer, WAV file, callback, optional cpal speaker).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;

use crate::audio::{Audio, AudioChunk, AudioFormat, StreamResampler, WordTiming};
use crate::error::Result;

/// Destination for streamed [`AudioChunk`]s produced by a [`crate::SpeechStream`] or provider.
#[async_trait]
pub trait AudioSink: Send {
    /// Accepts one audio chunk with explicit [`AudioFormat`].
    async fn write(&mut self, chunk: AudioChunk) -> Result<()>;

    /// Waits until all audio written so far has been played/flushed (used by `StreamMode::SyncSentence`).
    async fn drain(&mut self) -> Result<()> {
        Ok(())
    }

    /// Called once all chunks have been written (flush buffers, finalize file headers, drain audio).
    async fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Collects all streamed chunks into a single [`Audio`] buffer (auto-converting format mismatches).
#[derive(Debug, Default)]
pub struct MemorySink {
    audio: Option<Audio>,
    resampler: Option<StreamResampler>,
}

impl MemorySink {
    /// Creates an empty memory sink.
    #[must_use]
    pub fn new() -> Self {
        Self {
            audio: None,
            resampler: None,
        }
    }

    fn flush_resampler(&mut self) {
        if let (Some(acc), Some(mut r)) = (&mut self.audio, self.resampler.take()) {
            let tail = r.finish();
            if !tail.is_empty() {
                acc.samples.extend_from_slice(&tail);
            }
        }
    }

    fn push_chunk(&mut self, chunk: AudioChunk) {
        match &mut self.audio {
            Some(acc) => {
                if chunk.format == acc.format {
                    if let Some(mut r) = self.resampler.take() {
                        let tail = r.finish();
                        if !tail.is_empty() {
                            acc.samples.extend_from_slice(&tail);
                        }
                    }
                    acc.samples.extend_from_slice(&chunk.samples);
                } else {
                    let needs_reset = self
                        .resampler
                        .as_ref()
                        .is_none_or(|r| r.source() != chunk.format || r.target() != acc.format);
                    if needs_reset {
                        if let Some(mut old) = self.resampler.take() {
                            let tail = old.finish();
                            if !tail.is_empty() {
                                acc.samples.extend_from_slice(&tail);
                            }
                        }
                        self.resampler = Some(StreamResampler::new(chunk.format, acc.format));
                    }
                    if let Some(r) = &mut self.resampler {
                        let converted = r.process(&chunk.samples);
                        acc.samples.extend_from_slice(&converted);
                    }
                }
                acc.timings.extend(chunk.timings);
            }
            None => {
                self.audio = Some(Audio::with_timings(
                    chunk.samples,
                    chunk.format,
                    chunk.timings,
                ));
            }
        }
    }

    /// Consumes the sink and returns the accumulated [`Audio`] clip.
    #[must_use]
    pub fn into_audio(mut self) -> Audio {
        self.flush_resampler();
        self.audio
            .unwrap_or_else(|| Audio::new(Vec::new(), AudioFormat::PCM_24KHZ_MONO))
    }
}

#[async_trait]
impl AudioSink for MemorySink {
    async fn write(&mut self, chunk: AudioChunk) -> Result<()> {
        self.push_chunk(chunk);
        Ok(())
    }

    async fn finish(&mut self) -> Result<()> {
        self.flush_resampler();
        Ok(())
    }
}

/// Thread-safe handle to a [`MemorySink`] so callers can read accumulated audio after a stream finishes.
#[derive(Debug, Clone, Default)]
pub struct SharedMemorySink {
    inner: Arc<Mutex<MemorySink>>,
}

impl SharedMemorySink {
    /// Creates an empty shared memory sink.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clones out the audio accumulated so far.
    #[must_use]
    pub fn snapshot(&self) -> Audio {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .audio
            .clone()
            .unwrap_or_else(|| Audio::new(Vec::new(), AudioFormat::PCM_24KHZ_MONO))
    }
}

#[async_trait]
impl AudioSink for SharedMemorySink {
    async fn write(&mut self, chunk: AudioChunk) -> Result<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.push_chunk(chunk);
        Ok(())
    }

    async fn finish(&mut self) -> Result<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.flush_resampler();
        Ok(())
    }
}

/// Accumulates streamed chunks and atomically writes a `.wav` file on [`AudioSink::finish`].
#[derive(Debug)]
pub struct WavFileSink {
    path: PathBuf,
    inner: MemorySink,
}

impl WavFileSink {
    /// Creates a sink that writes a WAV file to `path` upon completion.
    #[must_use]
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
            inner: MemorySink::new(),
        }
    }

    /// Returns accumulated word timings collected so far.
    #[must_use]
    pub fn timings(&self) -> &[WordTiming] {
        self.inner
            .audio
            .as_ref()
            .map_or(&[], |a| a.timings.as_slice())
    }
}

#[async_trait]
impl AudioSink for WavFileSink {
    async fn write(&mut self, chunk: AudioChunk) -> Result<()> {
        self.inner.write(chunk).await
    }

    async fn finish(&mut self) -> Result<()> {
        let audio = std::mem::take(&mut self.inner).into_audio();
        audio.write_wav(&self.path)
    }
}

/// Forwards each received [`AudioChunk`] to a user-provided callback.
pub struct CallbackSink<F> {
    callback: F,
}

impl<F> CallbackSink<F>
where
    F: FnMut(AudioChunk) -> Result<()> + Send,
{
    /// Creates a sink invoking `callback` on every chunk.
    #[must_use]
    pub fn new(callback: F) -> Self {
        Self { callback }
    }
}

#[async_trait]
impl<F> AudioSink for CallbackSink<F>
where
    F: FnMut(AudioChunk) -> Result<()> + Send,
{
    async fn write(&mut self, chunk: AudioChunk) -> Result<()> {
        (self.callback)(chunk)
    }
}

#[cfg(feature = "playback")]
fn run_speaker_loop(
    rx: std::sync::mpsc::Receiver<Vec<f32>>,
    queue_bg: &Mutex<std::collections::VecDeque<f32>>,
    cancelled_bg: &std::sync::atomic::AtomicBool,
    max_queue_samples: usize,
) {
    use std::sync::atomic::Ordering;

    while let Ok(buf) = rx.recv() {
        if cancelled_bg.load(Ordering::Acquire) {
            break;
        }
        {
            let mut q = queue_bg.lock().unwrap_or_else(|e| e.into_inner());
            q.extend(buf);
        }
        // Apply backpressure once ~1 s of audio is buffered so `SpeechStream` prefetch
        // bounds ahead-of-playback synthesis requests and memory usage.
        while !cancelled_bg.load(Ordering::Acquire) {
            let len = queue_bg.lock().unwrap_or_else(|e| e.into_inner()).len();
            if len < max_queue_samples {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        if cancelled_bg.load(Ordering::Acquire) {
            break;
        }
    }
    if !cancelled_bg.load(Ordering::Acquire) {
        // Drain remaining audio smoothly before dropping stream.
        loop {
            if cancelled_bg.load(Ordering::Acquire) {
                break;
            }
            let empty = queue_bg
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty();
            if empty {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        if !cancelled_bg.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(40));
        }
    }
}

/// Speaker playback sink backed by `cpal` (cross-platform, no PortAudio dependency).
#[cfg(feature = "playback")]
pub struct SpeakerSink {
    tx: Option<std::sync::mpsc::SyncSender<Vec<f32>>>,
    queue: Arc<Mutex<std::collections::VecDeque<f32>>>,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    device_format: AudioFormat,
    resampler: Option<StreamResampler>,
    handle: Option<std::thread::JoinHandle<Result<()>>>,
    finished: bool,
}

#[cfg(feature = "playback")]
impl SpeakerSink {
    /// Opens the system default audio output device for streaming playback.
    pub fn open_default() -> Result<Self> {
        use std::collections::VecDeque;
        use std::sync::atomic::{AtomicBool, Ordering};

        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

        use crate::error::Error;

        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| Error::Playback("no default audio output device found".into()))?;
        let supported = device
            .default_output_config()
            .map_err(|e| Error::Playback(format!("failed to query default output config: {e}")))?;
        let sample_rate = supported.sample_rate();
        let channels = supported.channels();
        let device_format = AudioFormat::new(sample_rate, channels);
        let max_queue_samples = (sample_rate as usize * channels as usize).max(1);

        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<f32>>(0);
        let queue = Arc::new(Mutex::new(VecDeque::<f32>::new()));
        let cancelled = Arc::new(AtomicBool::new(false));
        let queue_bg = Arc::clone(&queue);
        let cancelled_bg = Arc::clone(&cancelled);
        let ready = Arc::new((Mutex::new(None::<Result<()>>), std::sync::Condvar::new()));
        let ready_bg = Arc::clone(&ready);

        let handle = std::thread::Builder::new()
            .name("anyvoice-speaker".into())
            .spawn(move || -> Result<()> {
                let config: cpal::StreamConfig = supported.into();
                let q_cb = Arc::clone(&queue_bg);
                let c_cb = Arc::clone(&cancelled_bg);

                let stream_res = device.build_output_stream(
                    config,
                    move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                        if c_cb.load(Ordering::Acquire) {
                            data.fill(0.0);
                            return;
                        }
                        let mut q = q_cb.lock().unwrap_or_else(|e| e.into_inner());
                        for sample in data.iter_mut() {
                            *sample = q.pop_front().unwrap_or(0.0);
                        }
                    },
                    move |err| {
                        tracing::warn!("cpal output stream error: {err}");
                    },
                    None,
                );

                let stream = match stream_res {
                    Ok(s) => {
                        if let Err(e) = s.play() {
                            let mut g = ready_bg.0.lock().unwrap();
                            *g = Some(Err(Error::Playback(format!("cpal play failed: {e}"))));
                            ready_bg.1.notify_one();
                            return Err(Error::Playback(format!("cpal play failed: {e}")));
                        }
                        let mut g = ready_bg.0.lock().unwrap();
                        *g = Some(Ok(()));
                        ready_bg.1.notify_one();
                        s
                    }
                    Err(e) => {
                        let msg = format!("cpal build_output_stream failed: {e}");
                        let mut g = ready_bg.0.lock().unwrap();
                        *g = Some(Err(Error::Playback(msg.clone())));
                        ready_bg.1.notify_one();
                        return Err(Error::Playback(msg));
                    }
                };

                run_speaker_loop(rx, &queue_bg, &cancelled_bg, max_queue_samples);
                drop(stream);
                Ok(())
            })?;

        let mut g = ready.0.lock().unwrap();
        while g.is_none() {
            g = ready.1.wait(g).unwrap();
        }
        g.take().unwrap()?;

        Ok(Self {
            tx: Some(tx),
            queue,
            cancelled,
            device_format,
            resampler: None,
            handle: Some(handle),
            finished: false,
        })
    }

    /// Immediately silences and discards any queued audio.
    pub fn abort(&mut self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Release);
        self.queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.tx.take();
    }
}

#[cfg(feature = "playback")]
impl Drop for SpeakerSink {
    fn drop(&mut self) {
        // Dropping before `finish()` completes means cancellation/abort: cut off audio immediately.
        if !self.finished {
            self.abort();
        }
    }
}

#[cfg(feature = "playback")]
#[async_trait]
impl AudioSink for SpeakerSink {
    async fn write(&mut self, chunk: AudioChunk) -> Result<()> {
        let Some(tx) = &self.tx else {
            return Ok(());
        };
        let mut samples_out = Vec::new();
        if chunk.format == self.device_format {
            if let Some(mut r) = self.resampler.take() {
                samples_out.extend_from_slice(&r.finish());
            }
            samples_out.extend_from_slice(&chunk.samples);
        } else {
            let needs_reset = self
                .resampler
                .as_ref()
                .is_none_or(|r| r.source() != chunk.format || r.target() != self.device_format);
            if needs_reset {
                if let Some(mut old) = self.resampler.take() {
                    samples_out.extend_from_slice(&old.finish());
                }
                self.resampler = Some(StreamResampler::new(chunk.format, self.device_format));
            }
            if let Some(r) = &mut self.resampler {
                samples_out.extend_from_slice(&r.process(&chunk.samples));
            }
        }
        if samples_out.is_empty() {
            return Ok(());
        }
        let f32s: Vec<f32> = samples_out
            .into_iter()
            .map(|s| f32::from(s) / 32768.0)
            .collect();
        let tx_clone = tx.clone();
        tokio::task::spawn_blocking(move || tx_clone.send(f32s))
            .await
            .map_err(|e| crate::error::Error::Playback(format!("speaker send join error: {e}")))?
            .map_err(|_| crate::error::Error::Playback("speaker thread closed".into()))?;
        Ok(())
    }

    async fn drain(&mut self) -> Result<()> {
        let queue = Arc::clone(&self.queue);
        let cancelled = Arc::clone(&self.cancelled);
        tokio::task::spawn_blocking(move || {
            while !cancelled.load(std::sync::atomic::Ordering::Acquire) {
                let empty = queue.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
                if empty {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        })
        .await
        .map_err(|e| crate::error::Error::Playback(format!("speaker drain join error: {e}")))?;
        Ok(())
    }

    async fn finish(&mut self) -> Result<()> {
        if let (Some(tx), Some(mut r)) = (&self.tx, self.resampler.take()) {
            let tail = r.finish();
            if !tail.is_empty() {
                let f32s: Vec<f32> = tail.into_iter().map(|s| f32::from(s) / 32768.0).collect();
                let tx_clone = tx.clone();
                let _ = tokio::task::spawn_blocking(move || tx_clone.send(f32s)).await;
            }
        }
        self.tx.take();
        if let Some(h) = self.handle.take() {
            tokio::task::spawn_blocking(move || h.join())
                .await
                .map_err(|e| crate::error::Error::Playback(format!("speaker join error: {e}")))?
                .map_err(|_| crate::error::Error::Playback("speaker thread panicked".into()))??;
        }
        self.finished = true;
        Ok(())
    }
}

#[cfg(all(test, feature = "playback"))]
mod playback_tests {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use super::*;
    use crate::stream::{SpeechStream, SpeechStreamOptions};
    use crate::types::{SynthesisRequest, TtsProvider, VoiceInfo};

    fn fake_speaker_sink(
        device_format: AudioFormat,
    ) -> (SpeakerSink, Arc<AtomicUsize>, Arc<AtomicBool>) {
        let max_queue_samples =
            (device_format.sample_rate as usize * device_format.channels as usize).max(1);
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<f32>>(0);
        let queue = Arc::new(Mutex::new(VecDeque::<f32>::new()));
        let cancelled = Arc::new(AtomicBool::new(false));
        let heard_samples = Arc::new(AtomicUsize::new(0));
        let speaker_done = Arc::new(AtomicBool::new(false));

        let queue_bg = Arc::clone(&queue);
        let cancelled_bg = Arc::clone(&cancelled);
        let heard_bg = Arc::clone(&heard_samples);
        let done_bg = Arc::clone(&speaker_done);
        let samples_per_10ms = max_queue_samples / 100;

        let handle = std::thread::spawn(move || -> Result<()> {
            let stop_cb = Arc::new(AtomicBool::new(false));
            let stop_cb_thread = Arc::clone(&stop_cb);
            let q_cb = Arc::clone(&queue_bg);
            let c_cb = Arc::clone(&cancelled_bg);
            let cb_thread = std::thread::spawn(move || {
                let start = Instant::now();
                let mut tick = 0u32;
                while !stop_cb_thread.load(Ordering::Acquire) {
                    tick += 1;
                    if !c_cb.load(Ordering::Acquire) {
                        let mut q = q_cb.lock().unwrap_or_else(|e| e.into_inner());
                        let mut loud = 0usize;
                        for _ in 0..samples_per_10ms {
                            if let Some(s) = q.pop_front()
                                && s != 0.0
                            {
                                loud += 1;
                            }
                        }
                        heard_bg.fetch_add(loud, Ordering::Relaxed);
                    }
                    let next = start + Duration::from_millis(10) * tick;
                    if let Some(wait) = next.checked_duration_since(Instant::now()) {
                        std::thread::sleep(wait);
                    }
                }
            });

            run_speaker_loop(rx, &queue_bg, &cancelled_bg, max_queue_samples);
            stop_cb.store(true, Ordering::Release);
            let _ = cb_thread.join();
            done_bg.store(true, Ordering::Release);
            Ok(())
        });

        let sink = SpeakerSink {
            tx: Some(tx),
            queue,
            cancelled,
            device_format,
            resampler: None,
            handle: Some(handle),
            finished: false,
        };
        (sink, heard_samples, speaker_done)
    }

    #[tokio::test]
    async fn speaker_plays_every_frame_of_small_resampled_chunks() {
        let (mut sink, heard, _) = fake_speaker_sink(AudioFormat::new(48_000, 2));
        // 100 ms at 24 kHz in chunks of 7 samples; the last output frame comes from `finish()`.
        for piece in [1000_i16; 2400].chunks(7) {
            sink.write(AudioChunk::new(piece.to_vec(), AudioFormat::PCM_24KHZ_MONO))
                .await
                .unwrap();
        }
        sink.finish().await.unwrap();
        assert_eq!(heard.load(Ordering::Relaxed), 4800 * 2);
    }

    struct CountingToneProvider {
        requests: Arc<AtomicUsize>,
        samples_per_sentence: usize,
    }

    #[async_trait]
    impl TtsProvider for CountingToneProvider {
        fn id(&self) -> &'static str {
            "counting-tone"
        }

        async fn synthesize(&self, _req: &SynthesisRequest) -> Result<Audio> {
            self.requests.fetch_add(1, Ordering::SeqCst);
            Ok(Audio::new(
                vec![4096; self.samples_per_sentence],
                AudioFormat::PCM_24KHZ_MONO,
            ))
        }

        async fn list_voices(&self) -> Result<Vec<VoiceInfo>> {
            Ok(vec![])
        }
    }

    #[tokio::test]
    async fn speaker_sink_cancel_during_finish_stops_playback_immediately() {
        let fmt = AudioFormat::new(24_000, 1);
        let (sink, heard, speaker_done) = fake_speaker_sink(fmt);
        let requests = Arc::new(AtomicUsize::new(0));
        // Single 0.8 s sentence fits under the 1 s buffer so `write()` finishes immediately
        // and `SpeakerSink::finish()` takes `self.tx` and enters the drain loop.
        let mut stream = SpeechStream::new(
            Arc::new(CountingToneProvider {
                requests: Arc::clone(&requests),
                samples_per_sentence: 19_200,
            }),
            sink,
            SpeechStreamOptions {
                min_sentence_chars: 5,
                prefetch: 2,
                ..Default::default()
            },
        );
        stream.feed("First sentence.").await.unwrap();
        let cancel_handle = stream.cancel_handle().unwrap();
        let finish_task = tokio::spawn(async move { stream.finish().await });

        // Wait until `finish()` is inside the drain loop (after `self.tx.take()`), then cancel.
        tokio::time::sleep(Duration::from_millis(120)).await;
        cancel_handle.cancel();
        let _ = finish_task.await;

        // Speaker thread must stop promptly after cancel, not play all 0.8 seconds.
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(
            speaker_done.load(Ordering::Acquire),
            "speaker thread must exit promptly on cancel during finish()"
        );
        // Must have heard far less than 0.5 s (12,000 samples) of the 0.8 s clip.
        assert!(
            heard.load(Ordering::Relaxed) < 12_000,
            "heard {} samples; cancel did not cut off audio",
            heard.load(Ordering::Relaxed)
        );
    }

    #[tokio::test]
    async fn speaker_sink_backpressure_limits_prefetch_ahead_of_playback() {
        let fmt = AudioFormat::new(24_000, 1);
        let (sink, _heard, _speaker_done) = fake_speaker_sink(fmt);
        let requests = Arc::new(AtomicUsize::new(0));
        let mut stream = SpeechStream::new(
            Arc::new(CountingToneProvider {
                requests: Arc::clone(&requests),
                samples_per_sentence: 24_000, // 1 s per sentence
            }),
            sink,
            SpeechStreamOptions {
                min_sentence_chars: 5,
                prefetch: 1,
                ..Default::default()
            },
        );

        let text = (1..=20)
            .map(|i| format!("Sentence number {i}. "))
            .collect::<String>();
        let feed_res = tokio::time::timeout(Duration::from_millis(300), stream.feed(&text)).await;
        assert!(
            feed_res.is_err(),
            "feed() should experience backpressure instead of requesting all 20 sentences immediately"
        );
        let made = requests.load(Ordering::SeqCst);
        stream.cancel();
        assert!(
            made < 10,
            "expected backpressure to cap ahead-of-playback requests (< 10), got {made}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn memory_sink_resamples_mismatched_chunks_statefully() {
        let target = AudioFormat::new(16_000, 1);
        let src = AudioFormat::PCM_24KHZ_MONO;
        let tone: Vec<i16> = (0..12_000)
            .map(|i| {
                let t = i as f64 / 24_000.0;
                ((2.0 * std::f64::consts::PI * 440.0 * t).sin() * 20_000.0).round() as i16
            })
            .collect();
        let expected_tail = Audio::new(tone.clone(), src).convert_format(target).samples;

        let mut sink = MemorySink::new();
        // Establish 16 kHz mono as the sink format, then stream 24 kHz chunks in 100-sample pieces.
        sink.write(AudioChunk::new(vec![0; 16], target))
            .await
            .unwrap();
        for piece in tone.chunks(100) {
            sink.write(AudioChunk::new(piece.to_vec(), src))
                .await
                .unwrap();
        }
        sink.finish().await.unwrap();
        let audio = sink.into_audio();
        assert_eq!(audio.format, target);
        assert_eq!(&audio.samples[..16], &[0; 16]);
        assert_eq!(&audio.samples[16..], expected_tail.as_slice());
    }
}
