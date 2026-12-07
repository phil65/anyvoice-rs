//! Pluggable audio output sinks (in-memory buffer, WAV file, callback, optional cpal speaker).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;

use crate::audio::{Audio, AudioChunk, AudioFormat, WordTiming};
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
}

impl MemorySink {
    /// Creates an empty memory sink.
    #[must_use]
    pub fn new() -> Self {
        Self { audio: None }
    }

    /// Consumes the sink and returns the accumulated [`Audio`] clip.
    #[must_use]
    pub fn into_audio(self) -> Audio {
        self.audio
            .unwrap_or_else(|| Audio::new(Vec::new(), AudioFormat::PCM_24KHZ_MONO))
    }
}

#[async_trait]
impl AudioSink for MemorySink {
    async fn write(&mut self, chunk: AudioChunk) -> Result<()> {
        match &mut self.audio {
            Some(acc) => acc.append_chunk(chunk),
            None => {
                self.audio = Some(Audio::with_timings(
                    chunk.samples,
                    chunk.format,
                    chunk.timings,
                ));
            }
        }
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
        match &mut guard.audio {
            Some(acc) => acc.append_chunk(chunk),
            None => {
                guard.audio = Some(Audio::with_timings(
                    chunk.samples,
                    chunk.format,
                    chunk.timings,
                ));
            }
        }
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

/// Speaker playback sink backed by `cpal` (cross-platform, no PortAudio dependency).
#[cfg(feature = "playback")]
pub struct SpeakerSink {
    tx: Option<std::sync::mpsc::SyncSender<Vec<f32>>>,
    queue: Arc<Mutex<std::collections::VecDeque<f32>>>,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    device_format: AudioFormat,
    handle: Option<std::thread::JoinHandle<Result<()>>>,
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
        let sample_rate = supported.sample_rate().0;
        let channels = supported.channels();
        let device_format = AudioFormat::new(sample_rate, channels);

        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<f32>>(32);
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
                    &config,
                    move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                        if c_cb.load(Ordering::Relaxed) {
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

                while let Ok(buf) = rx.recv() {
                    if cancelled_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    let mut q = queue_bg.lock().unwrap_or_else(|e| e.into_inner());
                    q.extend(buf);
                }
                if !cancelled_bg.load(Ordering::Relaxed) {
                    // Drain remaining audio smoothly before dropping stream.
                    loop {
                        if cancelled_bg.load(Ordering::Relaxed) {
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
                    if !cancelled_bg.load(Ordering::Relaxed) {
                        std::thread::sleep(std::time::Duration::from_millis(40));
                    }
                }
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
            handle: Some(handle),
        })
    }

    /// Immediately silences and discards any queued audio.
    pub fn abort(&mut self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.tx.take();
    }
}

#[cfg(feature = "playback")]
impl Drop for SpeakerSink {
    fn drop(&mut self) {
        // Dropping before `finish()` means cancellation/abort: cut off buffered audio immediately.
        if self.tx.is_some() {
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
        let converted = Audio::new(chunk.samples, chunk.format).convert_format(self.device_format);
        let f32s: Vec<f32> = converted
            .samples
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
            while !cancelled.load(std::sync::atomic::Ordering::Relaxed) {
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
        self.tx.take();
        if let Some(h) = self.handle.take() {
            tokio::task::spawn_blocking(move || h.join())
                .await
                .map_err(|e| crate::error::Error::Playback(format!("speaker join error: {e}")))?
                .map_err(|_| crate::error::Error::Playback("speaker thread panicked".into()))??;
        }
        Ok(())
    }
}
