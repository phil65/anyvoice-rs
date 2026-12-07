//! Async Python bindings for `anyvoice` via PyO3 + `pyo3-async-runtimes`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex as StdMutex};

#[cfg(feature = "playback")]
use anyvoice::SpeakerSink;
use anyvoice::{
    Audio as CoreAudio, AudioFormat, AudioStream, CachedProvider, CancelHandle, CartesiaProvider,
    DeepgramProvider, EdgeProvider, ElevenLabsProvider, GeminiProvider, OpenAiProvider,
    OpenRouterProvider, SharedMemorySink, SpeechStream as CoreSpeechStream, SpeechStreamOptions,
    StreamMode, SynthesisRequest, TtsProvider, VoiceInfo as CoreVoiceInfo, WavFileSink,
    WordTiming as CoreWordTiming,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use tokio::sync::Mutex as AsyncMutex;

struct DynProvider(Arc<dyn TtsProvider>);

#[async_trait::async_trait]
impl TtsProvider for DynProvider {
    fn id(&self) -> &'static str {
        self.0.id()
    }
    fn cache_discriminator(&self) -> String {
        self.0.cache_discriminator()
    }
    async fn synthesize(&self, req: &SynthesisRequest) -> anyvoice::Result<CoreAudio> {
        self.0.synthesize(req).await
    }
    async fn synthesize_stream(&self, req: &SynthesisRequest) -> anyvoice::Result<AudioStream> {
        self.0.synthesize_stream(req).await
    }
    async fn list_voices(&self) -> anyvoice::Result<Vec<CoreVoiceInfo>> {
        self.0.list_voices().await
    }
}

fn to_py_err(e: anyvoice::Error) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn parse_mode(mode: &str) -> PyResult<StreamMode> {
    match mode {
        "sync_sentence" => Ok(StreamMode::SyncSentence),
        "sync_run" => Ok(StreamMode::SyncRun),
        "async_queue" => Ok(StreamMode::AsyncQueue),
        other => Err(PyValueError::new_err(format!(
            "invalid mode {other:?}; expected 'sync_sentence', 'sync_run', or 'async_queue'"
        ))),
    }
}

#[derive(Clone)]
enum SinkSpec {
    Speaker,
    Wav(PathBuf),
    Memory,
}

fn parse_sink(sink: &str, wav_path: Option<String>) -> PyResult<SinkSpec> {
    match sink {
        "speaker" => Ok(SinkSpec::Speaker),
        "wav" => {
            let p = wav_path
                .ok_or_else(|| PyValueError::new_err("wav_path is required when sink='wav'"))?;
            Ok(SinkSpec::Wav(PathBuf::from(p)))
        }
        "memory" => Ok(SinkSpec::Memory),
        other => Err(PyValueError::new_err(format!(
            "invalid sink {other:?}; expected 'speaker', 'wav', or 'memory'"
        ))),
    }
}

#[pyclass(name = "WordTiming", frozen, from_py_object)]
#[derive(Clone)]
struct PyWordTiming {
    #[pyo3(get)]
    text: String,
    #[pyo3(get)]
    offset_ms: u64,
    #[pyo3(get)]
    duration_ms: u64,
    #[pyo3(get)]
    estimated: bool,
}

impl From<CoreWordTiming> for PyWordTiming {
    fn from(t: CoreWordTiming) -> Self {
        Self {
            text: t.text,
            offset_ms: t.offset_ms,
            duration_ms: t.duration_ms,
            estimated: t.estimated,
        }
    }
}

#[pyclass(name = "VoiceInfo", frozen, from_py_object)]
#[derive(Clone)]
struct PyVoiceInfo {
    #[pyo3(get)]
    id: String,
    #[pyo3(get)]
    name: String,
    #[pyo3(get)]
    locale: Option<String>,
    #[pyo3(get)]
    gender: String,
    #[pyo3(get)]
    provider: String,
}

impl From<CoreVoiceInfo> for PyVoiceInfo {
    fn from(v: CoreVoiceInfo) -> Self {
        Self {
            id: v.id,
            name: v.name,
            locale: v.locale,
            gender: format!("{:?}", v.gender).to_lowercase(),
            provider: v.provider,
        }
    }
}

#[pyclass(name = "Audio")]
struct PyAudio {
    inner: CoreAudio,
}

#[pymethods]
impl PyAudio {
    #[getter]
    fn sample_rate(&self) -> u32 {
        self.inner.format.sample_rate
    }

    #[getter]
    fn channels(&self) -> u16 {
        self.inner.format.channels
    }

    #[getter]
    fn duration_ms(&self) -> u64 {
        self.inner.duration_ms()
    }

    #[getter]
    fn timings(&self) -> Vec<PyWordTiming> {
        self.inner
            .timings
            .iter()
            .cloned()
            .map(PyWordTiming::from)
            .collect()
    }

    /// Raw little-endian 16-bit signed PCM bytes.
    fn pcm_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_pcm_le())
    }

    /// Complete RIFF WAVE (`.wav`) bytes.
    fn wav_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_wav_bytes())
    }

    /// Formats word timings as WebVTT subtitles.
    #[pyo3(signature = (words_per_cue=6))]
    fn to_vtt(&self, words_per_cue: usize) -> String {
        self.inner.to_vtt(words_per_cue)
    }

    /// Writes a `.wav` file to `path`.
    fn write_wav(&self, path: String) -> PyResult<()> {
        self.inner.write_wav(&path).map_err(to_py_err)
    }
}

/// Pipelined streaming TTS session (async context manager).
#[pyclass(name = "SpeechStream")]
struct PySpeechStream {
    provider: Arc<dyn TtsProvider>,
    sink_spec: SinkSpec,
    options: SpeechStreamOptions,
    mode_name: String,
    active: Arc<AsyncMutex<Option<CoreSpeechStream<DynProvider>>>>,
    cancel_handle: Arc<StdMutex<Option<CancelHandle>>>,
    memory_sink: Arc<StdMutex<Option<SharedMemorySink>>>,
}

impl PySpeechStream {
    async fn start_inner(
        provider: Arc<dyn TtsProvider>,
        sink_spec: SinkSpec,
        options: SpeechStreamOptions,
        active: Arc<AsyncMutex<Option<CoreSpeechStream<DynProvider>>>>,
        cancel_handle: Arc<StdMutex<Option<CancelHandle>>>,
        memory_sink: Arc<StdMutex<Option<SharedMemorySink>>>,
    ) -> PyResult<()> {
        let mut guard = active.lock().await;
        if guard.is_some() {
            return Ok(());
        }
        let dyn_provider = Arc::new(DynProvider(provider));
        let stream = match sink_spec {
            SinkSpec::Speaker => {
                #[cfg(feature = "playback")]
                {
                    let sink = tokio::task::spawn_blocking(SpeakerSink::open_default)
                        .await
                        .map_err(|e| {
                            PyRuntimeError::new_err(format!("speaker init join error: {e}"))
                        })?
                        .map_err(to_py_err)?;
                    CoreSpeechStream::new(dyn_provider, sink, options)
                }
                #[cfg(not(feature = "playback"))]
                {
                    return Err(PyRuntimeError::new_err(
                        "anyvoice-rs was built without the 'playback' feature",
                    ));
                }
            }
            SinkSpec::Wav(path) => {
                CoreSpeechStream::new(dyn_provider, WavFileSink::new(path), options)
            }
            SinkSpec::Memory => {
                let sink = SharedMemorySink::new();
                *memory_sink.lock().unwrap_or_else(|e| e.into_inner()) = Some(sink.clone());
                CoreSpeechStream::new(dyn_provider, sink, options)
            }
        };
        *cancel_handle.lock().unwrap_or_else(|e| e.into_inner()) = stream.cancel_handle();
        *guard = Some(stream);
        Ok(())
    }
}

#[pymethods]
impl PySpeechStream {
    #[getter]
    fn mode(&self) -> &str {
        &self.mode_name
    }

    fn __aenter__<'py>(slf: Py<Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (provider, sink_spec, options, active, cancel_handle, memory_sink) = {
            let borrowed = slf.borrow(py);
            (
                Arc::clone(&borrowed.provider),
                borrowed.sink_spec.clone(),
                borrowed.options.clone(),
                Arc::clone(&borrowed.active),
                Arc::clone(&borrowed.cancel_handle),
                Arc::clone(&borrowed.memory_sink),
            )
        };
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            Self::start_inner(
                provider,
                sink_spec,
                options,
                active,
                cancel_handle,
                memory_sink,
            )
            .await?;
            Ok(slf)
        })
    }

    #[pyo3(signature = (exc_type=None, _exc_val=None, _exc_tb=None))]
    fn __aexit__<'py>(
        &self,
        py: Python<'py>,
        exc_type: Option<Bound<'py, PyAny>>,
        _exc_val: Option<Bound<'py, PyAny>>,
        _exc_tb: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let had_exc = exc_type.is_some();
        let active = Arc::clone(&self.active);
        let cancel_handle = Arc::clone(&self.cancel_handle);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            if had_exc {
                if let Some(handle) = cancel_handle
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                {
                    handle.cancel();
                }
                let mut guard = active.lock().await;
                if let Some(mut s) = guard.take() {
                    s.cancel();
                }
                return Ok(());
            }
            let mut guard = active.lock().await;
            if let Some(stream) = guard.as_mut() {
                stream.finish_in_place().await.map_err(to_py_err)?;
            }
            Ok(())
        })
    }

    /// Feeds incremental text (e.g. an LLM token delta) into the sentence splitter & synthesizer.
    fn feed<'py>(&self, py: Python<'py>, text: String) -> PyResult<Bound<'py, PyAny>> {
        let provider = Arc::clone(&self.provider);
        let sink_spec = self.sink_spec.clone();
        let options = self.options.clone();
        let active = Arc::clone(&self.active);
        let cancel_handle = Arc::clone(&self.cancel_handle);
        let memory_sink = Arc::clone(&self.memory_sink);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            Self::start_inner(
                provider,
                sink_spec,
                options,
                Arc::clone(&active),
                cancel_handle,
                memory_sink,
            )
            .await?;
            let mut guard = active.lock().await;
            if let Some(stream) = guard.as_mut() {
                stream.feed(&text).await.map_err(to_py_err)?;
            }
            Ok(())
        })
    }

    /// Flushes remaining buffered text and finishes according to `mode`.
    fn finish<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let active = Arc::clone(&self.active);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let mut guard = active.lock().await;
            if let Some(stream) = guard.as_mut() {
                stream.finish_in_place().await.map_err(to_py_err)?;
            }
            Ok(())
        })
    }

    /// Waits for background playback to complete (useful after `async_queue` exit).
    fn wait_closed<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let active = Arc::clone(&self.active);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let mut guard = active.lock().await;
            if let Some(stream) = guard.as_mut() {
                stream.wait_closed().await.map_err(to_py_err)?;
            }
            Ok(())
        })
    }

    /// Immediately cancels all pending synthesis and cuts off active speaker playback.
    fn cancel<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(handle) = self
            .cancel_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            handle.cancel();
        }
        let active = Arc::clone(&self.active);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let mut guard = active.lock().await;
            if let Some(mut stream) = guard.take() {
                stream.cancel();
            }
            Ok(())
        })
    }

    /// Returns accumulated `Audio` when `sink='memory'` (or `None` for other sinks).
    fn audio(&self) -> Option<PyAudio> {
        let guard = self.memory_sink.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(|s| PyAudio {
            inner: s.snapshot(),
        })
    }
}

#[pyclass(name = "VoiceClient")]
struct PyVoiceClient {
    provider: Arc<dyn TtsProvider>,
}

#[pymethods]
impl PyVoiceClient {
    /// Creates a free Microsoft Edge Neural TTS client (no API key required).
    #[staticmethod]
    #[pyo3(signature = (voice=None))]
    fn edge(voice: Option<String>) -> Self {
        let mut p = EdgeProvider::new();
        if let Some(v) = voice {
            p = p.with_default_voice(v);
        }
        Self {
            provider: Arc::new(p),
        }
    }

    /// Creates an OpenAI (or OpenAI-compatible) TTS client.
    #[staticmethod]
    #[pyo3(signature = (*, api_key=None, base_url=None, model=None, voice=None))]
    fn openai(
        api_key: Option<String>,
        base_url: Option<String>,
        model: Option<String>,
        voice: Option<String>,
    ) -> PyResult<Self> {
        let mut p = match api_key {
            Some(k) => OpenAiProvider::new(k),
            None if base_url.is_some() && std::env::var("OPENAI_API_KEY").is_err() => {
                OpenAiProvider::new("local")
            }
            None => OpenAiProvider::from_env().map_err(to_py_err)?,
        };
        if let Some(u) = base_url {
            p = p.with_base_url(u);
        }
        if let Some(m) = model {
            p = p.with_model(m);
        }
        if let Some(v) = voice {
            p = p.with_default_voice(v);
        }
        Ok(Self {
            provider: Arc::new(p),
        })
    }

    /// Creates an OpenRouter TTS client (`OPENROUTER_API_KEY`).
    #[staticmethod]
    #[pyo3(signature = (*, api_key=None, base_url=None, model=None, voice=None))]
    fn openrouter(
        api_key: Option<String>,
        base_url: Option<String>,
        model: Option<String>,
        voice: Option<String>,
    ) -> PyResult<Self> {
        let mut p = match api_key {
            Some(k) => OpenRouterProvider::new(k),
            None => OpenRouterProvider::from_env().map_err(to_py_err)?,
        };
        if let Some(u) = base_url {
            p = p.with_base_url(u);
        }
        if let Some(m) = model {
            p = p.with_model(m);
        }
        if let Some(v) = voice {
            p = p.with_default_voice(v);
        }
        Ok(Self {
            provider: Arc::new(p),
        })
    }

    /// Creates an ElevenLabs TTS client.
    #[staticmethod]
    #[pyo3(signature = (*, api_key=None, base_url=None, model=None, voice=None))]
    fn elevenlabs(
        api_key: Option<String>,
        base_url: Option<String>,
        model: Option<String>,
        voice: Option<String>,
    ) -> PyResult<Self> {
        let mut p = match api_key {
            Some(k) => ElevenLabsProvider::new(k),
            None => ElevenLabsProvider::from_env().map_err(to_py_err)?,
        };
        if let Some(u) = base_url {
            p = p.with_base_url(u);
        }
        if let Some(m) = model {
            p = p.with_model(m);
        }
        if let Some(v) = voice {
            p = p.with_default_voice(v);
        }
        Ok(Self {
            provider: Arc::new(p),
        })
    }

    /// Creates a Google Gemini TTS client (`GEMINI_API_KEY` or `GOOGLE_API_KEY`).
    #[staticmethod]
    #[pyo3(signature = (*, api_key=None, base_url=None, model=None, voice=None, language_code=None))]
    fn gemini(
        api_key: Option<String>,
        base_url: Option<String>,
        model: Option<String>,
        voice: Option<String>,
        language_code: Option<String>,
    ) -> PyResult<Self> {
        let mut p = match api_key {
            Some(k) => GeminiProvider::new(k),
            None => GeminiProvider::from_env().map_err(to_py_err)?,
        };
        if let Some(u) = base_url {
            p = p.with_base_url(u);
        }
        if let Some(m) = model {
            p = p.with_model(m);
        }
        if let Some(v) = voice {
            p = p.with_default_voice(v);
        }
        if let Some(l) = language_code {
            p = p.with_language_code(l);
        }
        Ok(Self {
            provider: Arc::new(p),
        })
    }

    /// Creates a Cartesia Sonic streaming TTS client with native word timestamps (`CARTESIA_API_KEY`).
    #[staticmethod]
    #[pyo3(signature = (*, api_key=None, base_url=None, model=None, voice=None, language=None, api_version=None))]
    fn cartesia(
        api_key: Option<String>,
        base_url: Option<String>,
        model: Option<String>,
        voice: Option<String>,
        language: Option<String>,
        api_version: Option<String>,
    ) -> PyResult<Self> {
        let mut p = match api_key {
            Some(k) => CartesiaProvider::new(k),
            None => CartesiaProvider::from_env().map_err(to_py_err)?,
        };
        if let Some(u) = base_url {
            p = p.with_base_url(u);
        }
        if let Some(m) = model {
            p = p.with_model(m);
        }
        if let Some(v) = voice {
            p = p.with_default_voice(v);
        }
        if let Some(l) = language {
            p = p.with_language(l);
        }
        if let Some(ver) = api_version {
            p = p.with_api_version(ver);
        }
        Ok(Self {
            provider: Arc::new(p),
        })
    }

    /// Creates a Deepgram Aura-2 streaming TTS client (`DEEPGRAM_API_KEY`).
    #[staticmethod]
    #[pyo3(signature = (*, api_key=None, base_url=None, voice=None))]
    fn deepgram(
        api_key: Option<String>,
        base_url: Option<String>,
        voice: Option<String>,
    ) -> PyResult<Self> {
        let mut p = match api_key {
            Some(k) => DeepgramProvider::new(k),
            None => DeepgramProvider::from_env().map_err(to_py_err)?,
        };
        if let Some(u) = base_url {
            p = p.with_base_url(u);
        }
        if let Some(v) = voice {
            p = p.with_default_voice(v);
        }
        Ok(Self {
            provider: Arc::new(p),
        })
    }

    /// Wraps this client with a content-addressed SHA-256 disk cache.
    fn with_cache(&self, cache_dir: String) -> Self {
        let cached = CachedProvider::new(
            DynProvider(Arc::clone(&self.provider)),
            PathBuf::from(cache_dir),
        );
        Self {
            provider: Arc::new(cached),
        }
    }

    #[getter]
    fn provider_id(&self) -> String {
        self.provider.id().to_string()
    }

    /// Creates a pipelined `SpeechStream` (async context manager) for incremental text streaming.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        *,
        sink="speaker",
        wav_path=None,
        mode="sync_run",
        min_sentence_chars=20,
        prefetch=2,
        voice=None,
        speed=None,
        pitch=None,
        volume=None,
        instructions=None,
        sample_rate=None,
        channels=None,
    ))]
    fn stream(
        &self,
        sink: &str,
        wav_path: Option<String>,
        mode: &str,
        min_sentence_chars: usize,
        prefetch: usize,
        voice: Option<String>,
        speed: Option<f32>,
        pitch: Option<f32>,
        volume: Option<f32>,
        instructions: Option<String>,
        sample_rate: Option<u32>,
        channels: Option<u16>,
    ) -> PyResult<PySpeechStream> {
        let sink_spec = parse_sink(sink, wav_path)?;
        let parsed_mode = parse_mode(mode)?;
        let template = build_request(
            String::new(),
            voice,
            speed,
            pitch,
            volume,
            instructions,
            sample_rate,
            channels,
        );
        Ok(PySpeechStream {
            provider: Arc::clone(&self.provider),
            sink_spec,
            options: SpeechStreamOptions {
                template,
                min_sentence_chars,
                prefetch,
                mode: parsed_mode,
            },
            mode_name: mode.to_string(),
            active: Arc::new(AsyncMutex::new(None)),
            cancel_handle: Arc::new(StdMutex::new(None)),
            memory_sink: Arc::new(StdMutex::new(None)),
        })
    }

    /// Synthesizes `text` asynchronously and returns an `Audio` object.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (text, *, voice=None, speed=None, pitch=None, volume=None, instructions=None, sample_rate=None, channels=None))]
    fn synthesize<'py>(
        &self,
        py: Python<'py>,
        text: String,
        voice: Option<String>,
        speed: Option<f32>,
        pitch: Option<f32>,
        volume: Option<f32>,
        instructions: Option<String>,
        sample_rate: Option<u32>,
        channels: Option<u16>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let provider = Arc::clone(&self.provider);
        let req = build_request(
            text,
            voice,
            speed,
            pitch,
            volume,
            instructions,
            sample_rate,
            channels,
        );
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let audio = provider.synthesize(&req).await.map_err(to_py_err)?;
            Ok(PyAudio { inner: audio })
        })
    }

    /// Lists available voices asynchronously.
    fn list_voices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let provider = Arc::clone(&self.provider);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let voices = provider.list_voices().await.map_err(to_py_err)?;
            Ok(voices
                .into_iter()
                .map(PyVoiceInfo::from)
                .collect::<Vec<_>>())
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_request(
    text: String,
    voice: Option<String>,
    speed: Option<f32>,
    pitch: Option<f32>,
    volume: Option<f32>,
    instructions: Option<String>,
    sample_rate: Option<u32>,
    channels: Option<u16>,
) -> SynthesisRequest {
    let mut req = SynthesisRequest::new(text);
    if let Some(v) = voice {
        req = req.voice(v);
    }
    if let Some(s) = speed {
        req = req.speed(s);
    }
    if let Some(p) = pitch {
        req = req.pitch(p);
    }
    if let Some(vol) = volume {
        req = req.volume(vol);
    }
    if let Some(i) = instructions {
        req = req.instructions(i);
    }
    if sample_rate.is_some() || channels.is_some() {
        req = req.format(AudioFormat::new(
            sample_rate.unwrap_or(24_000),
            channels.unwrap_or(1),
        ));
    }
    req
}

#[pyfunction]
#[pyo3(signature = (text, min_chars=20))]
fn split_sentences(text: String, min_chars: usize) -> Vec<String> {
    anyvoice::split_sentences(&text, min_chars)
}

#[pymodule]
fn _anyvoice_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVoiceClient>()?;
    m.add_class::<PySpeechStream>()?;
    m.add_class::<PyAudio>()?;
    m.add_class::<PyWordTiming>()?;
    m.add_class::<PyVoiceInfo>()?;
    m.add_function(wrap_pyfunction!(split_sentences, m)?)?;
    Ok(())
}
