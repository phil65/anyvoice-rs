//! Async Python bindings for `anyvoice` via PyO3 + `pyo3-async-runtimes`.

use std::path::PathBuf;
use std::sync::Arc;

use anyvoice::{
    Audio as CoreAudio, AudioFormat, AudioStream, CachedProvider, EdgeProvider, ElevenLabsProvider,
    OpenAiProvider, SynthesisRequest, TtsProvider, VoiceInfo as CoreVoiceInfo,
    WordTiming as CoreWordTiming,
};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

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

    /// Synthesizes `text` asynchronously and returns an `Audio` object.
    #[pyo3(signature = (text, *, voice=None, speed=None, pitch=None, instructions=None, sample_rate=None, channels=None))]
    fn synthesize<'py>(
        &self,
        py: Python<'py>,
        text: String,
        voice: Option<String>,
        speed: Option<f32>,
        pitch: Option<f32>,
        instructions: Option<String>,
        sample_rate: Option<u32>,
        channels: Option<u16>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let provider = Arc::clone(&self.provider);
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
        if let Some(i) = instructions {
            req = req.instructions(i);
        }
        if sample_rate.is_some() || channels.is_some() {
            req = req.format(AudioFormat::new(
                sample_rate.unwrap_or(24_000),
                channels.unwrap_or(1),
            ));
        }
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

#[pyfunction]
#[pyo3(signature = (text, min_chars=20))]
fn split_sentences(text: String, min_chars: usize) -> Vec<String> {
    anyvoice::split_sentences(&text, min_chars)
}

#[pymodule]
fn _anyvoice_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVoiceClient>()?;
    m.add_class::<PyAudio>()?;
    m.add_class::<PyWordTiming>()?;
    m.add_class::<PyVoiceInfo>()?;
    m.add_function(wrap_pyfunction!(split_sentences, m)?)?;
    Ok(())
}
