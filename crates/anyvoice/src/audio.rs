//! Explicit audio format, PCM/WAV encoding & decoding, resampling, and word timing metadata.

use std::io::Cursor;
use std::path::Path;
use std::time::Duration;

use futures::StreamExt;
use serde::{Deserialize, Serialize};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use crate::error::{Error, Result};

/// Describes the sample rate and channel layout of interleaved 16-bit signed PCM audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AudioFormat {
    /// Samples per second per channel (e.g. `24_000`, `44_100`, `48_000`).
    pub sample_rate: u32,
    /// Number of interleaved channels (`1` = mono, `2` = stereo).
    pub channels: u16,
}

impl AudioFormat {
    /// Standard 24 kHz mono format used by OpenAI TTS, Edge TTS, and ElevenLabs PCM.
    pub const PCM_24KHZ_MONO: Self = Self {
        sample_rate: 24_000,
        channels: 1,
    };

    /// Creates a new audio format.
    #[must_use]
    pub const fn new(sample_rate: u32, channels: u16) -> Self {
        Self {
            sample_rate,
            channels,
        }
    }

    /// Bytes per second for 16-bit signed PCM in this format.
    #[must_use]
    pub const fn bytes_per_second(self) -> usize {
        self.sample_rate as usize * self.channels as usize * 2
    }

    /// Duration of `sample_count` interleaved `i16` samples in this format.
    #[must_use]
    pub fn duration_of_samples(self, sample_count: usize) -> Duration {
        let frames_per_sec = u64::from(self.sample_rate) * u64::from(self.channels);
        if frames_per_sec == 0 {
            return Duration::ZERO;
        }
        let nanos = (sample_count as u128) * 1_000_000_000u128 / u128::from(frames_per_sec);
        Duration::from_nanos(nanos.min(u128::from(u64::MAX)) as u64)
    }
}

impl Default for AudioFormat {
    fn default() -> Self {
        Self::PCM_24KHZ_MONO
    }
}

/// Timing alignment for a spoken word or phrase relative to the start of the audio clip.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WordTiming {
    /// Spoken word or segment text.
    pub text: String,
    /// Start offset in milliseconds from the beginning of the audio.
    pub offset_ms: u64,
    /// Duration of the word in milliseconds.
    pub duration_ms: u64,
    /// `false` when emitted natively by the TTS engine (e.g. Edge `WordBoundary`),
    /// `true` when estimated proportionally from text and audio duration.
    #[serde(default)]
    pub estimated: bool,
}

/// Estimates word-level timings proportionally across `total_duration_ms` for providers that
/// do not emit native word-boundary metadata.
#[must_use]
pub fn estimate_word_timings(text: &str, total_duration_ms: u64) -> Vec<WordTiming> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() || total_duration_ms == 0 {
        return Vec::new();
    }
    let weights: Vec<f64> = words
        .iter()
        .map(|w| {
            let base = (w.chars().filter(|c| c.is_alphanumeric()).count().max(1)) as f64;
            let pause = if w.ends_with(['.', '!', '?']) {
                3.5
            } else if w.ends_with([',', ';', ':']) {
                1.8
            } else {
                0.5
            };
            base + pause
        })
        .collect();
    let total_weight: f64 = weights.iter().sum();
    let mut cursor = 0.0f64;
    let mut out = Vec::with_capacity(words.len());
    for (word, weight) in words.into_iter().zip(weights) {
        let share = (weight / total_weight) * (total_duration_ms as f64);
        let offset_ms = cursor.round() as u64;
        let duration_ms = share.round().max(1.0) as u64;
        cursor += share;
        out.push(WordTiming {
            text: word.to_string(),
            offset_ms: offset_ms.min(total_duration_ms),
            duration_ms: duration_ms.min(total_duration_ms.saturating_sub(offset_ms)),
            estimated: true,
        });
    }
    out
}

/// A single streamed chunk of PCM audio with explicit format and optional word timings.
#[derive(Debug, Clone)]
pub struct AudioChunk {
    /// Interleaved 16-bit signed little-endian PCM samples.
    pub samples: Vec<i16>,
    /// Explicit format of `samples`.
    pub format: AudioFormat,
    /// Word/sentence boundary timings emitted alongside this chunk.
    ///
    /// Offsets count from the start of the whole stream the chunk belongs to (one
    /// `synthesize_stream` call), not from the start of this chunk: providers often report a
    /// word only after the audio it belongs to has been sent. Sinks keep them as they are;
    /// [`crate::SpeechStream`] shifts each sentence's timings by where the sentence starts.
    pub timings: Vec<WordTiming>,
}

impl AudioChunk {
    /// Creates an audio chunk from `i16` samples.
    #[must_use]
    pub fn new(samples: Vec<i16>, format: AudioFormat) -> Self {
        Self {
            samples,
            format,
            timings: Vec::new(),
        }
    }

    /// Creates an audio chunk from raw little-endian `i16` PCM bytes.
    #[must_use]
    pub fn from_le_bytes(bytes: &[u8], format: AudioFormat) -> Self {
        Self::new(le_bytes_to_i16(bytes), format)
    }

    /// Returns `samples` as little-endian bytes.
    #[must_use]
    pub fn to_le_bytes(&self) -> Vec<u8> {
        i16_to_le_bytes(&self.samples)
    }

    /// Duration of this chunk.
    #[must_use]
    pub fn duration(&self) -> Duration {
        self.format.duration_of_samples(self.samples.len())
    }
}

/// Complete synthesized audio clip with explicit format and optional word-level timings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Audio {
    /// Interleaved 16-bit signed PCM samples.
    pub samples: Vec<i16>,
    /// Explicit sample rate and channel count.
    pub format: AudioFormat,
    /// Word/phrase timings aligned to the start of `samples` (when provided by the backend).
    pub timings: Vec<WordTiming>,
}

impl Audio {
    /// Creates a new `Audio` buffer.
    #[must_use]
    pub fn new(samples: Vec<i16>, format: AudioFormat) -> Self {
        Self {
            samples,
            format,
            timings: Vec::new(),
        }
    }

    /// Creates a new `Audio` buffer with word timings.
    #[must_use]
    pub fn with_timings(samples: Vec<i16>, format: AudioFormat, timings: Vec<WordTiming>) -> Self {
        Self {
            samples,
            format,
            timings,
        }
    }

    /// Creates `Audio` from raw little-endian 16-bit PCM bytes.
    #[must_use]
    pub fn from_pcm_le(bytes: &[u8], format: AudioFormat) -> Self {
        Self::new(le_bytes_to_i16(bytes), format)
    }

    /// Exact duration of the audio clip.
    #[must_use]
    pub fn duration(&self) -> Duration {
        self.format.duration_of_samples(self.samples.len())
    }

    /// Duration in milliseconds (rounded to nearest ms).
    #[must_use]
    pub fn duration_ms(&self) -> u64 {
        self.duration().as_millis() as u64
    }

    /// True if there are no audio samples.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Raw little-endian 16-bit PCM bytes.
    #[must_use]
    pub fn to_pcm_le(&self) -> Vec<u8> {
        i16_to_le_bytes(&self.samples)
    }

    /// Encodes this audio as a standard RIFF WAVE (`.wav`, PCM 16-bit) byte vector.
    #[must_use]
    pub fn to_wav_bytes(&self) -> Vec<u8> {
        encode_wav(&self.samples, self.format)
    }

    /// Writes this audio as a `.wav` file to `path` (creating parent directories if needed).
    pub fn write_wav(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, self.to_wav_bytes())?;
        Ok(())
    }

    /// Decodes a standard 16-bit PCM RIFF WAVE byte slice.
    pub fn from_wav_bytes(bytes: &[u8]) -> Result<Self> {
        decode_audio_bytes(bytes, Some("wav"))
    }

    /// Appends a streamed chunk: its samples go at the end (converted to this format), its
    /// timings are kept as they are (see [`AudioChunk::timings`]).
    pub fn append_chunk(&mut self, chunk: AudioChunk) {
        if chunk.format == self.format {
            self.samples.extend_from_slice(&chunk.samples);
        } else {
            let converted = Audio::new(chunk.samples, chunk.format).convert_format(self.format);
            self.samples.extend_from_slice(&converted.samples);
        }
        self.timings.extend(chunk.timings);
    }

    /// Appends another `Audio` clip to this one (resampling if formats differ) and shifts timings.
    pub fn append(&mut self, other: &Audio) {
        let offset_ms = self.duration_ms();
        let converted = if other.format == self.format {
            None
        } else {
            Some(other.convert_format(self.format))
        };
        let src = converted.as_ref().unwrap_or(other);
        self.samples.extend_from_slice(&src.samples);
        for t in &src.timings {
            self.timings.push(WordTiming {
                text: t.text.clone(),
                offset_ms: t.offset_ms.saturating_add(offset_ms),
                duration_ms: t.duration_ms,
                estimated: t.estimated,
            });
        }
    }

    /// Resamples and/or adjusts channel count (mono <-> stereo) to match `target`.
    #[must_use]
    pub fn convert_format(&self, target: AudioFormat) -> Self {
        if self.format == target {
            return self.clone();
        }
        // Step 1: channel conversion
        let ch_samples = convert_channels(&self.samples, self.format.channels, target.channels);
        // Step 2: linear interpolation resampling
        let resampled = if self.format.sample_rate == target.sample_rate {
            ch_samples
        } else {
            resample_linear(
                &ch_samples,
                target.channels,
                self.format.sample_rate,
                target.sample_rate,
            )
        };
        Self {
            samples: resampled,
            format: target,
            timings: self.timings.clone(),
        }
    }

    /// Formats `timings` into WebVTT subtitles (grouped into phrases of up to `words_per_cue`).
    #[must_use]
    pub fn to_vtt(&self, words_per_cue: usize) -> String {
        let mut out = String::from("WEBVTT\n\n");
        let mut cues = self.timings.chunks(words_per_cue.max(1)).peekable();
        while let Some(group) = cues.next() {
            let Some(first) = group.first() else {
                continue;
            };
            let Some(last) = group.last() else {
                continue;
            };
            let start = format_vtt_ts(first.offset_ms);
            let mut end_ms = last.offset_ms.saturating_add(last.duration_ms.max(100));
            if let Some(next) = cues.peek().and_then(|next| next.first()) {
                // A cue has to end after its start, or players drop it
                end_ms = end_ms.min(next.offset_ms.max(first.offset_ms.saturating_add(1)));
            }
            let end = format_vtt_ts(end_ms);
            let text: Vec<&str> = group.iter().map(|w| w.text.as_str()).collect();
            let text = escape_vtt(&text.join(" "));
            out.push_str(&format!("{start} --> {end}\n{text}\n\n"));
        }
        out
    }
}

/// Escapes what would start a tag, an entity or (`-->`) another cue.
fn escape_vtt(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn format_vtt_ts(ms: u64) -> String {
    let hours = ms / 3_600_000;
    let mins = (ms % 3_600_000) / 60_000;
    let secs = (ms % 60_000) / 1_000;
    let millis = ms % 1_000;
    format!("{hours:02}:{mins:02}:{secs:02}.{millis:03}")
}

/// Converts raw little-endian bytes to `i16` PCM samples (ignoring a trailing odd byte if any).
#[must_use]
pub fn le_bytes_to_i16(bytes: &[u8]) -> Vec<i16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| i16::from_le_bytes(c))
        .collect()
}

/// Converts `i16` PCM samples to raw little-endian bytes.
#[must_use]
pub fn i16_to_le_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Encodes interleaved 16-bit signed PCM samples into a RIFF WAVE header + payload.
#[must_use]
pub fn encode_wav(samples: &[i16], format: AudioFormat) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let byte_rate = format.sample_rate * u32::from(format.channels) * 2;
    let block_align = format.channels * 2;
    let riff_size = 36u32.saturating_add(data_len);

    let mut buf = Vec::with_capacity(44 + data_len as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM format = 1
    buf.extend_from_slice(&format.channels.to_le_bytes());
    buf.extend_from_slice(&format.sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    buf
}

/// Decodes MP3 or WAV audio bytes into canonical `i16` PCM [`Audio`] via `symphonia`.
pub fn decode_audio_bytes(bytes: &[u8], ext_hint: Option<&str>) -> Result<Audio> {
    if bytes.is_empty() {
        return Ok(Audio::new(Vec::new(), AudioFormat::PCM_24KHZ_MONO));
    }

    let mss = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = ext_hint {
        hint.with_extension(ext);
    }

    let mut format_reader = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| Error::Codec(format!("failed to probe audio stream: {e}")))?;

    let track = format_reader
        .default_track(TrackType::Audio)
        .ok_or_else(|| Error::Codec("no audio track found".to_string()))?;
    let track_id = track.id;
    let codec_params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| Error::Codec("audio track has no codec parameters".to_string()))?
        .clone();

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&codec_params, &AudioDecoderOptions::default())
        .map_err(|e| Error::Codec(format!("failed to create audio decoder: {e}")))?;

    let mut samples = Vec::new();
    let mut packet_samples: Vec<i16> = Vec::new();
    let mut out_format: Option<AudioFormat> = None;

    loop {
        let packet = match format_reader.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(Error::Codec(format!("packet read error: {e}"))),
        };

        if packet.track_id != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = decoded.spec();
                if out_format.is_none() {
                    out_format = Some(AudioFormat::new(
                        spec.rate(),
                        spec.channels().count().max(1) as u16,
                    ));
                }
                decoded.copy_to_vec_interleaved(&mut packet_samples);
                samples.extend_from_slice(&packet_samples);
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(Error::Codec(format!("decode error: {e}"))),
        }
    }

    let format = out_format.unwrap_or(AudioFormat::PCM_24KHZ_MONO);
    Ok(Audio::new(samples, format))
}

fn convert_channels(samples: &[i16], from: u16, to: u16) -> Vec<i16> {
    if from == to || from == 0 || to == 0 {
        return samples.to_vec();
    }
    match (from, to) {
        (1, 2) => {
            let mut out = Vec::with_capacity(samples.len() * 2);
            for &s in samples {
                out.push(s);
                out.push(s);
            }
            out
        }
        (2, 1) => samples
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| ((i32::from(c[0]) + i32::from(c[1])) / 2) as i16)
            .collect(),
        _ => {
            let from_u = from as usize;
            let to_u = to as usize;
            let frames = samples.len() / from_u;
            let mut out = Vec::with_capacity(frames * to_u);
            for f in 0..frames {
                let base = f * from_u;
                for c in 0..to_u {
                    out.push(samples[base + c.min(from_u - 1)]);
                }
            }
            out
        }
    }
}

/// Stateful streaming format converter (channel upmix/downmix + linear resampling) that preserves
/// the previous chunk's last frame and exact fractional position across chunk boundaries.
#[derive(Debug, Clone)]
pub struct StreamResampler {
    source: AudioFormat,
    target: AudioFormat,
    prev_frame: Vec<i16>,
    in_frames: u64,
    out_frames: u64,
}

impl StreamResampler {
    /// Creates a new stateful converter from `source` to `target`.
    #[must_use]
    pub fn new(source: AudioFormat, target: AudioFormat) -> Self {
        Self {
            source,
            target,
            prev_frame: Vec::new(),
            in_frames: 0,
            out_frames: 0,
        }
    }

    /// Returns the source format this converter was configured for.
    #[must_use]
    pub const fn source(&self) -> AudioFormat {
        self.source
    }

    /// Returns the target format this converter outputs.
    #[must_use]
    pub const fn target(&self) -> AudioFormat {
        self.target
    }

    /// Converts a chunk of interleaved `i16` samples in [`Self::source`] format into
    /// [`Self::target`] format, interpolating seamlessly across chunk boundaries.
    #[must_use]
    pub fn process(&mut self, samples: &[i16]) -> Vec<i16> {
        if samples.is_empty() {
            return Vec::new();
        }
        if self.source == self.target {
            return samples.to_vec();
        }
        let ch_samples = convert_channels(samples, self.source.channels, self.target.channels);
        if self.source.sample_rate == self.target.sample_rate {
            return ch_samples;
        }
        let ch = self.target.channels.max(1) as usize;
        let chunk_frames = ch_samples.len() / ch;
        if chunk_frames == 0 || self.source.sample_rate == 0 || self.target.sample_rate == 0 {
            return Vec::new();
        }

        let in_start = self.in_frames;
        let in_end = in_start + chunk_frames as u64;
        let from_rate = u128::from(self.source.sample_rate);
        let to_rate = u128::from(self.target.sample_rate);

        let est_frames = ((chunk_frames as u128 * to_rate) / from_rate + 2) as usize;
        let mut out = Vec::with_capacity(est_frames * ch);

        loop {
            let numer = u128::from(self.out_frames) * from_rate;
            let idx = (numer / to_rate) as u64;
            let rem = numer % to_rate;
            if rem == 0 {
                if idx >= in_end {
                    break;
                }
                let frame_a = if idx < in_start {
                    &self.prev_frame[..]
                } else {
                    let local = (idx - in_start) as usize;
                    &ch_samples[local * ch..(local + 1) * ch]
                };
                out.extend_from_slice(frame_a);
            } else {
                if idx + 1 >= in_end {
                    break;
                }
                let frac = rem as f64 / to_rate as f64;
                let frame_a = if idx < in_start {
                    &self.prev_frame[..]
                } else {
                    let local = (idx - in_start) as usize;
                    &ch_samples[local * ch..(local + 1) * ch]
                };
                let local_b = (idx + 1 - in_start) as usize;
                let frame_b = &ch_samples[local_b * ch..(local_b + 1) * ch];
                for c in 0..ch {
                    let a = f64::from(frame_a[c]);
                    let b = f64::from(frame_b[c]);
                    let v = (a + (b - a) * frac).round().clamp(-32768.0, 32767.0) as i16;
                    out.push(v);
                }
            }
            self.out_frames += 1;
        }

        let last_base = (chunk_frames - 1) * ch;
        self.prev_frame.clear();
        self.prev_frame
            .extend_from_slice(&ch_samples[last_base..last_base + ch]);
        self.in_frames = in_end;
        out
    }

    /// Flushes any trailing interpolated frames at the end of the audio stream.
    #[must_use]
    pub fn finish(&mut self) -> Vec<i16> {
        if self.in_frames == 0
            || self.source.sample_rate == self.target.sample_rate
            || self.source.sample_rate == 0
            || self.target.sample_rate == 0
            || self.prev_frame.is_empty()
        {
            return Vec::new();
        }
        let from_rate = u128::from(self.source.sample_rate);
        let to_rate = u128::from(self.target.sample_rate);
        let total_out_frames = ((u128::from(self.in_frames) * to_rate) / from_rate).max(1) as u64;
        let mut out = Vec::new();
        while self.out_frames < total_out_frames {
            out.extend_from_slice(&self.prev_frame);
            self.out_frames += 1;
        }
        out
    }
}

/// Wraps an [`crate::types::AudioStream`] with a stateful [`StreamResampler`] targeting `target`,
/// preserving sample continuity and duration across chunk boundaries.
pub fn resample_stream(
    stream: crate::types::AudioStream,
    target: AudioFormat,
) -> crate::types::AudioStream {
    struct State {
        stream: crate::types::AudioStream,
        target: AudioFormat,
        resampler: Option<StreamResampler>,
        done: bool,
    }

    let state = State {
        stream,
        target,
        resampler: None,
        done: false,
    };

    Box::pin(futures::stream::unfold(state, |mut st| async move {
        loop {
            if st.done {
                return None;
            }
            match st.stream.next().await {
                Some(Ok(mut chunk)) => {
                    if chunk.samples.is_empty() {
                        chunk.format = st.target;
                        return Some((Ok(chunk), st));
                    }
                    // Another format from here on: first the rest of the audio so far.
                    let mut samples = match &mut st.resampler {
                        Some(r) if r.source() != chunk.format => r.finish(),
                        _ => Vec::new(),
                    };
                    if chunk.format == st.target {
                        st.resampler = None;
                        if !samples.is_empty() {
                            samples.append(&mut chunk.samples);
                            chunk.samples = samples;
                        }
                        return Some((Ok(chunk), st));
                    }
                    let resampler = match &mut st.resampler {
                        Some(r) if r.source() == chunk.format => r,
                        slot => slot.insert(StreamResampler::new(chunk.format, st.target)),
                    };
                    samples.append(&mut resampler.process(&chunk.samples));
                    if samples.is_empty() && chunk.timings.is_empty() {
                        continue;
                    }
                    let out = AudioChunk {
                        samples,
                        format: st.target,
                        timings: chunk.timings,
                    };
                    return Some((Ok(out), st));
                }
                Some(Err(e)) => {
                    st.done = true;
                    return Some((Err(e), st));
                }
                None => {
                    st.done = true;
                    if let Some(mut r) = st.resampler.take() {
                        let tail = r.finish();
                        if !tail.is_empty() {
                            return Some((Ok(AudioChunk::new(tail, st.target)), st));
                        }
                    }
                    return None;
                }
            }
        }
    }))
}

fn resample_linear(samples: &[i16], channels: u16, from_rate: u32, to_rate: u32) -> Vec<i16> {
    let mut resampler = StreamResampler::new(
        AudioFormat::new(from_rate, channels),
        AudioFormat::new(to_rate, channels),
    );
    let mut out = resampler.process(samples);
    out.extend_from_slice(&resampler.finish());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_roundtrip_preserves_samples_and_format() {
        let samples: Vec<i16> = (0..2400)
            .map(|i| ((i as f32 * 0.1).sin() * 12_000.0) as i16)
            .collect();
        let audio = Audio::new(samples.clone(), AudioFormat::PCM_24KHZ_MONO);
        assert_eq!(audio.duration_ms(), 100);

        let wav = audio.to_wav_bytes();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");

        let decoded = Audio::from_wav_bytes(&wav).expect("wav decode");
        assert_eq!(decoded.format, AudioFormat::PCM_24KHZ_MONO);
        assert_eq!(decoded.samples, samples);
    }

    #[test]
    fn resample_and_channel_upmix() {
        let audio = Audio::new(vec![1000; 2400], AudioFormat::PCM_24KHZ_MONO);
        let stereo48 = audio.convert_format(AudioFormat::new(48_000, 2));
        assert_eq!(stereo48.format, AudioFormat::new(48_000, 2));
        assert_eq!(stereo48.samples.len(), 9600);
        assert_eq!(stereo48.duration_ms(), 100);
    }

    #[test]
    fn vtt_generation_from_word_timings() {
        let audio = Audio::with_timings(
            vec![0; 24_000],
            AudioFormat::PCM_24KHZ_MONO,
            vec![
                WordTiming {
                    text: "Hello".into(),
                    offset_ms: 0,
                    duration_ms: 350,
                    estimated: false,
                },
                WordTiming {
                    text: "world".into(),
                    offset_ms: 360,
                    duration_ms: 400,
                    estimated: false,
                },
            ],
        );
        let vtt = audio.to_vtt(4);
        assert!(vtt.starts_with("WEBVTT\n\n00:00:00.000 --> 00:00:00.760\nHello world\n"));
    }

    #[test]
    fn vtt_escapes_the_text_and_cues_do_not_overlap() {
        let timings = [
            ("AT&T", 0),
            ("<b>", 20),
            ("-->", 100),
            ("&lt;", 120),
            ("end", 120),
        ]
        .map(|(text, offset_ms)| WordTiming {
            text: text.into(),
            offset_ms,
            duration_ms: 20,
            estimated: false,
        });
        let audio = Audio::with_timings(Vec::new(), AudioFormat::PCM_24KHZ_MONO, timings.to_vec());
        assert_eq!(
            audio.to_vtt(2),
            "WEBVTT\n\n\
             00:00:00.000 --> 00:00:00.100\nAT&amp;T &lt;b&gt;\n\n\
             00:00:00.100 --> 00:00:00.120\n--&gt; &amp;lt;\n\n\
             00:00:00.120 --> 00:00:00.220\nend\n\n"
        );
    }

    #[test]
    fn estimated_timings_cover_full_duration() {
        let timings = estimate_word_timings("Hello, world! Ready now.", 2000);
        assert_eq!(timings.len(), 4);
        assert!(timings.iter().all(|t| t.estimated));
        assert_eq!(timings[0].offset_ms, 0);
        let last = timings.last().unwrap();
        assert!(last.offset_ms + last.duration_ms <= 2000);
        assert!(last.offset_ms + last.duration_ms >= 1990);
    }

    #[tokio::test]
    async fn stream_resampler_matches_oneshot_bit_for_bit_across_small_chunks() {
        // 1 second of a 440 Hz sine wave at 24 kHz mono.
        let tone: Vec<i16> = (0..24_000)
            .map(|i| {
                let t = i as f64 / 24_000.0;
                ((2.0 * std::f64::consts::PI * 440.0 * t).sin() * 20_000.0).round() as i16
            })
            .collect();
        let src = AudioFormat::PCM_24KHZ_MONO;
        let full = Audio::new(tone.clone(), src);

        for target in [
            AudioFormat::new(16_000, 1),
            AudioFormat::new(44_100, 2),
            AudioFormat::new(48_000, 2),
            AudioFormat::new(11_025, 1),
        ] {
            let expected = full.convert_format(target);

            // Stream in 100-sample (200-byte) chunks — where stateless resampling lost ~1% duration
            // and introduced discontinuities at every chunk boundary.
            let chunks: Vec<Result<AudioChunk>> = tone
                .chunks(100)
                .map(|c| Ok(AudioChunk::new(c.to_vec(), src)))
                .collect();
            let raw_stream: crate::types::AudioStream = Box::pin(futures::stream::iter(chunks));
            let mut resampled = resample_stream(raw_stream, target);

            let mut actual = Vec::new();
            while let Some(item) = resampled.next().await {
                let chunk = item.unwrap();
                assert_eq!(chunk.format, target);
                actual.extend_from_slice(&chunk.samples);
            }

            assert_eq!(
                actual.len(),
                expected.samples.len(),
                "length mismatch for target {target:?}"
            );
            assert_eq!(
                actual, expected.samples,
                "sample mismatch for target {target:?}"
            );
        }
    }

    #[tokio::test]
    async fn resample_stream_keeps_the_tail_when_the_format_changes() {
        let target = AudioFormat::new(48_000, 1);
        for (rate, expected) in [(48_000, 600 + 100), (24_000, 600 + 200)] {
            let chunks = [
                AudioChunk::new(vec![5; 100], AudioFormat::new(8_000, 1)),
                AudioChunk::new(vec![5; 100], AudioFormat::new(rate, 1)),
            ];
            let stream: crate::types::AudioStream = Box::pin(futures::stream::iter(chunks.map(Ok)));
            let samples: usize = resample_stream(stream, target)
                .map(|c| c.unwrap().samples.len())
                .fold(0, |sum, n| async move { sum + n })
                .await;
            assert_eq!(samples, expected, "8 kHz, then {rate} Hz");
        }
    }
}
