class WordTiming:
    text: str
    offset_ms: int
    duration_ms: int
    estimated: bool

class VoiceInfo:
    id: str
    name: str
    locale: str | None
    gender: str
    provider: str

class Audio:
    sample_rate: int
    channels: int
    duration_ms: int
    timings: list[WordTiming]
    def pcm_bytes(self) -> bytes: ...
    def wav_bytes(self) -> bytes: ...
    def to_vtt(self, words_per_cue: int = 6) -> str: ...
    def write_wav(self, path: str) -> None: ...

class VoiceClient:
    provider_id: str
    @staticmethod
    def edge(voice: str | None = None) -> VoiceClient: ...
    @staticmethod
    def openai(
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        voice: str | None = None,
    ) -> VoiceClient: ...
    @staticmethod
    def elevenlabs(
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        voice: str | None = None,
    ) -> VoiceClient: ...
    def with_cache(self, cache_dir: str) -> VoiceClient: ...
    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        pitch: float | None = None,
        instructions: str | None = None,
        sample_rate: int | None = None,
        channels: int | None = None,
    ) -> Audio: ...
    async def list_voices(self) -> list[VoiceInfo]: ...

def split_sentences(text: str, min_chars: int = 20) -> list[str]: ...
