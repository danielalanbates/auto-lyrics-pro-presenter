"""Configuration management for Auto Lyrics Pro Presenter."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class AudioConfig:
    """Audio capture settings."""
    device_index: Optional[int] = None  # None = default input
    sample_rate: int = 16000  # Whisper expects 16kHz
    chunk_duration: float = 3.0  # seconds of audio to process at once
    buffer_size: int = 12  # seconds of audio to keep in buffer (≥ one slide span)


@dataclass
class WhisperConfig:
    """Whisper transcription settings."""
    # This said "~2.5s on 4 CPU threads — the only size that keeps up with the
    # 3s live hop". Measured on this machine, both halves are wrong: a 12s
    # window takes **3.47s** (p90 3.76s), which does not keep up with a 3s hop,
    # so windows are dropped; and it is not the only size that fits. base.en
    # runs the same window in 1.46s and tiny.en in 0.74s.
    #
    # Buffer length is not the lever it looks like — 12s and 4s cost the same
    # (3.47s against 3.79s), because faster-whisper pads every input to thirty
    # seconds internally. The model is the whole cost.
    #
    # base.en passed the same six-song soak: 100/100 slides on time, median lead
    # 4.46s against 4.09s here. It is not the default only because six songs is
    # a thin basis for changing one, and because the fast path for a song we
    # have a recording of is now `--chroma`, which does not transcribe at all.
    model_size: str = "distil-small.en"
    language: str = "en"
    compute_type: str = "int8"  # int8 keeps small.en real-time on CPU
    beam_size: int = 1
    temperature: float = 0.0
    # How the decoder is told the song's words (`lyric_engine.lyric_prompt`):
    # "words" — a list of the song's distinctive vocabulary; "lines" — the
    # lyric sheet (measured to be echoed back through a room); "none".
    prompt_style: str = os.getenv("AUTOLYRICS_PROMPT_STYLE", "words")
    # Against the decoder looping on a phrase it was primed with.
    repetition_penalty: float = float(os.getenv("AUTOLYRICS_REPETITION_PENALTY", "1.0"))
    no_repeat_ngram_size: int = int(os.getenv("AUTOLYRICS_NO_REPEAT_NGRAM", "0"))


@dataclass
class ProPresenterConfig:
    """ProPresenter connection settings."""
    host: str = "127.0.0.1"
    osc_port: int = 53000  # Default ProPresenter OSC port
    # PP 7/21 picks an ephemeral API port each launch; the bridge discovers
    # the real one via lsof when this default is unreachable.
    http_port: int = 53001
    password: Optional[str] = None
    use_osc: bool = False  # OSC is fallback-only: fire-and-forget, no read-back
    use_http: bool = True


@dataclass
class MatchingConfig:
    """Lyric matching settings."""
    confidence_threshold: float = 0.55  # Minimum confidence to trigger slide change
    min_words_match: int = 3  # Minimum transcribed words before matching
    debounce_seconds: float = 2.5  # Minimum time between slide advances
    auto_fire: bool = True  # Fire slide changes automatically vs. suggest-and-confirm
    lookahead_slides: int = 3  # How many slides ahead to consider
    # Forward-only by default: slide decks built in performance order encode
    # repeats as sequential slides, and back-jumps cause chorus oscillation.
    lookbehind_slides: int = 0
    next_slide_bias: float = 0.08  # Score bonus for the expected next slide
    jump_margin: float = 0.15  # Extra confidence required to jump 2+ slides
    soft_threshold: float = 0.42  # Sub-threshold matches can fire after repeated hits
    tie_epsilon: float = 0.08  # Prefer the earliest candidate within this of the best score
    soft_hits_step: int = 2  # Consecutive soft hits to fire the next slide
    soft_hits_jump: int = 4  # Consecutive soft hits to fire a 2+ jump

    # --- early advance -----------------------------------------------------
    # Whole-slide scoring is structurally LATE: slide N+1 can only outscore
    # slide N once the singer is already several words into N+1, so the slide
    # changes after the congregation needed it. Early advance instead tracks
    # how far through the CURRENT slide the singer has got, and fires the next
    # slide as soon as the second-to-last word is heard.
    early_fire: bool = True
    early_fire_words_from_end: int = 2  # 2 = fire on the second-to-last word
    early_fire_min_block: int = 2  # matched run of words needed to trust the alignment
    early_fire_min_coverage: float = 0.34  # fraction of the slide that must have matched
    early_fire_min_slide_words: int = 5  # below this a slide is too short to track

    # --- song start --------------------------------------------------------
    # Getting slide 0 up is the lowest-risk move in the whole product: the
    # song is audibly playing and the screen is blank. Scoring the noisy intro
    # against a garbled first slide routinely stalls under threshold and the
    # song then plays to the end with nothing shown — the worst failure there
    # is. After this many windows of actual singing, show slide 0 regardless.
    start_after_windows: int = 3


@dataclass
class AppConfig:
    """Main application configuration."""
    audio: AudioConfig = field(default_factory=AudioConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    propresenter: ProPresenterConfig = field(default_factory=ProPresenterConfig)
    matching: MatchingConfig = field(default_factory=MatchingConfig)
    songs_directory: Path = field(default_factory=lambda: Path.home() / "songs")
    log_level: str = "INFO"


def load_config(config_path: Optional[Path] = None) -> AppConfig:
    """Load configuration from YAML file or environment variables."""
    config = AppConfig()

    if config_path and config_path.exists():
        import yaml
        with open(config_path) as f:
            data = yaml.safe_load(f)
        # Override defaults with loaded config
        if "audio" in data:
            for k, v in data["audio"].items():
                setattr(config.audio, k, v)
        if "whisper" in data:
            for k, v in data["whisper"].items():
                setattr(config.whisper, k, v)
        if "propresenter" in data:
            for k, v in data["propresenter"].items():
                setattr(config.propresenter, k, v)
        if "matching" in data:
            for k, v in data["matching"].items():
                setattr(config.matching, k, v)

    # Environment variables override everything
    if os.getenv("PP_HOST"):
        config.propresenter.host = os.getenv("PP_HOST", config.propresenter.host)
    if os.getenv("PP_OSC_PORT"):
        config.propresenter.osc_port = int(os.getenv("PP_OSC_PORT", config.propresenter.osc_port))
    if os.getenv("LOG_LEVEL"):
        config.log_level = os.getenv("LOG_LEVEL", config.log_level)

    return config
