import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import yaml


BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(__file__).resolve().parent / "config"
PROFILES = {
    "small": "small.yaml",
    "medium": "medium.yaml",
    "large": "large.yaml",
}


@dataclass(frozen=True)
class Settings:
    profile: str
    model_name: str
    model_path: Path
    language: str
    sample_rate: int
    block_ms: int
    buffer_seconds: float
    min_audio_seconds: float
    preview_window_seconds: float
    transcribe_interval: float
    cpu_threads: int
    device: str
    compute_type: str
    beam_size: int
    best_of: int
    preview_beam_size: int
    preview_best_of: int
    without_timestamps: bool
    condition_on_previous_text: bool
    preview_condition_on_previous_text: bool
    log_prob_threshold: float
    no_speech_threshold: float
    hallucination_silence_threshold: float
    initial_prompt: str
    input_gain: float
    normalize_target_peak: float
    min_normalize_peak: float
    max_normalize_gain: float
    tts_enabled: bool
    tts_voice: str
    tts_rate: int
    ui_refresh_ms: int
    transcript_history_lines: int


DEFAULTS = {
    "language": "sv",
    "sample_rate": 16000,
    "block_ms": 40,
    "buffer_seconds": 8.0,
    "min_audio_seconds": 0.80,
    "preview_window_seconds": 4.0,
    "transcribe_interval": 0.50,
    "cpu_threads": min(12, os.cpu_count() or 12),
    "device": "cpu",
    "compute_type": "int8",
    "beam_size": 3,
    "best_of": 3,
    "preview_beam_size": 1,
    "preview_best_of": 1,
    "without_timestamps": True,
    "condition_on_previous_text": True,
    "preview_condition_on_previous_text": False,
    "log_prob_threshold": -1.20,
    "no_speech_threshold": 0.80,
    "hallucination_silence_threshold": 2.0,
    "initial_prompt": (
        "Detta är ett svenskt samtal. "
        "Transkribera tydligt och hoppa över tystnad."
    ),
    "input_gain": 1.35,
    "normalize_target_peak": 0.85,
    "min_normalize_peak": 0.02,
    "max_normalize_gain": 4.0,
    "tts_enabled": True,
    "tts_voice": "Alva",
    "tts_rate": 220,
    "ui_refresh_ms": 50,
    "transcript_history_lines": 40,
}


def parse_profile_arg(argv=None):
    parser = argparse.ArgumentParser(
        description="Run KB-Whisper live captions."
    )
    group = parser.add_mutually_exclusive_group(
        required=True
    )
    group.add_argument(
        "--small",
        action="store_const",
        const="small",
        dest="profile",
    )
    group.add_argument(
        "--medium",
        action="store_const",
        const="medium",
        dest="profile",
    )
    group.add_argument(
        "--large",
        action="store_const",
        const="large",
        dest="profile",
    )

    return parser.parse_args(argv).profile


def load_settings(profile):
    if profile not in PROFILES:
        choices = ", ".join(sorted(PROFILES))
        raise ValueError(
            f"Unknown profile '{profile}'. Choose: {choices}."
        )

    config_path = CONFIG_DIR / PROFILES[profile]
    data = yaml.safe_load(
        config_path.read_text(encoding="utf-8")
    ) or {}

    settings_data = {
        **DEFAULTS,
        **data,
        "profile": profile,
    }

    model_name = settings_data["model_name"]
    settings_data["model_path"] = (
        BASE_DIR /
        "models" /
        f"{model_name}-ct2"
    )

    valid_keys = set(Settings.__dataclass_fields__)
    unknown_keys = set(settings_data) - valid_keys

    if unknown_keys:
        names = ", ".join(sorted(unknown_keys))
        raise ValueError(
            f"Unknown settings in {config_path}: {names}"
        )

    return Settings(**settings_data)
