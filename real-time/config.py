# ──────────────────────────────────────
#  Config — Real-Time Swedish ASR
# ──────────────────────────────────────

import os
from pathlib import Path


def env_str(name, default):
    value = os.getenv(name)
    return value if value is not None else default


def env_int(name, default):
    value = os.getenv(name)
    return int(value) if value is not None else default


def env_float(name, default):
    value = os.getenv(name)
    return float(value) if value is not None else default


def env_bool(name, default):
    value = os.getenv(name)

    if value is None:
        return default

    return value.strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


BASE_DIR = Path(__file__).resolve().parent.parent

#
# Model
#

MODEL_NAME = env_str(
    "KB_WHISPER_MODEL",
    "kb-whisper-medium",
)
MODEL_PATH = Path(
    env_str(
        "KB_WHISPER_MODEL_PATH",
        str(BASE_DIR / "models" / f"{MODEL_NAME}-ct2"),
    )
)
LANGUAGE = env_str(
    "KB_WHISPER_LANGUAGE",
    "sv",
)

#
# Audio capture
#

SAMPLE_RATE = 16000
BLOCK_MS = env_int(
    "KB_WHISPER_BLOCK_MS",
    40,
)
BUFFER_SECONDS = env_float(
    "KB_WHISPER_BUFFER_SECONDS",
    8.0,
)
MIN_AUDIO_SECONDS = env_float(
    "KB_WHISPER_MIN_AUDIO_SECONDS",
    0.80,
)
MIN_FINAL_AUDIO_SECONDS = env_float(
    "KB_WHISPER_MIN_FINAL_AUDIO_SECONDS",
    1.15,
)
PREVIEW_WINDOW_SECONDS = env_float(
    "KB_WHISPER_PREVIEW_WINDOW_SECONDS",
    4.0,
)
KEEP_TAIL_SECONDS = env_float(
    "KB_WHISPER_KEEP_TAIL_SECONDS",
    0.60,
)

#
# Transcription timing
#

TRANSCRIBE_INTERVAL = env_float(
    "KB_WHISPER_TRANSCRIBE_INTERVAL",
    0.50,
)
UTTERANCE_END_SECONDS = env_float(
    "KB_WHISPER_UTTERANCE_END_SECONDS",
    1.35,
)

#
# VAD
#

VAD_THRESHOLD = env_float(
    "KB_WHISPER_VAD_THRESHOLD",
    0.35,
)
ENERGY_THRESHOLD = env_float(
    "KB_WHISPER_ENERGY_THRESHOLD",
    0.002,
)
ENERGY_WINDOW_SECONDS = env_float(
    "KB_WHISPER_ENERGY_WINDOW_SECONDS",
    0.60,
)
VAD_WINDOW_SECONDS = env_float(
    "KB_WHISPER_VAD_WINDOW_SECONDS",
    0.80,
)

#
# Performance — faster-whisper
#

CPU_THREADS = env_int(
    "KB_WHISPER_CPU_THREADS",
    min(12, os.cpu_count() or 12),
)
DEVICE = env_str(
    "KB_WHISPER_DEVICE",
    "cpu",
)
COMPUTE_TYPE = env_str(
    "KB_WHISPER_COMPUTE_TYPE",
    "int8",
)
BEAM_SIZE = env_int(
    "KB_WHISPER_BEAM_SIZE",
    3,
)
BEST_OF = env_int(
    "KB_WHISPER_BEST_OF",
    3,
)
WITHOUT_TIMESTAMPS = env_bool(
    "KB_WHISPER_WITHOUT_TIMESTAMPS",
    True,
)
CONDITION_ON_PREVIOUS_TEXT = env_bool(
    "KB_WHISPER_CONDITION_ON_PREVIOUS_TEXT",
    True,
)
PREVIEW_BEAM_SIZE = env_int(
    "KB_WHISPER_PREVIEW_BEAM_SIZE",
    1,
)
PREVIEW_BEST_OF = env_int(
    "KB_WHISPER_PREVIEW_BEST_OF",
    1,
)
PREVIEW_WITHOUT_TIMESTAMPS = env_bool(
    "KB_WHISPER_PREVIEW_WITHOUT_TIMESTAMPS",
    True,
)
PREVIEW_CONDITION_ON_PREVIOUS_TEXT = env_bool(
    "KB_WHISPER_PREVIEW_CONDITION_ON_PREVIOUS_TEXT",
    False,
)
LOG_PROB_THRESHOLD = env_float(
    "KB_WHISPER_LOG_PROB_THRESHOLD",
    -1.20,
)
NO_SPEECH_THRESHOLD = env_float(
    "KB_WHISPER_NO_SPEECH_THRESHOLD",
    0.80,
)
HALLUCINATION_SILENCE_THRESHOLD = env_float(
    "KB_WHISPER_HALLUCINATION_SILENCE_THRESHOLD",
    2.0,
)
INITIAL_PROMPT = env_str(
    "KB_WHISPER_INITIAL_PROMPT",
    (
        "Detta är ett svenskt samtal. "
        "Transkribera tydligt och hoppa över tystnad."
    ),
)

#
# Audio preparation
#

INPUT_GAIN = env_float(
    "KB_WHISPER_INPUT_GAIN",
    1.35,
)
NORMALIZE_TARGET_PEAK = env_float(
    "KB_WHISPER_NORMALIZE_TARGET_PEAK",
    0.85,
)
MIN_NORMALIZE_PEAK = env_float(
    "KB_WHISPER_MIN_NORMALIZE_PEAK",
    0.02,
)
MAX_NORMALIZE_GAIN = env_float(
    "KB_WHISPER_MAX_NORMALIZE_GAIN",
    4.0,
)

#
# Text-to-speech + terminal UI
#

TTS_ENABLED = env_bool(
    "KB_WHISPER_TTS_ENABLED",
    True,
)
TTS_VOICE = env_str(
    "KB_WHISPER_TTS_VOICE",
    "Alva",
)
TTS_RATE = env_int(
    "KB_WHISPER_TTS_RATE",
    220,
)
UI_REFRESH_MS = env_int(
    "KB_WHISPER_UI_REFRESH_MS",
    50,
)
TRANSCRIPT_HISTORY_LINES = env_int(
    "KB_WHISPER_TRANSCRIPT_HISTORY_LINES",
    40,
)
