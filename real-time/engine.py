import time
import re
from pathlib import Path

from faster_whisper import WhisperModel

from config import (
    MODEL_NAME,
    MODEL_PATH,
    LANGUAGE,
    CPU_THREADS,
    DEVICE,
    COMPUTE_TYPE,
    BEAM_SIZE,
    BEST_OF,
    WITHOUT_TIMESTAMPS,
    CONDITION_ON_PREVIOUS_TEXT,
    PREVIEW_BEAM_SIZE,
    PREVIEW_BEST_OF,
    PREVIEW_WITHOUT_TIMESTAMPS,
    PREVIEW_CONDITION_ON_PREVIOUS_TEXT,
    LOG_PROB_THRESHOLD,
    NO_SPEECH_THRESHOLD,
    HALLUCINATION_SILENCE_THRESHOLD,
    INITIAL_PROMPT,
)


class Engine:
    """
    Faster-Whisper engine (CTranslate2).

    Uses a local KB-Whisper CTranslate2
    model directory for inference.
    """

    def __init__(self):
        model_dir = Path(MODEL_PATH)
        model_bin = model_dir / "model.bin"
        install_cmd = (
            "  cd /Users/hello/kb-whisper\n"
            "  real-time/.venv/bin/python -c "
            "'from faster_whisper.utils import download_model; "
            f'download_model("KBLab/{MODEL_NAME}", '
            f'output_dir="{model_dir}")\''
        )

        if not model_dir.is_dir():
            raise FileNotFoundError(
                "Missing local CT2 model directory: "
                f"{model_dir}\n"
                "Install it with:\n"
                f"{install_cmd}"
            )

        if not model_bin.is_file():
            raise FileNotFoundError(
                "Incomplete local CT2 model download: "
                f"{model_bin} is missing.\n"
                "Wait for the download command to finish, or rerun:\n"
                f"{install_cmd}"
            )

        print(
            f"Loading model: {MODEL_NAME} ({model_dir})"
        )

        start = time.time()

        self.model = WhisperModel(
            str(model_dir),
            device=DEVICE,
            compute_type=COMPUTE_TYPE,
            cpu_threads=CPU_THREADS,
            num_workers=1,
        )

        elapsed = time.time() - start

        print(
            f"Model ready ({elapsed:.1f}s)"
        )

    def transcribe(
        self,
        audio,
        *,
        beam_size=None,
        best_of=None,
        without_timestamps=None,
        condition_on_previous_text=None,
    ):
        """
        Transcribe a numpy float32 array.

        Returns:
            text (str)
            elapsed (float)
        """

        start = time.time()

        segments, _ = self.model.transcribe(
            audio,
            language=LANGUAGE,
            beam_size=(
                BEAM_SIZE if beam_size is None
                else beam_size
            ),
            best_of=(
                BEST_OF if best_of is None
                else best_of
            ),
            temperature=0.0,
            log_prob_threshold=LOG_PROB_THRESHOLD,
            no_speech_threshold=NO_SPEECH_THRESHOLD,
            hallucination_silence_threshold=(
                HALLUCINATION_SILENCE_THRESHOLD
            ),
            initial_prompt=INITIAL_PROMPT,
            condition_on_previous_text=(
                CONDITION_ON_PREVIOUS_TEXT
                if condition_on_previous_text
                is None else
                condition_on_previous_text
            ),
            without_timestamps=(
                WITHOUT_TIMESTAMPS
                if without_timestamps
                is None else
                without_timestamps
            ),
            vad_filter=False,
        )

        text = "".join(
            segment.text
            for segment in segments
        )
        text = re.sub(
            r"<\|[^>]+\|>",
            " ",
            text,
        )

        elapsed = (
            time.time() - start
        ) * 1000

        return (
            text.strip(),
            elapsed,
        )

    def transcribe_preview(
        self,
        audio,
    ):
        return self.transcribe(
            audio,
            beam_size=PREVIEW_BEAM_SIZE,
            best_of=PREVIEW_BEST_OF,
            without_timestamps=(
                PREVIEW_WITHOUT_TIMESTAMPS
            ),
            condition_on_previous_text=(
                PREVIEW_CONDITION_ON_PREVIOUS_TEXT
            ),
        )
