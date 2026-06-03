import time
import re
from pathlib import Path

from faster_whisper import WhisperModel


class Engine:
    """
    Faster-Whisper engine (CTranslate2).

    Uses a local KB-Whisper CTranslate2
    model directory for inference.
    """

    def __init__(self, settings):
        self.settings = settings
        model_dir = Path(settings.model_path)
        model_bin = model_dir / "model.bin"
        install_cmd = (
            "  cd /Users/hello/kb-whisper\n"
            "  app/.venv/bin/python -c "
            "'from faster_whisper.utils import download_model; "
            f'download_model("KBLab/{settings.model_name}", '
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
            f"Loading model: {settings.model_name} ({model_dir})"
        )

        start = time.time()

        self.model = WhisperModel(
            str(model_dir),
            device=settings.device,
            compute_type=settings.compute_type,
            cpu_threads=settings.cpu_threads,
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
        settings = self.settings

        segments, _ = self.model.transcribe(
            audio,
            language=settings.language,
            beam_size=(
                settings.beam_size if beam_size is None
                else beam_size
            ),
            best_of=(
                settings.best_of if best_of is None
                else best_of
            ),
            temperature=0.0,
            log_prob_threshold=settings.log_prob_threshold,
            no_speech_threshold=settings.no_speech_threshold,
            hallucination_silence_threshold=(
                settings.hallucination_silence_threshold
            ),
            initial_prompt=settings.initial_prompt,
            condition_on_previous_text=(
                settings.condition_on_previous_text
                if condition_on_previous_text
                is None else
                condition_on_previous_text
            ),
            without_timestamps=(
                settings.without_timestamps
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
            beam_size=self.settings.preview_beam_size,
            best_of=self.settings.preview_best_of,
            without_timestamps=True,
            condition_on_previous_text=(
                self.settings.preview_condition_on_previous_text
            ),
        )
