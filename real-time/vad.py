import numpy as np
import torch

from silero_vad import (
    load_silero_vad,
    get_speech_timestamps,
)

from config import (
    SAMPLE_RATE,
    VAD_THRESHOLD,
)


class VAD:

    def __init__(self):
        torch.set_num_threads(1)

        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        self.model = load_silero_vad()

    def has_speech(
        self,
        audio: np.ndarray,
    ):
        """
        Returns True if speech is
        detected in the audio.
        """

        if len(audio) < (
            SAMPLE_RATE // 4
        ):
            return False

        tensor = torch.from_numpy(audio)

        with torch.inference_mode():
            timestamps = (
                get_speech_timestamps(
                    tensor,
                    self.model,
                    sampling_rate=SAMPLE_RATE,
                    threshold=VAD_THRESHOLD,
                )
            )

        return len(timestamps) > 0
