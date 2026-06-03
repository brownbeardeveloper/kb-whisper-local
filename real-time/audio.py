import numpy as np

from config import (
    SAMPLE_RATE,
    BUFFER_SECONDS,
    ENERGY_THRESHOLD,
    INPUT_GAIN,
    NORMALIZE_TARGET_PEAK,
    MIN_NORMALIZE_PEAK,
    MAX_NORMALIZE_GAIN,
)


class RingBuffer:
    """
    Fixed-size ring buffer backed by
    a pre-allocated numpy array.

    Much faster than deque of floats.
    """

    def __init__(
        self,
        max_samples=None,
    ):

        if max_samples is None:
            max_samples = int(
                SAMPLE_RATE *
                BUFFER_SECONDS
            )

        self.max_samples = int(max_samples)

        self.buffer = np.zeros(
            max_samples,
            dtype=np.float32,
        )

        self.write_pos = 0
        self.filled = 0

    def append(self, audio):
        """
        Append audio samples to the
        ring buffer.
        """

        n = len(audio)

        if n >= self.max_samples:

            #
            # Audio larger than buffer —
            # keep only the tail.
            #

            self.buffer[:] = (
                audio[-self.max_samples:]
            )

            self.write_pos = 0
            self.filled = self.max_samples

            return

        end = self.write_pos + n

        if end <= self.max_samples:

            self.buffer[
                self.write_pos:end
            ] = audio

        else:

            #
            # Wrap around.
            #

            first = (
                self.max_samples -
                self.write_pos
            )

            self.buffer[
                self.write_pos:
            ] = audio[:first]

            self.buffer[
                :n - first
            ] = audio[first:]

        self.write_pos = (
            end % self.max_samples
        )

        self.filled = min(
            self.filled + n,
            self.max_samples,
        )

    def get_audio(self):
        """
        Return the buffered audio in
        chronological order.
        """

        if self.filled < self.max_samples:

            return self.buffer[
                :self.filled
            ].copy()

        #
        # Unwrap the ring buffer.
        #

        return np.concatenate([
            self.buffer[self.write_pos:],
            self.buffer[:self.write_pos],
        ])

    def clear(self):

        self.write_pos = 0
        self.filled = 0

    def __len__(self):

        return self.filled


def has_energy(audio):
    """
    Fast energy gate — returns True if
    the RMS energy exceeds the threshold.

    Near-zero cost compared to VAD.
    """

    if len(audio) == 0:
        return False

    rms = np.sqrt(
        np.mean(audio ** 2)
    )

    return rms > ENERGY_THRESHOLD


def tail_audio(
    audio,
    seconds,
):
    """
    Return the most recent audio
    window for low-latency gating.
    """

    if seconds <= 0:
        return audio

    max_samples = int(
        SAMPLE_RATE * seconds
    )

    if len(audio) <= max_samples:
        return audio

    return audio[-max_samples:]


def prepare_audio(audio):
    """
    Apply a modest gain and peak
    normalization to help quieter
    speech stand out for ASR.
    """

    if len(audio) == 0:
        return audio

    prepared = np.asarray(
        audio,
        dtype=np.float32,
    ).copy()

    if INPUT_GAIN != 1.0:
        prepared *= INPUT_GAIN

    peak = float(
        np.max(np.abs(prepared))
    )

    if peak >= MIN_NORMALIZE_PEAK:
        normalize_gain = min(
            NORMALIZE_TARGET_PEAK / peak,
            MAX_NORMALIZE_GAIN,
        )
        prepared *= normalize_gain

    np.clip(
        prepared,
        -0.98,
        0.98,
        out=prepared,
    )

    return prepared
