import numpy as np


class RingBuffer:
    """
    Fixed-size ring buffer backed by
    a pre-allocated numpy array.

    Much faster than deque of floats.
    """

    def __init__(
        self,
        settings,
        max_samples=None,
    ):

        if max_samples is None:
            max_samples = int(
                settings.sample_rate *
                settings.buffer_seconds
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


def tail_audio(
    audio,
    seconds,
    sample_rate,
):
    """
    Return the most recent audio
    window for low-latency gating.
    """

    if seconds <= 0:
        return audio

    max_samples = int(
        sample_rate * seconds
    )

    if len(audio) <= max_samples:
        return audio

    return audio[-max_samples:]


def prepare_audio(
    audio,
    settings,
):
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

    if settings.input_gain != 1.0:
        prepared *= settings.input_gain

    peak = float(
        np.max(np.abs(prepared))
    )

    if peak >= settings.min_normalize_peak:
        normalize_gain = min(
            settings.normalize_target_peak / peak,
            settings.max_normalize_gain,
        )
        prepared *= normalize_gain

    np.clip(
        prepared,
        -0.98,
        0.98,
        out=prepared,
    )

    return prepared
