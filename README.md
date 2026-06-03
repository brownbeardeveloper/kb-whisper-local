# KB-Whisper Real-Time Swedish Captions

Fast Swedish speech-to-text for Apple Silicon, tuned for low latency and readable live captions.

## Current default

- Model: `kb-whisper-small-ct2`
- Language: Swedish (`sv`)
- Runtime: `faster-whisper` + CTranslate2
- VAD: Silero VAD
- Target machine: Apple Silicon, tuned for your MacBook M4 Pro
- Default decode: light beam search (`beam_size=3`, `best_of=3`) for better partial buildup

## Why this is faster now

- `kb-whisper-small-ct2` is the default runtime model
- Audio blocks are smaller: `40ms`
- Caption refresh is faster: every `0.18s`
- The app uses a short preview window for live partial captions
- Final captions are re-run on a longer utterance window before they enter history
- The transcript pane keeps caption-style timestamps such as `00:12.3 --> 00:14.1`
- Queue backlog is bounded so the display stays current if decoding stalls
- VAD runs with a single PyTorch thread so Whisper keeps the CPU
- Audio gets a modest gain + peak normalization to help quieter speech

## Run

```bash
cd /Users/hello/kb-whisper/real-time
./.venv/bin/python live.py
```

`live.py` now runs in duplex terminal mode:

- live Swedish captions stay visible
- you can type in the bottom `say>` box at the same time
- pressing `Enter` speaks your text with macOS `say`
- `/clear` clears the transcript pane
- `/quit` exits

## Smoke test

```bash
cd /Users/hello/kb-whisper/real-time
./.venv/bin/python test_model.py
```

On macOS, `test_model.py` tries to synthesize a short Swedish sample with the `Alva` voice and transcribe it. If the local environment cannot produce the audio file, the test skips that step cleanly.

## Install dependencies

```bash
cd /Users/hello/kb-whisper
python3 -m venv real-time/.venv
./real-time/.venv/bin/pip install -r requirements.txt
```

## Install the small CT2 model

```bash
cd /Users/hello/kb-whisper
./real-time/.venv/bin/python -c 'from faster_whisper.utils import download_model; download_model("KBLab/kb-whisper-small", output_dir="/Users/hello/kb-whisper/models/kb-whisper-small-ct2")'
```

The app expects a CTranslate2 model directory such as `models/kb-whisper-small-ct2`, not a plain Hugging Face Transformers snapshot.

## Useful tuning

You can override the defaults without editing code:

```bash
KB_WHISPER_CPU_THREADS=12 \
KB_WHISPER_TRANSCRIBE_INTERVAL=0.15 \
KB_WHISPER_PREVIEW_WINDOW_SECONDS=1.8 \
KB_WHISPER_INPUT_GAIN=1.4 \
./real-time/.venv/bin/python /Users/hello/kb-whisper/real-time/live.py
```

Most useful environment variables:

- `KB_WHISPER_MODEL`
- `KB_WHISPER_MODEL_PATH`
- `KB_WHISPER_CPU_THREADS`
- `KB_WHISPER_TRANSCRIBE_INTERVAL`
- `KB_WHISPER_BUFFER_SECONDS`
- `KB_WHISPER_PREVIEW_WINDOW_SECONDS`
- `KB_WHISPER_BLOCK_MS`
- `KB_WHISPER_VAD_THRESHOLD`
- `KB_WHISPER_ENERGY_THRESHOLD`
- `KB_WHISPER_INPUT_GAIN`
- `KB_WHISPER_TTS_ENABLED`
- `KB_WHISPER_TTS_VOICE`
- `KB_WHISPER_TTS_RATE`

## Structure

```text
kb-whisper/
├── models/
│   └── kb-whisper-small-ct2/
├── real-time/
│   ├── config.py
│   ├── engine.py
│   ├── audio.py
│   ├── vad.py
│   ├── live.py
│   └── test_model.py
└── requirements.txt
```
