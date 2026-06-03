# KB-Whisper

Simple real-time Swedish speech-to-text using KB-Whisper, `faster-whisper`, and CTranslate2.

## Defaults

- Model: `kb-whisper-medium-ct2`
- Language: Swedish (`sv`)
- Temperature: `0.0`
- Beam search: `beam_size=3`, `best_of=3`
- Audio window: latest `4s`, refreshed every `0.50s`

## Install

```bash
cd /Users/hello/kb-whisper
python3 -m venv real-time/.venv
./real-time/.venv/bin/pip install -r requirements.txt
```

## Download model

```bash
cd /Users/hello/kb-whisper
./real-time/.venv/bin/python -c 'from faster_whisper.utils import download_model; download_model("KBLab/kb-whisper-medium", output_dir="/Users/hello/kb-whisper/models/kb-whisper-medium-ct2")'
```

The app expects a local CTranslate2 model directory under `models/`.

## Run

```bash
cd /Users/hello/kb-whisper/real-time
./.venv/bin/python live.py
```

Commands inside the app:

- `/save` saves the current session to `notes/*.json`
- `/clear` clears captions
- `/quit` exits
- typing in `say>` speaks text with macOS `say`

Saved notes are simple JSON files with the save time, model name, transcript lines, and the current live caption if one is visible.

## Smoke test

```bash
cd /Users/hello/kb-whisper/real-time
./.venv/bin/python test_model.py
```

## Useful settings

You can override defaults with environment variables:

```bash
KB_WHISPER_TRANSCRIBE_INTERVAL=0.15 \
KB_WHISPER_PREVIEW_WINDOW_SECONDS=1.8 \
KB_WHISPER_INPUT_GAIN=1.4 \
./real-time/.venv/bin/python /Users/hello/kb-whisper/real-time/live.py
```

Common variables:

- `KB_WHISPER_MODEL`
- `KB_WHISPER_MODEL_PATH`
- `KB_WHISPER_CPU_THREADS`
- `KB_WHISPER_TRANSCRIBE_INTERVAL`
- `KB_WHISPER_PREVIEW_WINDOW_SECONDS`
- `KB_WHISPER_INPUT_GAIN`
- `KB_WHISPER_TTS_ENABLED`
