# KB-Whisper

Simple real-time Swedish speech-to-text using KB-Whisper, `faster-whisper`, and CTranslate2.

## Defaults

- Profiles: `--small`, `--medium`, `--large`
- Language: Swedish (`sv`)
- Temperature: `0.0`
- Beam search: `beam_size=3`, `best_of=3`
- Models live in `models/*-ct2`
- Tuning lives in `app/config/*.yaml`

## Install

```bash
cd /Users/hello/kb-whisper
python3 -m venv app/.venv
./app/.venv/bin/pip install -r requirements.txt
```

## Download models

```bash
cd /Users/hello/kb-whisper
./app/.venv/bin/python -c 'from faster_whisper.utils import download_model; download_model("KBLab/kb-whisper-small", output_dir="/Users/hello/kb-whisper/models/kb-whisper-small-ct2")'
./app/.venv/bin/python -c 'from faster_whisper.utils import download_model; download_model("KBLab/kb-whisper-medium", output_dir="/Users/hello/kb-whisper/models/kb-whisper-medium-ct2")'
./app/.venv/bin/python -c 'from faster_whisper.utils import download_model; download_model("KBLab/kb-whisper-large", output_dir="/Users/hello/kb-whisper/models/kb-whisper-large-ct2")'
```

The app expects a local CTranslate2 model directory under `models/`.

## Run

```bash
cd /Users/hello/kb-whisper/app
./.venv/bin/python live.py --medium
```

Use exactly one profile flag:

```bash
./.venv/bin/python live.py --small
./.venv/bin/python live.py --medium
./.venv/bin/python live.py --large
```

Commands inside the app:

- `/save` saves the current session to `notes/*.json`
- `/clear` clears captions
- `/quit` exits
- typing in `say>` speaks text with macOS `say`

Saved notes are simple JSON files with the save time, model name, transcript lines, and the current live caption if one is visible.

## Smoke test

```bash
cd /Users/hello/kb-whisper/app
./.venv/bin/python test_model.py
```

## Config files

Edit these files to tune speed and accuracy:

- `app/config/small.yaml`
- `app/config/medium.yaml`
- `app/config/large.yaml`

Each profile can set `cpu_threads`, `preview_window_seconds`, and other runtime values.

## Start script

From the repo root:

```bash
./start_transcribe.sh
```

This starts the medium profile by default. To choose another profile:

```bash
./start_transcribe.sh --small
./start_transcribe.sh --large
```
