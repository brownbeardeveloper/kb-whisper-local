# KB-Whisper

Real-time Swedish speech-to-text using KB-Whisper, `faster-whisper` and CTranslate2.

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

## Start transcribing

From the repo root:

```bash
./start_transcribe.sh --small
./start_transcribe.sh --medium
./start_transcribe.sh --large
```

## App commands

- `/save` saves the current session to `notes/*.json`
- `/clear` clears captions
- `/quit` exits
- typing in `say>` speaks text with macOS `say`

## Config files

- `app/config/small.yaml`
- `app/config/medium.yaml`
- `app/config/large.yaml`
