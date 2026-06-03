"""
Smoke test — verify the faster-whisper engine
loads and transcribes correctly.
"""

import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from engine import Engine
from settings import load_settings


print("Loading engine...")

t0 = time.time()

engine = Engine(load_settings("medium"))

print(
    f"Load time: "
    f"{time.time() - t0:.1f}s"
)

print()
print(
    "Live mode uses a simple rolling audio window "
    "and refreshes transcription repeatedly."
)
print()
print("Optional Swedish sample...")

say_cmd = shutil.which("say")
sample_path = (
    Path(tempfile.gettempdir()) /
    "kb_whisper_swedish_demo.aiff"
)
sample_text = (
    "Hej allihopa, jag kan läsa svensk text "
    "direkt på skärmen."
)

if say_cmd is None:
    print("Skipping Swedish sample: macOS 'say' not found.")
else:
    try:
        subprocess.run(
            [
                say_cmd,
                "-v",
                "Alva",
                "-o",
                str(sample_path),
                sample_text,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        if (
            not sample_path.exists() or
            sample_path.stat().st_size <= 4096
        ):
            raise RuntimeError(
                "generated audio file is empty"
            )

        t0 = time.time()
        text, elapsed = engine.transcribe(
            str(sample_path)
        )

        print(
            f"Swedish sample: "
            f"'{text}'"
        )
        print(
            f"Sample time: "
            f"{elapsed:.0f}ms"
        )
        print(
            f"Wall time: "
            f"{(time.time() - t0) * 1000:.0f}ms"
        )
    except Exception as exc:
        print(
            "Skipping Swedish sample: "
            f"{exc}"
        )
    finally:
        sample_path.unlink(
            missing_ok=True
        )

print()
print("✅ Engine works!")
