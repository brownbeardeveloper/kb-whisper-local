import curses
import json
import queue
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import sounddevice as sd

from audio import (
    RingBuffer,
    prepare_audio,
    tail_audio,
)
from config import (
    MODEL_NAME,
    SAMPLE_RATE,
    BLOCK_MS,
    MIN_AUDIO_SECONDS,
    PREVIEW_WINDOW_SECONDS,
    TRANSCRIBE_INTERVAL,
    CPU_THREADS,
    TTS_ENABLED,
    TTS_RATE,
    TTS_VOICE,
    UI_REFRESH_MS,
    TRANSCRIPT_HISTORY_LINES,
)
from engine import Engine


BLOCK_SIZE = int(
    SAMPLE_RATE *
    BLOCK_MS /
    1000
)

MIN_AUDIO_SAMPLES = int(
    SAMPLE_RATE *
    MIN_AUDIO_SECONDS
)

MAX_QUEUE_CHUNKS = max(
    32,
    int(8000 / BLOCK_MS),
)

SUPPRESSED_LIVE_TEXTS = {
    "ja",
    "mm",
    "m",
    "tack",
}

NOTES_DIR = (
    Path(__file__).resolve().parent.parent /
    "notes"
)


def normalize_text(text):
    return re.sub(
        r"\s+",
        " ",
        text.strip(),
    )


def canonical_text(text):
    return re.sub(
        r"\s+",
        " ",
        re.sub(
            r"[^\w\såäöÅÄÖ]",
            "",
            text.lower(),
        ),
    ).strip()


def should_suppress_live_text(text):
    return canonical_text(text) in SUPPRESSED_LIVE_TEXTS


def format_caption_timestamp(
    seconds,
):
    total_tenths = max(
        0,
        int(seconds * 10),
    )
    total_seconds, tenths = divmod(
        total_tenths,
        10,
    )
    hours, remainder = divmod(
        total_seconds,
        3600,
    )
    minutes, secs = divmod(
        remainder,
        60,
    )

    if hours > 0:
        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{secs:02d}."
            f"{tenths}"
        )

    return (
        f"{minutes:02d}:"
        f"{secs:02d}."
        f"{tenths}"
    )


def clamp_text(
    text,
    width,
):
    if width <= 0:
        return ""

    if len(text) <= width:
        return text

    if width <= 3:
        return text[:width]

    return text[:width - 3] + "..."


def wrap_lines(
    lines,
    width,
):
    wrapped = []

    for line in lines:
        parts = textwrap.wrap(
            line,
            width=max(1, width),
            break_long_words=True,
            break_on_hyphens=False,
        )

        if parts:
            wrapped.extend(parts)
        else:
            wrapped.append("")

    return wrapped


def save_conversation_note(
    snapshot,
):
    saved_at = datetime.now().astimezone()
    note = {
        "saved_at": saved_at.isoformat(
            timespec="seconds"
        ),
        "model": MODEL_NAME,
        "type": "kb-whisper-session",
        "lines": snapshot["history"],
    }

    if snapshot["live_text"]:
        note["current_live_caption"] = {
            "timestamp": snapshot[
                "live_timestamp"
            ],
            "text": snapshot["live_text"],
        }

    NOTES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    path = NOTES_DIR / (
        "kb-whisper-"
        f"{saved_at.strftime('%Y%m%d-%H%M%S')}"
        ".json"
    )
    path.write_text(
        json.dumps(
            note,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    return path


@dataclass
class AppState:
    history: deque = field(
        default_factory=lambda: deque(
            maxlen=TRANSCRIPT_HISTORY_LINES
        )
    )
    live_text: str = ""
    live_timestamp: str = ""
    status_text: str = "Starting..."
    tts_active_text: str = ""
    tts_queue_depth: int = 0
    ready: bool = False
    lock: threading.Lock = field(
        default_factory=threading.Lock,
        repr=False,
    )

    def add_history(
        self,
        line,
    ):
        with self.lock:
            self.history.append(line)

    def set_live_caption(
        self,
        text,
        timestamp,
    ):
        with self.lock:
            self.live_text = text
            self.live_timestamp = timestamp

    def finalize_caption(
        self,
    ):
        with self.lock:
            self.live_text = ""
            self.live_timestamp = ""

    def clear_history(self):
        with self.lock:
            self.history.clear()

    def set_status(
        self,
        text,
    ):
        with self.lock:
            self.status_text = text

    def set_ready(
        self,
        ready,
    ):
        with self.lock:
            self.ready = ready

    def set_tts_state(
        self,
        active_text,
        queue_depth,
    ):
        with self.lock:
            self.tts_active_text = active_text
            self.tts_queue_depth = queue_depth

    def snapshot(self):
        with self.lock:
            return {
                "history": list(self.history),
                "live_text": self.live_text,
                "live_timestamp": self.live_timestamp,
                "status_text": self.status_text,
                "tts_active_text": self.tts_active_text,
                "tts_queue_depth": self.tts_queue_depth,
                "ready": self.ready,
            }


def transcribe_worker(
    state,
    stop_event,
):
    app_started_at = time.monotonic()

    try:
        audio_queue = queue.Queue(
            maxsize=MAX_QUEUE_CHUNKS
        )

        ring = RingBuffer()

        state.set_status("Loading model...")
        engine = Engine()

        last_transcribe = 0.0
        last_history = 0.0
        last_history_text = ""
        accepted_text = ""

        state.set_ready(True)
        state.set_status(
            "Live transcription running. Speak Swedish normally."
        )

        def callback(
            indata,
            frames,
            time_info,
            status,
        ):
            if status:
                state.set_status(
                    f"Audio status: {status}"
                )

            chunk = indata[:, 0].copy()

            try:
                audio_queue.put_nowait(chunk)
            except queue.Full:
                try:
                    audio_queue.get_nowait()
                except queue.Empty:
                    pass

                try:
                    audio_queue.put_nowait(chunk)
                except queue.Full:
                    pass

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=BLOCK_SIZE,
            latency="low",
            callback=callback,
        ):
            while not stop_event.is_set():
                try:
                    chunk = audio_queue.get(
                        timeout=0.05
                    )
                    ring.append(chunk)

                    while not audio_queue.empty():
                        ring.append(
                            audio_queue.get_nowait()
                        )
                except queue.Empty:
                    chunk = None

                now = time.monotonic()

                if (
                    chunk is None or
                    now - last_transcribe <
                    TRANSCRIBE_INTERVAL
                ):
                    continue

                audio = ring.get_audio()

                if len(audio) < MIN_AUDIO_SAMPLES:
                    continue

                last_transcribe = now

                preview_audio = prepare_audio(
                    tail_audio(
                        audio,
                        PREVIEW_WINDOW_SECONDS,
                    )
                )

                try:
                    preview_text, preview_elapsed = (
                        engine.transcribe_preview(
                            preview_audio
                        )
                    )
                except Exception as exc:
                    state.set_status(
                        f"Live ASR error: {exc}"
                    )
                    continue

                preview_text = normalize_text(
                    preview_text
                )

                if not preview_text:
                    continue

                if should_suppress_live_text(
                    preview_text
                ):
                    state.set_status(
                        "Ignored filler word."
                    )
                    continue

                accepted_text = preview_text
                state.set_live_caption(
                    accepted_text,
                    format_caption_timestamp(
                        now - app_started_at
                    ),
                )
                state.set_status(
                    f"Live decode "
                    f"{preview_elapsed:.0f}ms"
                )

                if (
                    now - last_history >= 1.5 and
                    canonical_text(accepted_text) !=
                    canonical_text(last_history_text)
                ):
                    last_history = now
                    last_history_text = accepted_text
                    state.add_history(
                        f"{format_caption_timestamp(now - app_started_at)}  "
                        f"{accepted_text}"
                    )
    except Exception as exc:
        state.set_status(
            f"Audio error: {exc}"
        )
        stop_event.set()


def tts_worker(
    state,
    stop_event,
    speak_queue,
    say_cmd,
):
    while not stop_event.is_set():
        try:
            text = speak_queue.get(
                timeout=0.10
            )
        except queue.Empty:
            continue

        state.set_tts_state(
            text,
            speak_queue.qsize(),
        )

        command = [say_cmd]

        if TTS_VOICE:
            command.extend([
                "-v",
                TTS_VOICE,
            ])

        if TTS_RATE > 0:
            command.extend([
                "-r",
                str(TTS_RATE),
            ])

        command.append(text)

        try:
            subprocess.run(
                command,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            state.set_status(
                "Speech played."
            )
        except subprocess.CalledProcessError as exc:
            error_text = (
                exc.stderr.strip() or
                "unknown say error"
            )
            state.set_status(
                f"TTS error: {error_text}"
            )
        finally:
            speak_queue.task_done()
            state.set_tts_state(
                "",
                speak_queue.qsize(),
            )


def draw_screen(
    stdscr,
    snapshot,
    input_buffer,
    tts_available,
):
    rows, cols = stdscr.getmaxyx()
    width = max(1, cols - 1)

    stdscr.erase()

    if rows < 10 or cols < 40:
        message = (
            "Window too small. "
            "Resize the terminal."
        )
        stdscr.addnstr(
            0,
            0,
            clamp_text(message, width),
            width,
        )
        stdscr.refresh()
        return

    title = "KB-Whisper Swedish Live"
    meta = (
        f"model={MODEL_NAME} "
        f"threads={CPU_THREADS} "
        f"tts={'on' if tts_available else 'off'}"
    )
    controls = (
        "Enter speaks text | /save saves note | /clear clears history | "
        "/quit exits"
    )

    stdscr.addnstr(
        0,
        0,
        clamp_text(title, width),
        width,
        curses.A_BOLD,
    )
    stdscr.addnstr(
        1,
        0,
        clamp_text(meta, width),
        width,
    )
    stdscr.addnstr(
        2,
        0,
        clamp_text(controls, width),
        width,
    )

    divider_row = rows - 5
    live_row = rows - 4
    status_row = rows - 3
    tts_row = rows - 2
    input_row = rows - 1

    transcript_top = 4
    transcript_bottom = divider_row - 1
    transcript_height = max(
        1,
        transcript_bottom -
        transcript_top + 1
    )

    stdscr.hline(
        divider_row,
        0,
        "-",
        max(1, cols - 1),
    )

    wrapped_history = wrap_lines(
        snapshot["history"],
        width,
    )

    history_lines = wrapped_history[
        -transcript_height:
    ]

    for index, line in enumerate(
        history_lines
    ):
        stdscr.addnstr(
            transcript_top + index,
            0,
            line,
            width,
        )

    if snapshot["live_text"]:
        if snapshot["live_timestamp"]:
            live_line = (
                f"{snapshot['live_timestamp']}  "
                f"{snapshot['live_text']}"
            )
        else:
            live_line = snapshot["live_text"]
    else:
        live_line = (
            "waiting for Swedish speech..."
        )

    status_line = (
        "status: "
        f"{snapshot['status_text']}"
    )

    if snapshot["tts_active_text"]:
        tts_line = (
            "tts: speaking "
            f"{snapshot['tts_active_text']}"
        )
    elif snapshot["tts_queue_depth"] > 0:
        tts_line = (
            "tts: queued "
            f"{snapshot['tts_queue_depth']}"
        )
    elif tts_available:
        tts_line = (
            f"tts: ready ({TTS_VOICE})"
        )
    else:
        tts_line = "tts: unavailable"

    stdscr.addnstr(
        live_row,
        0,
        clamp_text(live_line, width),
        width,
        curses.A_REVERSE,
    )
    stdscr.addnstr(
        status_row,
        0,
        clamp_text(status_line, width),
        width,
    )
    stdscr.addnstr(
        tts_row,
        0,
        clamp_text(tts_line, width),
        width,
    )

    prompt = "say> "
    prompt_width = max(
        0,
        width - len(prompt)
    )
    visible_input = input_buffer

    if len(visible_input) > prompt_width:
        visible_input = visible_input[
            -prompt_width:
        ]

    stdscr.addnstr(
        input_row,
        0,
        prompt,
        width,
        curses.A_BOLD,
    )
    stdscr.addnstr(
        input_row,
        len(prompt),
        visible_input,
        max(0, width - len(prompt)),
    )

    cursor_x = min(
        len(prompt) + len(visible_input),
        max(0, width),
    )
    stdscr.move(
        input_row,
        cursor_x,
    )
    stdscr.refresh()


def run_ui(
    stdscr,
    state,
    stop_event,
    speak_queue,
    tts_available,
):
    try:
        curses.curs_set(1)
    except curses.error:
        pass
    stdscr.timeout(UI_REFRESH_MS)
    stdscr.keypad(True)

    try:
        curses.use_default_colors()
    except curses.error:
        pass

    input_buffer = ""

    while not stop_event.is_set():
        snapshot = state.snapshot()
        draw_screen(
            stdscr,
            snapshot,
            input_buffer,
            tts_available,
        )

        try:
            key = stdscr.get_wch()
        except curses.error:
            continue

        if isinstance(key, str):
            if key in ("\n", "\r"):
                text = normalize_text(
                    input_buffer
                )
                input_buffer = ""

                if not text:
                    continue

                if text.lower() in {
                    "/quit",
                    "/exit",
                }:
                    stop_event.set()
                    break

                if text.lower() == "/clear":
                    state.clear_history()
                    state.set_status(
                        "History cleared."
                    )
                    continue

                if text.lower() == "/save":
                    try:
                        path = save_conversation_note(
                            state.snapshot()
                        )
                        state.set_status(
                            f"Saved note: {path}"
                        )
                    except OSError as exc:
                        state.set_status(
                            f"Save failed: {exc}"
                        )
                    continue

                state.add_history(
                    f"you> {text}",
                )

                if tts_available:
                    speak_queue.put(text)
                    state.set_tts_state(
                        "",
                        speak_queue.qsize(),
                    )
                    state.set_status(
                        "Queued for speech."
                    )
                else:
                    state.set_status(
                        "TTS unavailable on this machine."
                    )
            elif key == "\x03":
                stop_event.set()
                break
            elif key in ("\x7f", "\b"):
                input_buffer = input_buffer[:-1]
            elif key == "\x15":
                input_buffer = ""
            elif key.isprintable():
                input_buffer += key
        else:
            if key == curses.KEY_BACKSPACE:
                input_buffer = input_buffer[:-1]


def run():
    if (
        not sys.stdin.isatty() or
        not sys.stdout.isatty()
    ):
        print(
            "This live duplex mode needs an interactive terminal."
        )
        return

    state = AppState()
    stop_event = threading.Event()
    speak_queue = queue.Queue()

    say_cmd = (
        shutil.which("say")
        if TTS_ENABLED else None
    )
    tts_available = say_cmd is not None

    if not tts_available:
        state.set_status(
            "ASR ready. TTS unavailable because 'say' was not found."
        )

    audio_thread = threading.Thread(
        target=transcribe_worker,
        args=(
            state,
            stop_event,
        ),
        daemon=True,
    )
    audio_thread.start()

    tts_thread = None

    if tts_available:
        tts_thread = threading.Thread(
            target=tts_worker,
            args=(
                state,
                stop_event,
                speak_queue,
                say_cmd,
            ),
            daemon=True,
        )
        tts_thread.start()

    try:
        curses.wrapper(
            run_ui,
            state,
            stop_event,
            speak_queue,
            tts_available,
        )
    except KeyboardInterrupt:
        stop_event.set()
    finally:
        stop_event.set()
        audio_thread.join(timeout=1.0)

        if tts_thread is not None:
            tts_thread.join(timeout=1.0)


if __name__ == "__main__":
    run()
