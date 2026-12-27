"""Code shared by the Dutch practice scripts: config, Gemini client, recording."""

import atexit
import os
import sys
import queue
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from dotenv import load_dotenv
from google import genai

SAMPLE_RATE = 16_000  # 16 kHz mono is what Gemini downsamples to anyway
DEFAULT_MODEL = "gemini-3.8-flash"
OUTPUT_DIR = Path("outputs")


def get_client() -> genai.Client:
    """Create a Gemini client using GEMINI_API_KEY from .env / the environment."""
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        sys.exit("Set GEMINI_API_KEY in .env (https://aistudio.google.com/apikey).")
    return genai.Client(api_key=api_key)


def stop_stream(stream: sd.InputStream, timeout: float = 3.0) -> None:
    """Stop and close a mic stream without ever hanging the program.

    CoreAudio occasionally blocks forever while closing a stream, which freezes
    the whole process (even Ctrl-C is ignored). Do the closing in a helper
    thread; if it hasn't finished after `timeout`, carry on and force-exit at
    shutdown so the stuck audio thread can't keep the process alive.
    """
    def close() -> None:
        stream.abort()
        stream.close()

    worker = threading.Thread(target=close, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        print("(audio device was slow to close; continuing)", file=sys.stderr, flush=True)
        # Registered after sounddevice's own atexit hook, so it runs first.
        atexit.register(lambda: (sys.stdout.flush(), sys.stderr.flush(), os._exit(0)))


def record_until_enter(start_prompt: str | None = "Press Enter to START recording...") -> np.ndarray:
    """Record mono audio from the default mic until the user presses Enter.

    The audio is also written to a backup WAV in outputs/ while recording, so a
    frozen audio device or a killed process doesn't lose the recording. The
    backup is deleted once the recording finishes normally.
    """
    chunks: list[np.ndarray] = []
    pending: queue.Queue[np.ndarray | None] = queue.Queue()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    backup = OUTPUT_DIR / f"recording_{datetime.now():%Y%m%d_%H%M%S}.wav"

    def writer() -> None:
        with sf.SoundFile(backup, "w", SAMPLE_RATE, 1, subtype="PCM_16") as f:
            while (block := pending.get()) is not None:
                f.write(block)
                f.flush()  # keeps the WAV header valid even if we never close it

    writer_thread = threading.Thread(target=writer, daemon=True)
    writer_thread.start()

    def callback(indata, frames, time_info, status):
        if status:
            print(f"[audio] {status}", file=sys.stderr)
        block = indata.copy()
        chunks.append(block)
        pending.put(block)

    if start_prompt:
        input(start_prompt)
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback
    )
    stream.start()
    print(f"(backup being saved to {backup})")
    try:
        # Wait for Enter on the main thread; audio keeps arriving via the callback.
        input("Recording... press Enter to STOP.\n")
    finally:
        stop_stream(stream)
        pending.put(None)
        writer_thread.join(timeout=5)

    if not chunks:
        sys.exit("No audio recorded.")
    backup.unlink(missing_ok=True)
    return np.concatenate(chunks)


def save_wav(audio: np.ndarray, path: Path) -> None:
    sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
