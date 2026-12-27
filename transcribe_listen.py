#!/usr/bin/env python3
"""Listen to exercise audio through the laptop mic and transcribe it with Gemini.

Play the inburgering audio from your speakers (not headphones), press Enter to
start recording, press Enter again when it's finished. The Dutch transcript is
saved to outputs/transcript_<timestamp>.txt. Repeats until you quit.

    uv run transcribe_listen.py [--translate]
"""

import argparse
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from google.genai import errors, types

from common import (DEFAULT_MODEL, OUTPUT_DIR, SAMPLE_RATE, get_client,
                    record_until_enter, save_wav)

SYSTEM_PROMPT = """\
You transcribe Dutch audio from language-exam exercises (inburgering, CEFR A2-B1). \
The audio was recorded by a laptop microphone while playing from speakers, so it may \
contain room noise or echo.

Return the exact Dutch transcript of what is said, with correct Dutch spelling and \
punctuation. Do not summarise, translate or correct the speakers' grammar. If there \
are several speakers, start each turn on a new line with "-". Write [onduidelijk] \
for words you cannot make out; never invent text. If there is no speech, return an \
empty transcript.

"translation": if the user asks for it, an English translation of the transcript, \
otherwise an empty string.
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "transcript": {"type": "string"},
        "translation": {"type": "string"},
    },
    "required": ["transcript", "translation"],
}


def transcribe(client, model: str, audio_path: Path, translate: bool) -> dict:
    uploaded = client.files.upload(file=str(audio_path))
    try:
        response = client.models.generate_content(
            model=model,
            contents=[
                "Transcribe this audio." + (" Also provide the English translation." if translate else ""),
                uploaded,
            ],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=SCHEMA,
            ),
        )
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass
    if not response.text:
        raise RuntimeError("Gemini returned no text.")
    return json.loads(response.text)


def main() -> None:
    p = argparse.ArgumentParser(description="Record exercise audio from the mic and transcribe it.")
    p.add_argument("--translate", action="store_true", help="also add an English translation")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model (default: {DEFAULT_MODEL})")
    args = p.parse_args()

    client = get_client()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    while True:
        if input("\nPress Enter to start listening (q = quit): ").strip().lower() in {"q", "quit"}:
            break
        audio = record_until_enter(start_prompt=None)
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        print(f"Recorded {len(audio) / SAMPLE_RATE:.1f}s. Transcribing...")

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "audio.wav"
            save_wav(audio, wav)
            try:
                result = transcribe(client, args.model, wav, args.translate)
            except (errors.APIError, RuntimeError) as e:
                kept = OUTPUT_DIR / f"failed_{stamp}.wav"
                kept.write_bytes(wav.read_bytes())
                print(f"Error: {e}\nRecording kept at {kept}", file=sys.stderr)
                continue

        out = OUTPUT_DIR / f"transcript_{stamp}.txt"
        body = f"TRANSCRIPT:\n{result['transcript'].strip()}\n"
        if args.translate and result["translation"].strip():
            body += f"\nTRANSLATION:\n{result['translation'].strip()}\n"
        out.write_text(body, encoding="utf-8")
        print(f"\n{body}\nSaved to {out}")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nBye.")
