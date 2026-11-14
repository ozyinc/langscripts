#!/usr/bin/env python3
"""Dutch B1 speaking practice (interactive).

Run it, paste a Dutch text, type a question, then speak your answer. Gemini
transcribes the recording and gives feedback; everything is saved to a file.

    echo "GEMINI_API_KEY=..." > .env
    uv run speaking_practice.py
"""

import argparse
import json
import os
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from dotenv import load_dotenv
from google import genai
from google.genai import types

SAMPLE_RATE = 16_000  # 16 kHz mono is what Gemini downsamples to anyway
DEFAULT_MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = """\
You are an experienced Dutch language teacher coaching a learner who is \
preparing for the CEFR B1 speaking exam (e.g. Inburgering / NT2 Programma I).

You receive: (1) a Dutch text, (2) a question about that text, and \
(3) an audio recording of the learner answering the question out loud.

Do the following:
1. Put an exact transcript of what the learner said in the "transcript" field \
(Dutch, including mistakes). Do NOT silently fix errors in the transcript.
2. Assess whether the answer actually addresses the question and is consistent \
with the text.
3. Give corrections: list each grammar, word-choice, word-order, article \
(de/het), verb-conjugation, or preposition mistake as: what they said -> \
corrected version -> short explanation in English.
4. Pronunciation: point out words that sounded wrong (e.g. g/ch, ui, eu, \
sch, final -n, vowel length) and how to improve. Only mention what you can \
actually hear; say so if the audio was unclear.
5. Fluency: comment on pace, pauses, filler words, and sentence structure.
6. Improvements: give a model B1-level answer (not above B1) the learner \
could aim for, and 3-5 useful phrases/connectors they could reuse.
7. Finish with a short summary: what went well, and the top 3 things to \
practise next.

Everything below goes in the "feedback" field (do not repeat the transcript there).

Write the feedback in English, but keep all Dutch examples in Dutch. Be \
encouraging but honest. Judge against B1 expectations, not native level. \
Use clear headings and plain text/markdown.
"""


def record_until_enter() -> np.ndarray:
    """Record mono audio from the default mic until the user presses Enter."""
    chunks: list[np.ndarray] = []

    def callback(indata, frames, time_info, status):
        if status:
            print(f"[audio] {status}", file=sys.stderr)
        chunks.append(indata.copy())

    input("Press Enter to START recording...")
    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback
    ):
        stop = threading.Event()
        threading.Thread(
            target=lambda: (input("Recording... press Enter to STOP.\n"), stop.set()),
            daemon=True,
        ).start()
        stop.wait()

    if not chunks:
        sys.exit("No audio recorded.")
    return np.concatenate(chunks)


def save_wav(audio: np.ndarray, path: Path) -> None:
    sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")


def build_user_prompt(text: str, question: str) -> str:
    return (
        f"## Text\n{text.strip()}\n\n"
        f"## Question\n{question.strip()}\n\n"
        "The learner's spoken answer is in the attached audio."
    )


def get_feedback(client: genai.Client, model: str, text: str, question: str,
                 audio_path: Path) -> tuple[str, str]:
    uploaded = client.files.upload(file=str(audio_path))
    try:
        response = client.models.generate_content(
            model=model,
            contents=[build_user_prompt(text, question), uploaded],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.3,
                response_mime_type="application/json",
                response_schema={
                    "type": "object",
                    "properties": {
                        "transcript": {"type": "string"},
                        "feedback": {"type": "string"},
                    },
                    "required": ["transcript", "feedback"],
                },
            ),
        )
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass  # uploaded files expire on their own after 48h
    if not response.text:
        sys.exit("Gemini returned no text (possibly blocked). Try again.")
    data = json.loads(response.text)
    return data["transcript"].strip(), data["feedback"].strip()


def read_multiline(prompt: str) -> str:
    """Read lines until Ctrl-D (EOF); blank lines inside the text are kept."""
    print(f"{prompt} (finish with Ctrl-D on a new line)")
    lines: list[str] = []
    while True:
        try:
            lines.append(input())
        except EOFError:
            break
    print()
    return "\n".join(lines).strip()


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive Dutch B1 speaking practice.")
    p.add_argument("-o", "--output", type=Path,
                   help="Feedback file (default: outputs/feedback_<timestamp>.txt)")
    p.add_argument("--save-audio", type=Path,
                   help="Keep the recording at this path (default: discarded)")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"Gemini model (default: {DEFAULT_MODEL})")
    args = p.parse_args()

    load_dotenv()  # reads GEMINI_API_KEY from .env

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        sys.exit("Set GEMINI_API_KEY (get one at https://aistudio.google.com/apikey).")

    text = read_multiline("Paste the Dutch text")
    if not text:
        sys.exit("No text given.")
    question = input("Question about the text: ").strip()
    if not question:
        sys.exit("No question given.")
    print()

    with tempfile.TemporaryDirectory() as tmp:
        audio = record_until_enter()
        audio_path = args.save_audio or Path(tmp) / "answer.wav"
        save_wav(audio, audio_path)
        print(f"Recorded {len(audio) / SAMPLE_RATE:.1f}s of audio. Getting feedback...")

        client = genai.Client(api_key=api_key)
        transcript, feedback = get_feedback(client, args.model, text, question, audio_path)

    out = args.output or Path("outputs") / f"feedback_{datetime.now():%Y%m%d_%H%M%S}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        f"TEXT:\n{text}\n\nQUESTION:\n{question}\n\n"
        f"ANSWER (TRANSCRIPT):\n{transcript}\n\n"
        f"FEEDBACK:\n{feedback}\n",
        encoding="utf-8",
    )
    print(f"\nTRANSCRIPT:\n{transcript}\n\n{feedback}\n\nSaved to {out}")


if __name__ == "__main__":
    main()
