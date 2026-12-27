#!/usr/bin/env python3
"""Dutch B1 speaking practice (interactive).

Run it, paste a Dutch text, type a question, then speak your answer. Gemini
transcribes the recording and gives feedback; everything is saved to a file.

    echo "GEMINI_API_KEY=..." > .env
    uv run speaking_practice.py
"""

import argparse
import json
import mimetypes
import shlex
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from google import genai
from google.genai import errors
from google.genai import types

from common import (DEFAULT_MODEL, OUTPUT_DIR, SAMPLE_RATE, get_client,
                    record_until_enter, save_wav)

SYSTEM_PROMPT = """\
You are an experienced Dutch language teacher coaching a learner who is \
preparing for the CEFR B1 speaking exam (e.g. Inburgering / NT2 Programma I).

You receive: (1) a Dutch text and/or an image (e.g. a photo or picture the \
learner must talk about), (2) a question about it, and (3) an audio recording \
of the learner answering the question out loud. Either the text or the image \
may be missing. If there is an image, check that the answer matches what is \
really in it.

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


def build_user_prompt(text: str, question: str, n_images: int) -> str:
    parts = []
    if text:
        parts.append(f"## Text\n{text.strip()}")
    if n_images:
        parts.append(f"## Images\n{n_images} image(s) attached, in the order given.")
    parts.append(f"## Question\n{question.strip()}")
    parts.append("The learner's spoken answer is in the attached audio.")
    return "\n\n".join(parts)


def load_image(path: Path) -> types.Part:
    mime = mimetypes.guess_type(path.name)[0]
    if not mime or not mime.startswith("image/"):
        sys.exit(f"{path} doesn't look like an image file.")
    return types.Part.from_bytes(data=path.read_bytes(), mime_type=mime)


def parse_image_paths(raw: str) -> list[Path]:
    """Parse comma- and/or space-separated paths (quotes and drag-and-drop escapes ok)."""
    try:
        tokens = shlex.split(raw)
    except ValueError:
        tokens = [raw]
    paths: list[Path] = []
    for token in tokens:
        whole = Path(token).expanduser()
        # A token that is a real file stays whole (filenames may contain commas).
        pieces = [token] if whole.is_file() else token.split(",")
        paths += [Path(x.strip()).expanduser() for x in pieces if x.strip()]
    missing = [str(x) for x in paths if not x.is_file()]
    if missing:
        sys.exit("Image not found: " + ", ".join(missing))
    return paths


def ask_image_paths() -> list[Path]:
    """Prompt for optional image paths, separated by commas (drag-and-drop works)."""
    raw = input("Image path(s), comma separated (optional, Enter to skip): ").strip()
    return parse_image_paths(raw) if raw else []


def get_feedback(client: genai.Client, model: str, text: str, question: str,
                 audio_path: Path, image_paths: list[Path] | None = None) -> tuple[str, str]:
    image_paths = image_paths or []
    contents: list = [build_user_prompt(text, question, len(image_paths))]
    contents += [load_image(path) for path in image_paths]
    uploaded = client.files.upload(file=str(audio_path))
    try:
        response = client.models.generate_content(
            model=model,
            contents=contents + [uploaded],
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
    """Read lines until an empty line (or Ctrl-D). Leading blank lines are ignored."""
    print(f"{prompt} (press Enter on an empty line to finish)")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if not line.strip():
            if lines:
                break
            continue
        lines.append(line)
    print()
    return "\n".join(lines).strip()


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive Dutch B1 speaking practice.")
    p.add_argument("-o", "--output", type=Path,
                   help="Feedback file (default: outputs/feedback_<timestamp>.txt)")
    p.add_argument("-i", "--image", type=Path, nargs="+",
                   help="One or more images to talk about (skips the image prompt)")
    p.add_argument("--save-audio", type=Path,
                   help="Keep the recording at this path (default: discarded)")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"Gemini model (default: {DEFAULT_MODEL})")
    args = p.parse_args()

    client = get_client()

    image_paths = args.image or ask_image_paths()
    text = read_multiline("Paste the Dutch text" + (" (optional with images)" if image_paths else ""))
    if not text and not image_paths:
        sys.exit("Give a text, at least one image, or both.")
    question = input("Question about the text: ").strip()
    if not question:
        sys.exit("No question given.")
    print()

    with tempfile.TemporaryDirectory() as tmp:
        audio = record_until_enter()
        audio_path = args.save_audio or Path(tmp) / "answer.wav"
        save_wav(audio, audio_path)
        print(f"Recorded {len(audio) / SAMPLE_RATE:.1f}s of audio. Getting feedback...")

        try:
            transcript, feedback = get_feedback(client, args.model, text, question, audio_path, image_paths)
        except errors.APIError as e:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            kept = OUTPUT_DIR / f"failed_{datetime.now():%Y%m%d_%H%M%S}.wav"
            shutil.copy(audio_path, kept)
            sys.exit(f"\nGemini API error: {e}\nYour recording was kept at {kept}")

    out = args.output or OUTPUT_DIR / f"feedback_{datetime.now():%Y%m%d_%H%M%S}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        (f"IMAGES:\n" + "\n".join(map(str, image_paths)) + "\n\n" if image_paths else "")
        + (f"TEXT:\n{text}\n\n" if text else "")
        + f"QUESTION:\n{question}\n\n"
        f"ANSWER (TRANSCRIPT):\n{transcript}\n\n"
        f"FEEDBACK:\n{feedback}\n",
        encoding="utf-8",
    )
    print(f"\nTRANSCRIPT:\n{transcript}\n\n{feedback}\n\nSaved to {out}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nCancelled.")

# Ik maak graag mijn huiswerk op slaapkamer. waar maakt u graag uw huiswerk maaken? vertel op waarom?


# Ik neem elke dag twee keer pauzen op mijn werk. Hoe vaak neemt u pauzen? Vertel ook wat u dan doet?