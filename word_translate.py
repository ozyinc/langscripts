#!/usr/bin/env python3
"""Hands-free Dutch word translator.

Loops forever: say a Dutch word, get the English translation from Gemini.
If Gemini can't make out the word, you're asked to type it instead.
Every word is saved to outputs/words_<timestamp>.txt. Ctrl-C to stop.

    uv run word_translate.py
"""

import argparse
import io
import json
import queue
from datetime import datetime

import numpy as np
import sounddevice as sd
import soundfile as sf
from google import genai
from google.genai import types

from common import DEFAULT_MODEL, OUTPUT_DIR, SAMPLE_RATE, get_client, stop_stream

BLOCK = int(SAMPLE_RATE * 0.03)   # 30 ms analysis blocks
CALIBRATE_BLOCKS = 10             # ~0.3 s of ambient noise to set the threshold
SILENCE_END_S = 1.0               # stop after this much silence once speech began
MAX_SPEECH_S = 8.0
PREROLL_BLOCKS = 10               # keep audio just before speech starts

AUDIO_PROMPT = """\
You are a Dutch-English dictionary. The audio contains a learner saying ONE \
Dutch word (or a short phrase). Identify it and translate it into English.

Set "understood" to false if the audio is silent, too noisy, not Dutch, \
contains no clear word, or you are not reasonably sure which Dutch word was \
said. Never guess wildly: when unsure, understood=false and leave the other \
fields empty.

If understood: "word" is the Dutch word as written (include "de"/"het" for \
nouns), "translation" lists the main English meanings (most common first), \
and "example" is one short, simple B1-level Dutch sentence with an English \
translation in parentheses.
"""

TEXT_PROMPT = """\
You are a Dutch-English dictionary. Translate the given Dutch word or phrase \
into English. Set understood=true. "word" is the corrected Dutch spelling \
(include "de"/"het" for nouns), "translation" lists the main English \
meanings (most common first), and "example" is one short, simple B1-level \
Dutch sentence with an English translation in parentheses. If it is not a \
Dutch word, set understood=false.
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "understood": {"type": "boolean"},
        "word": {"type": "string"},
        "translation": {"type": "string"},
        "example": {"type": "string"},
    },
    "required": ["understood", "word", "translation", "example"],
}


def listen_for_word() -> np.ndarray:
    """Wait for speech, record it, and return once the speaker pauses."""
    blocks: queue.Queue[np.ndarray] = queue.Queue()
    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                            blocksize=BLOCK, callback=lambda d, *_: blocks.put(d.copy()))
    stream.start()
    try:
        # Calibrate against ambient noise.
        levels = [rms(blocks.get()) for _ in range(CALIBRATE_BLOCKS)]
        threshold = max(300.0, 3 * float(np.median(levels)))

        preroll: list[np.ndarray] = []
        speech: list[np.ndarray] = []
        silent = 0
        while True:
            block = blocks.get()
            loud = rms(block) > threshold
            if not speech:
                preroll = (preroll + [block])[-PREROLL_BLOCKS:]
                if loud:
                    speech = preroll + []
                    silent = 0
                continue
            speech.append(block)
            silent = 0 if loud else silent + 1
            if (silent * BLOCK / SAMPLE_RATE >= SILENCE_END_S
                    or len(speech) * BLOCK / SAMPLE_RATE >= MAX_SPEECH_S):
                return np.concatenate(speech)
    finally:
        stop_stream(stream)


def rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(block.astype(np.float64) ** 2)))


def ask(client: genai.Client, model: str, system: str, contents: list) -> dict:
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=SCHEMA,
        ),
    )
    if not response.text:
        return {"understood": False, "word": "", "translation": "", "example": ""}
    return json.loads(response.text)


def translate_audio(client, model, audio) -> dict:
    buf = io.BytesIO()
    sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    part = types.Part.from_bytes(data=buf.getvalue(), mime_type="audio/wav")
    return ask(client, model, AUDIO_PROMPT, ["Translate the Dutch word I say.", part])


def translate_text(client, model, word: str) -> dict:
    return ask(client, model, TEXT_PROMPT, [f"Dutch word: {word}"])


def main() -> None:
    p = argparse.ArgumentParser(description="Speak Dutch words, get English translations.")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model (default: {DEFAULT_MODEL})")
    args = p.parse_args()

    client = get_client()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / f"words_{datetime.now():%Y%m%d_%H%M%S}.txt"
    print(f"Saving words to {out}\nSay a Dutch word (Ctrl-C to stop).\n")

    count = 0
    try:
        while True:
            print("Listening...")
            result = translate_audio(client, args.model, listen_for_word())
            if not result["understood"]:
                typed = input("Sorry, I couldn't understand that. Type the word (Enter to skip): ").strip()
                if not typed:
                    continue
                result = translate_text(client, args.model, typed)
                if not result["understood"]:
                    print("  That doesn't look like a Dutch word.\n")
                    continue

            print(f"  {result['word']}  ->  {result['translation']}")
            if result["example"]:
                print(f"  e.g. {result['example']}")
            print()
            with out.open("a", encoding="utf-8") as f:
                f.write(f"{result['word']} -> {result['translation']}\n"
                        + (f"    e.g. {result['example']}\n" if result["example"] else ""))
            count += 1
    except KeyboardInterrupt:
        print(f"\nDone. {count} word(s) saved to {out}")


if __name__ == "__main__":
    main()
