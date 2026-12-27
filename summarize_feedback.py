#!/usr/bin/env python3
"""Summarise your speaking-practice feedback files with Gemini.

Reads outputs/feedback_*.txt (oldest to newest), asks Gemini to find the
recurring mistakes, progress and priorities, and saves the result to
outputs/summary_<timestamp>.txt.

    uv run summarize_feedback.py              # all feedback files
    uv run summarize_feedback.py --last 5     # only the 5 most recent
    uv run summarize_feedback.py outputs/feedback_A.txt outputs/feedback_B.txt
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from google.genai import errors, types

from common import DEFAULT_MODEL, OUTPUT_DIR, get_client

SYSTEM_PROMPT = """\
You are a Dutch language coach. You receive several feedback reports from \
the learner's B1 speaking practice sessions, oldest first. Each report \
contains the exercise (text/question), a transcript of the learner's spoken \
answer, and a teacher's feedback.

Write ONE concise summary across all sessions, in English with Dutch \
examples in Dutch, using these markdown sections:

## Overview
2-3 sentences: how many sessions, overall level impression against B1.

## Recurring mistakes
Group by category (verb conjugation, word order, de/het, prepositions, \
vocabulary, pronunciation, fluency, ...). For each: how often it appears, \
2-3 real examples taken from the reports (said -> correct), and the rule in \
one line. Order by frequency/importance. Don't list one-off slips.

## Progress
What has improved or worsened between older and newer sessions. Say so \
honestly if there is no clear trend.

## Strengths
What the learner does reliably well.

## Top 5 priorities
Concrete things to practise next, each with a tiny exercise idea.

## Phrases worth memorising
5-10 useful B1 phrases/connectors from the model answers.

Base everything strictly on the reports; do not invent mistakes.
"""


def main() -> None:
    p = argparse.ArgumentParser(description="Summarise speaking-practice feedback with Gemini.")
    p.add_argument("files", nargs="*", type=Path,
                   help="Feedback files (default: all outputs/feedback_*.txt)")
    p.add_argument("--last", type=int, metavar="N", help="only the N most recent files")
    p.add_argument("-o", "--output", type=Path,
                   help="Summary file (default: outputs/summary_<timestamp>.txt)")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model (default: {DEFAULT_MODEL})")
    args = p.parse_args()

    files = sorted(args.files or OUTPUT_DIR.glob("feedback_*.txt"))
    if args.last:
        files = files[-args.last:]
    if not files:
        sys.exit("No feedback files found in outputs/.")

    reports = "\n\n".join(
        f"=== SESSION {i}: {f.name} ===\n{f.read_text(encoding='utf-8').strip()}"
        for i, f in enumerate(files, 1)
    )
    print(f"Summarising {len(files)} feedback file(s) ({len(reports):,} characters)...")

    client = get_client()
    try:
        response = client.models.generate_content(
            model=args.model,
            contents=reports,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.3),
        )
    except errors.APIError as e:
        sys.exit(f"Gemini API error: {e}")
    if not response.text:
        sys.exit("Gemini returned no text (possibly blocked). Try again.")

    out = args.output or OUTPUT_DIR / f"summary_{datetime.now():%Y%m%d_%H%M%S}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    header = f"SUMMARY OF {len(files)} SESSION(S): {files[0].name} ... {files[-1].name}\n\n"
    out.write_text(header + response.text.strip() + "\n", encoding="utf-8")
    print(f"\n{response.text.strip()}\n\nSaved to {out}")


if __name__ == "__main__":
    main()
