#!/usr/bin/env python3
"""Repair an interrupted backup recording (outputs/recording_*.wav).

If a run froze or was killed mid-recording, the backup WAV has an unfinished
header that some tools (and Gemini) reject. This rewrites it as a clean WAV.

    uv run recover_recording.py outputs/recording_20261115_203242.wav
"""

import sys
from pathlib import Path

import soundfile as sf


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    audio, rate = sf.read(src, dtype="int16")
    dst = src.with_name(f"recovered_{src.name.removeprefix('recording_')}")
    sf.write(dst, audio, rate, subtype="PCM_16")
    print(f"Recovered {len(audio) / rate:.1f}s of audio -> {dst}")


if __name__ == "__main__":
    main()
