"""
01 - The quickest way to turn a sound file into text with Whisper.

What it does
    1. loads a sound file and converts it to what Whisper needs (16,000 Hz, mono)
    2. downloads the Whisper model the first time (later runs use the saved copy)
    3. prints the transcript, and the transcript with timestamps

How to run (from the repo folder)
    python examples/01_quick_transcribe.py audio/my_recording.wav
    python examples/01_quick_transcribe.py audio/my_recording.wav --model openai/whisper-base

Real output for the sample recording (audio/jfk.flac, downloaded by 00_handson_spyder.py)
    Loading openai/whisper-small on cpu ...
    Audio: 11.0 seconds

    TEXT:
      And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.

    WITH TIMESTAMPS:
      [ 0.00s -> 11.00s]  And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
"""

import argparse

import librosa
import torch
from transformers import pipeline

SAMPLE_RATE = 16000  # Whisper always expects 16,000 samples per second


def main():
    ap = argparse.ArgumentParser(description="Transcribe one audio file with Whisper.")
    ap.add_argument("audio", help="path to a .wav, .mp3 or .flac file")
    ap.add_argument("--model", default="openai/whisper-small",
                    help="openai/whisper-tiny, -base, -small, -medium, -large-v3 or -large-v3-turbo")
    ap.add_argument("--language", default="english", help="spoken language; use 'auto' to let Whisper guess")
    args = ap.parse_args()

    # Use the GPU if there is one, otherwise the CPU.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model} on {device} ...")

    # A "pipeline" bundles the three parts: input preparation, the model and turning tokens into text.
    # chunk_length_s=30 lets it handle recordings longer than Whisper's 30-second window.
    asr = pipeline("automatic-speech-recognition", model=args.model,
                   device=device, chunk_length_s=30)

    # Load the audio as a list of numbers at 16 kHz, one channel.
    audio, _ = librosa.load(args.audio, sr=SAMPLE_RATE, mono=True)
    print(f"Audio: {len(audio) / SAMPLE_RATE:.1f} seconds\n")

    generate_kwargs = {"task": "transcribe"}
    if args.language != "auto":
        generate_kwargs["language"] = args.language

    # 1) plain text
    result = asr({"raw": audio, "sampling_rate": SAMPLE_RATE}, generate_kwargs=generate_kwargs)
    print("TEXT:")
    print("  " + result["text"].strip())

    # 2) text with start and end times for each piece
    result = asr({"raw": audio, "sampling_rate": SAMPLE_RATE},
                 return_timestamps=True, generate_kwargs=generate_kwargs)
    print("\nWITH TIMESTAMPS:")
    for chunk in result["chunks"]:
        start, end = chunk["timestamp"]
        end = end if end is not None else len(audio) / SAMPLE_RATE
        print(f"  [{start:5.2f}s -> {end:5.2f}s]  {chunk['text'].strip()}")


if __name__ == "__main__":
    main()
