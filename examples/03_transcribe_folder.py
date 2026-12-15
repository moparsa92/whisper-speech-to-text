"""
03 - Transcribe a whole folder of recordings and measure accuracy.

This is the "real work" script: it goes through every audio file in a folder, saves the
transcripts to a CSV file you can open in Excel, and (if you give the correct words)
computes accuracy and word error rate (WER).

How to run (from the repo folder)
    # only transcribe
    python examples/03_transcribe_folder.py audio/ --out transcripts.csv

    # transcribe AND score against the correct words
    python examples/03_transcribe_folder.py audio/ --reference audio/reference.csv --out transcripts.csv

reference.csv has two columns, the file name and what was really said:
    file,reference
    word_001.wav,head
    word_002.wav,heck
    word_003.wav,hep

Example output (illustrative; your files and numbers will differ)
    Found 3 files. Model openai/whisper-small on cpu, batch size 8
    100%|##########| 3/3 [00:04<00:00]
    file           seconds  text     reference  correct
    word_001.wav      0.85  Head.    head       True
    word_002.wav      0.80  Heck.    heck       True
    word_003.wav      0.83  Help.    hep        False

    Accuracy: 66.7% (2 of 3)    WER: 33.3%
    Saved transcripts.csv

Note: "hep" is not an English word, so Whisper's language knowledge pulls it toward the real word "help".
"""

import argparse
import re
from pathlib import Path

import jiwer
import librosa
import pandas as pd
import torch
from tqdm import tqdm
from transformers import pipeline

SAMPLE_RATE = 16000
AUDIO_TYPES = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}


def normalize(text):
    """Lower-case and remove punctuation, so 'Head.' and 'head' count as the same."""
    text = re.sub(r"[^\w\s']", " ", str(text).lower())
    return " ".join(text.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="folder with audio files")
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--language", default="english")
    ap.add_argument("--reference", default=None, help="optional CSV with columns file,reference")
    ap.add_argument("--batch", type=int, default=8, help="files processed together (lower it if memory runs out)")
    ap.add_argument("--out", default="transcripts.csv")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in AUDIO_TYPES)
    if not files:
        raise SystemExit(f"No audio files found in {args.folder}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Found {len(files)} files. Model {args.model} on {device}, batch size {args.batch}")
    asr = pipeline("automatic-speech-recognition", model=args.model, device=device, chunk_length_s=30)

    rows = []
    for start in tqdm(range(0, len(files), args.batch), unit="batch"):
        batch_files = files[start:start + args.batch]
        audios = [librosa.load(f, sr=SAMPLE_RATE, mono=True)[0] for f in batch_files]
        inputs = [{"raw": a, "sampling_rate": SAMPLE_RATE} for a in audios]
        results = asr(inputs, batch_size=args.batch,
                      generate_kwargs={"language": args.language, "task": "transcribe"})
        for f, a, r in zip(batch_files, audios, results):
            rows.append({"file": f.name, "seconds": round(len(a) / SAMPLE_RATE, 2), "text": r["text"].strip()})

    df = pd.DataFrame(rows)

    if args.reference:
        ref = pd.read_csv(args.reference)
        df = df.merge(ref[["file", "reference"]], on="file", how="left")
        scored = df.dropna(subset=["reference"]).copy()
        scored["correct"] = scored["text"].map(normalize) == scored["reference"].map(normalize)
        df = df.merge(scored[["file", "correct"]], on="file", how="left")
        wer = jiwer.wer(scored["reference"].map(normalize).tolist(), scored["text"].map(normalize).tolist())
        print(df.to_string(index=False))
        print(f"\nAccuracy: {scored['correct'].mean():.1%} ({scored['correct'].sum()} of {len(scored)})"
              f"    WER: {wer:.1%}")
    else:
        print(df.to_string(index=False))

    df.to_csv(args.out, index=False)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
