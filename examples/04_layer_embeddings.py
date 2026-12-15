"""
04 - Use Whisper's encoder as a "sound description" (embeddings), layer by layer.

Speech-to-text only uses the decoder's final answer. But the encoder's hidden layers are useful
on their own: each layer turns every 20 ms of sound into a vector of numbers. Researchers use
these vectors to measure speech (for example, how a vowel changes), which is what I do in my
speech adaptation study.

This script compares two recordings, layer by layer:
    similarity close to 1.0 -> the layer "thinks" the two sounds are alike
    lower similarity        -> the layer separates them

How to run (from the repo folder)
    python examples/04_layer_embeddings.py audio/head.wav audio/had.wav
    python examples/04_layer_embeddings.py audio/head.wav audio/had.wav --start 0.10 --end 0.30

--start/--end pick a time window in seconds (for example just the vowel). Default: the whole recording.

Example output (illustrative; your numbers will differ)
    openai/whisper-small: 13 encoder outputs, each 768 numbers per 20 ms frame
    window: 0.00-0.85 s (head.wav), 0.00-0.90 s (had.wav)

    layer   cosine similarity
       0    0.97  ###################
       4    0.93  ##################
       8    0.81  ################
      12    0.74  ##############
    Saved embeddings.npz  (array 'a' and 'b': shape 13 x 768)

Typical pattern: early layers see two similar-sounding words as alike; later layers, which carry
more "which speech sound is this" information, separate them more.
"""

import argparse

import librosa
import numpy as np
import torch
from transformers import WhisperFeatureExtractor, WhisperModel

SAMPLE_RATE = 16000
FRAME_S = 0.02  # each encoder vector covers 20 ms


def layer_means(path, extractor, model, start, end):
    """Return an array (n_layers + 1, width): the average vector in the time window for every layer."""
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    duration = len(audio) / SAMPLE_RATE
    end = duration if end is None else min(end, duration)
    features = extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
    with torch.no_grad():
        hidden = model.encoder(features, output_hidden_states=True).hidden_states
    first, last = int(start / FRAME_S), max(int(start / FRAME_S) + 1, int(np.ceil(end / FRAME_S)))
    means = np.stack([h[0, first:last].mean(dim=0).numpy() for h in hidden])
    return means, (start, end)


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio_a")
    ap.add_argument("audio_b")
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--out", default="embeddings.npz")
    args = ap.parse_args()

    extractor = WhisperFeatureExtractor.from_pretrained(args.model)
    model = WhisperModel.from_pretrained(args.model).eval()  # encoder + decoder, no text head

    a, win_a = layer_means(args.audio_a, extractor, model, args.start, args.end)
    b, win_b = layer_means(args.audio_b, extractor, model, args.start, args.end)
    print(f"{args.model}: {a.shape[0]} encoder outputs, each {a.shape[1]} numbers per 20 ms frame")
    print(f"window: {win_a[0]:.2f}-{win_a[1]:.2f} s ({args.audio_a}), {win_b[0]:.2f}-{win_b[1]:.2f} s ({args.audio_b})\n")

    print("layer   cosine similarity")
    for layer in range(a.shape[0]):
        s = cosine(a[layer], b[layer])
        print(f"  {layer:3d}    {s:.2f}  " + "#" * int(round(max(s, 0) * 20)))

    np.savez(args.out, a=a, b=b)
    print(f"Saved {args.out}  (array 'a' and 'b': shape {a.shape[0]} x {a.shape[1]})")


if __name__ == "__main__":
    main()
