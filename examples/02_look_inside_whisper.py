"""
02 - Look inside Whisper, step by step.

Instead of one "magic" call, this script runs each stage on its own and prints what comes out,
so you can see the shapes and numbers described in docs/how-whisper-works.md.

    Step 1  sound file  -> 16 kHz numbers
    Step 2  numbers     -> log-Mel spectrogram (80 x 3000), saved as a picture
    Step 3  model sizes -> layers, width, attention heads, parameters
    Step 4  encoder     -> 1500 vectors per layer (13 outputs for whisper-small)
    Step 5  language    -> which language Whisper thinks it hears
    Step 6  decoder     -> tokens one by one, each with its probability
    Step 7  text

How to run (from the repo folder)
    python examples/02_look_inside_whisper.py audio/my_recording.wav

Real output for the sample recording (python examples/02_look_inside_whisper.py audio/jfk.flac)
    STEP 1  audio: 16000 samples per second, 11.00 s, 176000 samples
    STEP 2  input features: torch.Size([1, 80, 3000])  (batch, Mel bands, frames)
            values from -0.54 to 1.46; picture saved to spectrogram.png
    STEP 3  openai/whisper-small: 12 encoder layers, 12 decoder layers, width 768,
            12 attention heads, vocabulary 51865 tokens, 241.7 million parameters
    STEP 4  encoder outputs: 13 (layer 0 = after the convolutions, 1-12 = after each block)
            layer  0: torch.Size([1, 1500, 768])
            ...
            layer 12: torch.Size([1, 1500, 768])
            your speech fills the first 550 of 1500 frames (20 ms each)
    STEP 5  language: <|en|> 0.96, <|ar|> 0.01, <|ru|> 0.00
    STEP 6  tokens:
               50258  <|startoftranscript|>
               50259  <|en|>
               50359  <|transcribe|>
               50363  <|notimestamps|>
                 400  ' And'           p = 0.80
                 370  ' so'            p = 0.99
                 452  ' my'            p = 0.53
                7177  ' fellow'        p = 1.00
                6280  ' Americans'     p = 0.95
                 ...
                  13  '.'              p = 0.88
               50257  <|endoftext|>    p = 0.98
    STEP 7  text: 'And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.'
"""

import argparse

import librosa
import matplotlib
matplotlib.use("Agg")  # save figures to files without opening a window
import matplotlib.pyplot as plt
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

SAMPLE_RATE = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--figure", default="spectrogram.png")
    args = ap.parse_args()

    # ---------------- STEP 1: load the sound ----------------
    audio, _ = librosa.load(args.audio, sr=SAMPLE_RATE, mono=True)
    print(f"STEP 1  audio: {SAMPLE_RATE} samples per second, "
          f"{len(audio) / SAMPLE_RATE:.2f} s, {len(audio)} samples")

    # ---------------- STEP 2: log-Mel spectrogram ----------------
    # The processor pads (or cuts) to 30 s and makes the 80 x 3000 picture of the sound.
    processor = WhisperProcessor.from_pretrained(args.model)
    features = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
    print(f"STEP 2  input features: {features.shape}  (batch, Mel bands, frames)")
    print(f"        values from {features.min():.2f} to {features.max():.2f}; "
          f"picture saved to {args.figure}")

    seconds_shown = min(30.0, len(audio) / SAMPLE_RATE + 0.5)
    n_frames = int(seconds_shown * 100)  # 100 frames per second (one every 10 ms)
    plt.figure(figsize=(8, 3))
    plt.imshow(features[0, :, :n_frames], origin="lower", aspect="auto",
               extent=[0, n_frames / 100, 0, features.shape[1]], cmap="magma")
    plt.xlabel("time (s)")
    plt.ylabel("Mel band (low to high pitch)")
    plt.title("What Whisper 'sees': log-Mel spectrogram")
    plt.colorbar(label="log energy (scaled)")
    plt.tight_layout()
    plt.savefig(args.figure, dpi=150)

    # ---------------- STEP 3: the model and its size ----------------
    model = WhisperForConditionalGeneration.from_pretrained(args.model).eval()
    cfg = model.config
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"STEP 3  {args.model}: {cfg.encoder_layers} encoder layers, {cfg.decoder_layers} decoder layers, "
          f"width {cfg.d_model},")
    print(f"        {cfg.encoder_attention_heads} attention heads, vocabulary {cfg.vocab_size} tokens, "
          f"{n_params:.1f} million parameters")

    # ---------------- STEP 4: the encoder ----------------
    with torch.no_grad():
        enc = model.model.encoder(features, output_hidden_states=True)
    hidden = enc.hidden_states  # tuple: layer 0 (input to block 1) ... layer N (output of block N)
    print(f"STEP 4  encoder outputs: {len(hidden)} "
          f"(layer 0 = after the convolutions, 1-{len(hidden) - 1} = after each block)")
    for i, h in enumerate(hidden):
        print(f"        layer {i:2d}: {h.shape}")
    speech_frames = int(len(audio) / SAMPLE_RATE / 0.02)
    print(f"        your speech fills the first {speech_frames} of {hidden[-1].shape[1]} frames (20 ms each)")

    # ---------------- STEP 5: language detection ----------------
    # Give the decoder only <|startoftranscript|> and see which language token it would write next.
    tok = processor.tokenizer
    sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
    lang_to_id = model.generation_config.lang_to_id  # e.g. {"<|en|>": 50259, ...}
    with torch.no_grad():
        logits = model(encoder_outputs=enc,
                       decoder_input_ids=torch.tensor([[sot]])).logits[0, -1]
    lang_ids = torch.tensor(list(lang_to_id.values()))
    lang_probs = torch.softmax(logits[lang_ids], dim=-1)
    top = torch.topk(lang_probs, 3)
    names = list(lang_to_id.keys())
    print("STEP 5  language: " + ", ".join(f"{names[i]} {p:.2f}" for p, i in zip(top.values, top.indices)))

    # ---------------- STEP 6: the decoder writes tokens ----------------
    with torch.no_grad():
        out = model.generate(features, language="en", task="transcribe",
                             return_dict_in_generate=True, output_scores=True)
    sequence = out.sequences[0].tolist()
    n_new = len(out.scores)                 # tokens the model chose itself
    prompt = sequence[:len(sequence) - n_new]
    print("STEP 6  tokens:")
    for t in prompt:                        # special tokens we (or generate) put in front
        print(f"          {t:6d}  {tok.convert_ids_to_tokens(t)}")
    for t, step_scores in zip(sequence[len(prompt):], out.scores):
        p = torch.softmax(step_scores[0], dim=-1)[t].item()
        piece = tok.convert_ids_to_tokens(t)
        shown = piece if piece.startswith("<|") else repr(tok.decode([t]))
        print(f"          {t:6d}  {shown:16s} p = {p:.2f}")

    # ---------------- STEP 7: tokens -> text ----------------
    text = tok.decode(sequence, skip_special_tokens=True).strip()
    print(f"STEP 7  text: {text!r}")


if __name__ == "__main__":
    main()
