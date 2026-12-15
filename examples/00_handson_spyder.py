# -*- coding: utf-8 -*-
"""
00 - HANDS-ON: download a recording, turn it into text, and look at every layer.

Made for Spyder (also works in VS Code, PyCharm or Jupyter). The file is split into CELLS.
A cell starts with a line "# %%".

    Run one cell:            click inside it and press  Ctrl+Enter
    Run a cell and go next:  Shift+Enter
    Run the whole file:      F5

After each cell, open the "Variable Explorer" pane (top right in Spyder) to look at the
variables it made: you can double-click an array to see its numbers.

Before the first run, in the Anaconda Prompt:
    conda activate whisper
    pip install -r requirements.txt
then start Spyder from that same prompt by typing:  spyder
"""

# %% CELL 1 - Settings: change these to use your own file or a different model
from pathlib import Path

MODEL_NAME = "openai/whisper-small"   # tiny / base / small / medium / large-v3 / large-v3-turbo
AUDIO_URL = "https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac"
AUDIO_FILE = Path("audio") / "jfk.flac"   # or put your own file here, e.g. Path("audio") / "my_recording.wav"
LANGUAGE = "english"                       # or None to let Whisper detect it
SAMPLE_RATE = 16000                        # Whisper always uses 16,000 samples per second

# %% CELL 2 - Download a sample recording (11 seconds of a famous 1961 speech)
import urllib.request

AUDIO_FILE.parent.mkdir(exist_ok=True)
if not AUDIO_FILE.exists():
    urllib.request.urlretrieve(AUDIO_URL, AUDIO_FILE)
print("Audio file:", AUDIO_FILE.resolve())

# %% CELL 3 - Load the audio as numbers
import librosa

audio, sr = librosa.load(AUDIO_FILE, sr=SAMPLE_RATE, mono=True)   # converts to 16 kHz, one channel
print(f"{len(audio)} samples at {sr} Hz = {len(audio) / sr:.2f} seconds")
print("first 5 samples:", audio[:5])

# %% CELL 4 - Load Whisper (downloads about 1 GB the first time, then it is saved on your computer)
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = WhisperProcessor.from_pretrained(MODEL_NAME)        # input preparation + tokenizer
model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME).to(device).eval()
print(f"{MODEL_NAME} loaded on {device}: "
      f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f} million parameters")

# %% CELL 5 - Speech to text in three lines
features = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(device)
token_ids = model.generate(features, language=LANGUAGE, task="transcribe")
text = processor.batch_decode(token_ids, skip_special_tokens=True)[0]
print("TEXT:", text)

# %% CELL 6 - The options you will use most
# language="english" / "persian" / ...   or leave it out to auto-detect
# task="transcribe" (same language)  or  task="translate" (to English)
# num_beams=5        beam search: a bit slower, often a bit more accurate
# return_timestamps=True   start/end time of each segment
out = model.generate(features, language=LANGUAGE, task="transcribe",
                     num_beams=5, return_timestamps=True)
print(processor.batch_decode(out, skip_special_tokens=False, decode_with_timestamps=True)[0])

# %% CELL 7 - Word-level timestamps with the pipeline (the easiest high-level tool)
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
               feature_extractor=processor.feature_extractor, device=device, chunk_length_s=30)
result = asr({"raw": audio, "sampling_rate": SAMPLE_RATE},
             return_timestamps="word", generate_kwargs={"language": LANGUAGE})
for w in result["chunks"]:
    print(f"{w['timestamp'][0]:5.2f}-{w['timestamp'][1]:5.2f}s  {w['text']}")

# %% CELL 8 - Look at the input Whisper really sees (log-Mel spectrogram)
import matplotlib.pyplot as plt

mel = features[0].cpu().numpy()                 # shape (80, 3000): 80 pitch bands x 3000 frames of 10 ms
print("input shape:", mel.shape)
plt.figure(figsize=(10, 3))
plt.imshow(mel[:, :int(len(audio) / SAMPLE_RATE * 100)], origin="lower", aspect="auto", cmap="magma")
plt.xlabel("frame (10 ms each)"); plt.ylabel("Mel band"); plt.title("log-Mel spectrogram")
plt.colorbar(); plt.tight_layout(); plt.show()

# %% CELL 9 - Read the output of EVERY encoder layer
with torch.no_grad():
    enc = model.model.encoder(features, output_hidden_states=True)
layers = enc.hidden_states                     # tuple of 13 tensors for whisper-small
n_speech = int(len(audio) / SAMPLE_RATE / 0.02)  # frames that contain speech (20 ms each)
for i, h in enumerate(layers):
    h = h[0, :n_speech]                           # (frames, 768)
    print(f"layer {i:2d}: shape {tuple(h.shape)}  mean size of a vector {h.norm(dim=1).mean():7.1f}")

# One layer as a matrix you can use: rows = 20 ms frames, columns = 768 features
layer8 = layers[8][0, :n_speech].cpu().numpy()
print("layer 8 as a NumPy array:", layer8.shape)

# %% CELL 10 - Ways to USE a layer's output
import numpy as np

# (a) one vector for the whole recording (average over time) -> e.g. speaker or emotion classifier
clip_vector = layer8.mean(axis=0)                     # (768,)
# (b) one vector for a time window, e.g. 1.0-1.5 s -> e.g. measure one vowel (as in my study)
window_vector = layer8[int(1.0 / 0.02):int(1.5 / 0.02)].mean(axis=0)
# (c) compare two moments: cosine similarity (1 = same, 0 = unrelated)
cos = float(np.dot(clip_vector, window_vector) / (np.linalg.norm(clip_vector) * np.linalg.norm(window_vector)))
print(f"clip vector {clip_vector.shape}, window vector {window_vector.shape}, cosine {cos:.2f}")
# (d) save everything for later (e.g. scikit-learn, statistics in R)
np.savez("whisper_layers.npz", **{f"layer{i}": l[0, :n_speech].cpu().numpy() for i, l in enumerate(layers)})
print("saved whisper_layers.npz")

# %% CELL 11 - How sure was the model about each word piece?
out = model.generate(features, language=LANGUAGE, task="transcribe",
                     return_dict_in_generate=True, output_scores=True)
seq = out.sequences[0].tolist()
new_tokens = seq[len(seq) - len(out.scores):]
for t, s in zip(new_tokens, out.scores):
    p = torch.softmax(s[0], dim=-1)[t].item()
    print(f"{t:6d}  {processor.tokenizer.decode([t])!r:18}  p = {p:.2f}")
