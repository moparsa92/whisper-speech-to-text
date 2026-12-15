# Whisper speech-to-text: from zero to research

A beginner-friendly, hands-on guide to **OpenAI Whisper**: what it is, how it works inside, and practical Python code to turn speech into text, measure accuracy and pull out layer-by-layer embeddings.

If you have never used a speech model before, start here.

---

## What is Whisper, in one minute

- **What:** a free, open-source model that turns speech into text (and can translate into English).
- **Who:** built by **OpenAI** and released in 2022. It was trained on about 680,000 hours of speech in many languages.
- **How:** an **encoder–decoder Transformer**. The encoder "listens" to a picture of the sound (a log-Mel spectrogram). The decoder "writes" the text one token at a time.
- **Sizes:** tiny (39 M parameters), base (74 M), small (244 M), medium (769 M), large-v3 (1.55 B) and large-v3-turbo (809 M).

```
sound (any format) → 16 kHz mono → 30 s window → log-Mel spectrogram 80 × 3000
      → ENCODER (2 conv layers + 12 Transformer blocks in "small") → 1500 vectors
      → DECODER (12 blocks, reads the encoder output) → tokens → "Hello, how are you?"
```

![Whisper architecture](docs/figures/fig1_overview.png)

📖 **The full course (16 lessons): how Whisper works layer by layer, then a hands-on Spyder walkthrough:** [docs/how-whisper-works.md](docs/how-whisper-works.md)

---

## What's in this repo

| Script | What you learn | Output |
|---|---|---|
| [`00_handson_spyder.py`](examples/00_handson_spyder.py) | **start here:** downloads a sample recording, turns it into text, reads every layer (Spyder cells) | text, word timestamps, layer outputs |
| [`01_quick_transcribe.py`](examples/01_quick_transcribe.py) | the simplest way to get text from a recording | text, and text with timestamps |
| [`02_look_inside_whisper.py`](examples/02_look_inside_whisper.py) | every stage on its own: spectrogram, encoder layers, language detection, tokens and their probabilities | printed shapes and tokens, `spectrogram.png` |
| [`03_transcribe_folder.py`](examples/03_transcribe_folder.py) | transcribe many files and score them | `transcripts.csv`, accuracy and word error rate |
| [`04_layer_embeddings.py`](examples/04_layer_embeddings.py) | use the encoder's hidden layers as a description of the sound | similarity per layer, `embeddings.npz` |

Each script starts with a comment that explains what it does, how to run it, and an example of its output.

---

## Getting started (step by step)

**1. Install Python.** The easiest way is [Anaconda](https://www.anaconda.com/download). Open the **Anaconda Prompt** (Windows) or a Terminal (Mac).

**2. Make a clean environment and install the packages:**
```
conda create -n whisper python=3.11 -y
conda activate whisper
pip install -r requirements.txt spyder
```

**3. Open Spyder** (type `spyder` in the same prompt), open `examples/00_handson_spyder.py` and run it cell by cell with Ctrl+Enter. It downloads a sample recording for you.

**4. Or use the command line on any file:**
```
python examples/01_quick_transcribe.py audio/jfk.flac
```
The first run downloads the model (about 1 GB for `small`) and saves it, so later runs start faster.

**5. Then look inside:**
```
python examples/02_look_inside_whisper.py audio/jfk.flac
```

**No GPU?** Everything works on a normal laptop CPU. It's just slower. Use `--model openai/whisper-base` for quicker tests. With a GPU (or in Google Colab with a T4 GPU), the scripts use it automatically.

---

## Practical tips

- **Pick the size:** start with `small`. Go to `base` if it's too slow, or to `large-v3-turbo` if you have a GPU and need more accuracy.
- **Set the language** (`--language english`). It's faster and avoids wrong guesses on short clips.
- **Compare text fairly:** lower-case it and remove punctuation before scoring (script 03 does this).
- **Watch for hallucinations:** on silence or noise, Whisper can invent text. Check the token probabilities (script 02).
- **Real-word bias:** Whisper tends to turn nonwords into real words ("hep" → "help"), because its decoder has learned the language.

---

## Used in research

I use this exact toolkit in my PhD research. There, Whisper's speech-to-text and its encoder layers serve as measures of how people adapt their speech when they hear it altered in real time: [whisper-speech-adaptation](https://github.com/moparsa92/whisper-speech-adaptation).

## References

- Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision.* [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)
- Original code: [github.com/openai/whisper](https://github.com/openai/whisper)
- Hugging Face models: [huggingface.co/openai](https://huggingface.co/openai)

## License

MIT, see [LICENSE](LICENSE). Whisper's model weights are also MIT-licensed by OpenAI.
