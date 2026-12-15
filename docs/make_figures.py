"""
Makes every figure in docs/figures/ from a real recording and the real whisper-small model.

    python docs/make_figures.py

Needs the packages in requirements.txt. Downloads the sample recording (jfk.flac from the
openai/whisper repository) and the model the first time.
"""

import urllib.request
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from transformers import WhisperForConditionalGeneration, WhisperProcessor

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
AUDIO = Path("audio") / "jfk.flac"
URL = "https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac"
SR = 16000
MODEL = "openai/whisper-small"

# ----------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9CA3AF", "axes.labelcolor": "#374151",
    "xtick.color": "#4B5563", "ytick.color": "#4B5563",
    "axes.titleweight": "semibold", "axes.titlesize": 11, "axes.titlecolor": "#111827",
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})
INK = "#111827"
MUTED = "#6B7280"
C = {  # (edge, fill)
    "input": ("#15803D", "#DCFCE7"),
    "conv": ("#0F766E", "#CCFBF1"),
    "enc": ("#1D4ED8", "#DBEAFE"),
    "attn": ("#1E40AF", "#BFDBFE"),
    "dec": ("#C2410C", "#FFEDD5"),
    "xattn": ("#7C3AED", "#EDE9FE"),
    "mlp": ("#374151", "#F3F4F6"),
    "norm": ("#6B7280", "#FFFFFF"),
    "out": ("#B91C1C", "#FEE2E2"),
}


def box(ax, x, y, w, h, text, kind, fs=10, bold=False, r=0.12, lw=1.4, color=None, z=3):
    ec, fc = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=z + 1,
            color=color or INK, fontweight="semibold" if bold else "normal")


def arrow(ax, p, q, color="#4B5563", lw=1.4, rad=0.0, z=2, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def plus(ax, x, y, z=5):
    ax.add_patch(plt.Circle((x, y), 0.17, fc="white", ec="#374151", lw=1.2, zorder=z))
    ax.text(x, y - 0.01, "+", ha="center", va="center", fontsize=11, zorder=z + 1, color=INK)


def canvas(w, h, figw):
    fig, ax = plt.subplots(figsize=(figw, figw * h / w))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


# ----------------------------------------------------------------- data
AUDIO.parent.mkdir(exist_ok=True)
if not AUDIO.exists():
    urllib.request.urlretrieve(URL, AUDIO)
audio, _ = librosa.load(AUDIO, sr=SR, mono=True)
dur = len(audio) / SR

processor = WhisperProcessor.from_pretrained(MODEL)
model = WhisperForConditionalGeneration.from_pretrained(MODEL, attn_implementation="eager").eval()
feats = processor(audio, sampling_rate=SR, return_tensors="pt").input_features
mel = feats[0].numpy()
n_mel_frames = int(dur * 100)
n_enc = int(dur / 0.02)

with torch.no_grad():
    enc = model.model.encoder(feats, output_hidden_states=True)
    gen = model.generate(feats, language="en", task="transcribe")[0].tolist()
tok = processor.tokenizer
prompt = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
text_ids = [i for i in gen if i < tok.convert_tokens_to_ids("<|endoftext|>")]
seq = torch.tensor(prompt + text_ids + [tok.convert_tokens_to_ids("<|endoftext|>")])
prompt_len = len(prompt)
with torch.no_grad():
    full = model(encoder_outputs=enc, decoder_input_ids=seq[None], output_attentions=True)

# ===================================================================== FIG 1
fig, ax = canvas(17, 10.0, 15)
ax.text(0.2, 9.7, "Whisper: an encoder–decoder Transformer for speech", fontsize=15,
        fontweight="bold", color=INK, va="center")

# left: real audio and spectrogram thumbnails
ax.text(0.25, 7.95, "1  Audio (16 kHz)", fontsize=10.5, fontweight="semibold", color=C["input"][0])
iax = ax.inset_axes([0.25, 6.15, 3.6, 1.6], transform=ax.transData)
t = np.arange(len(audio)) / SR
iax.plot(t, audio, lw=0.4, color=C["input"][0]); iax.set_xlim(0, dur)
iax.set_yticks([]); iax.set_xlabel("seconds", fontsize=8); iax.tick_params(labelsize=7)
ax.text(0.25, 5.2, "2  log-Mel spectrogram", fontsize=10.5, fontweight="semibold", color=C["input"][0])
ax.text(0.25, 4.88, "80 bands × 3000 frames (30 s)", fontsize=8.5, color=MUTED)
iax2 = ax.inset_axes([0.25, 2.75, 3.6, 1.9], transform=ax.transData)
iax2.imshow(mel[:, :n_mel_frames], origin="lower", aspect="auto", cmap="magma",
            extent=[0, dur, 0, 80])
iax2.set_xlabel("seconds", fontsize=8); iax2.set_ylabel("Mel band", fontsize=8); iax2.tick_params(labelsize=7)

# encoder column
ex, ew = 5.0, 4.0
ax.text(ex + ew / 2, 9.05, "ENCODER", ha="center", fontsize=12, fontweight="bold", color=C["enc"][0])
ax.text(ex + ew / 2, 8.7, "“the ears”", ha="center", fontsize=9.5, color=MUTED, style="italic")
box(ax, ex, 1.0, ew, 0.75, "2 × Conv1D + GELU  (3000 → 1500)", "conv", fs=9.2)
box(ax, ex, 2.15, ew, 0.6, "+  sinusoidal position encoding", "norm", fs=9.5)
for k in (2, 1):  # shadow cards = stacked layers
    ax.add_patch(FancyBboxPatch((ex + 0.12 * k, 3.15 + 0.12 * k), ew, 3.1, boxstyle="round,pad=0,rounding_size=0.15",
                                fc=C["enc"][1], ec=C["enc"][0], lw=1, alpha=0.5, zorder=2))
ax.add_patch(FancyBboxPatch((ex, 3.15), ew, 3.1, boxstyle="round,pad=0,rounding_size=0.15",
                            fc=C["enc"][1], ec=C["enc"][0], lw=1.6, zorder=3))
ax.text(ex + ew / 2, 5.88, "Encoder block", ha="center", fontsize=10.5, fontweight="semibold", zorder=4)
box(ax, ex + 0.35, 4.6, ew - 0.7, 0.75, "Self-attention (12 heads)", "attn", fs=9.5, z=5)
box(ax, ex + 0.35, 3.5, ew - 0.7, 0.75, "MLP  768 → 3072 → 768", "mlp", fs=9.5, z=5)
ax.text(ex + ew + 0.42, 4.7, "× 12", fontsize=14, fontweight="bold", color=C["enc"][0])
box(ax, ex, 6.75, ew, 0.6, "Encoder output: 1500 × 768", "enc", fs=9.5, bold=True)
arrow(ax, (3.95, 3.7), (ex - 0.05, 1.38), rad=0.25)
for y0, y1 in [(1.75, 2.15), (2.75, 3.15), (6.25 + 0.24, 6.75)]:
    arrow(ax, (ex + ew / 2, y0), (ex + ew / 2, y1))

# decoder column
dx, dw = 11.4, 4.3
ax.text(dx + dw / 2, 9.05, "DECODER", ha="center", fontsize=12, fontweight="bold", color=C["dec"][0])
ax.text(dx + dw / 2, 8.7, "“the writer”", ha="center", fontsize=9.5, color=MUTED, style="italic")
box(ax, dx, 2.15, dw, 0.6, "token embedding  +  learned position", "norm", fs=9.5)
for k in (2, 1):
    ax.add_patch(FancyBboxPatch((dx + 0.12 * k, 3.15 + 0.12 * k), dw, 3.1, boxstyle="round,pad=0,rounding_size=0.15",
                                fc=C["dec"][1], ec=C["dec"][0], lw=1, alpha=0.5, zorder=2))
ax.add_patch(FancyBboxPatch((dx, 3.15), dw, 3.1, boxstyle="round,pad=0,rounding_size=0.15",
                            fc=C["dec"][1], ec=C["dec"][0], lw=1.6, zorder=3))
ax.text(dx + dw / 2, 5.88, "Decoder block", ha="center", fontsize=10.5, fontweight="semibold", zorder=4)
box(ax, dx + 0.3, 4.95, dw - 0.6, 0.6, "Masked self-attention", "attn", fs=9.5, z=5)
box(ax, dx + 0.3, 4.2, dw - 0.6, 0.6, "Cross-attention → audio", "xattn", fs=9.5, z=5)
box(ax, dx + 0.3, 3.45, dw - 0.6, 0.6, "MLP  768 → 3072 → 768", "mlp", fs=9.5, z=5)
ax.text(dx + dw + 0.42, 4.7, "× 12", fontsize=14, fontweight="bold", color=C["dec"][0])
box(ax, dx, 6.75, dw, 0.6, "Linear + softmax over 51,865 tokens", "out", fs=9.5)
for y0, y1 in [(2.75, 3.15), (6.25 + 0.24, 6.75)]:
    arrow(ax, (dx + dw / 2, y0), (dx + dw / 2, y1))
# encoder -> cross-attention
arrow(ax, (ex + ew, 7.05), (dx + 0.3, 4.5), color=C["xattn"][0], lw=2.0, rad=-0.25, z=6)
ax.text(10.0, 7.4, "keys & values\nfrom the audio", ha="center", fontsize=8.5, color=C["xattn"][0])

# token rows
toks_in = ["SOT", "EN", "TRANS-\nCRIBE", "NO\nTIME", "And", "so", "my", "…"]
toks_out = ["EN", "TRANS-\nCRIBE", "NO\nTIME", "And", "so", "my", "fellow", "…"]
tw, gap = 0.56, 0.06
x0 = dx + dw / 2 - (len(toks_in) * (tw + gap) - gap) / 2
for i, (a, b) in enumerate(zip(toks_in, toks_out)):
    xi = x0 + i * (tw + gap)
    special = i < 4
    box(ax, xi, 0.95, tw, 0.75, a, "norm" if special else "input", fs=6.8 if special else 8.5, r=0.08, lw=1)
    box(ax, xi, 7.75, tw, 0.65, b, "norm" if i < 3 else "out", fs=6.8 if i < 3 else 8.5, r=0.08, lw=1)
    arrow(ax, (xi + tw / 2, 1.7), (xi + tw / 2, 2.15), lw=0.8, color="#9CA3AF")
    arrow(ax, (xi + tw / 2, 7.35), (xi + tw / 2, 7.75), lw=0.8, color="#9CA3AF")
ax.text(dx + dw / 2, 0.55, "input: special tokens + text written so far", ha="center", fontsize=8.5, color=MUTED)
ax.text(10.95, 8.07, "next\ntoken", ha="right", va="center", fontsize=8.5, color=MUTED)
fig.savefig(OUT / "fig1_overview.png")
plt.close(fig)

# ===================================================================== FIG 2
fig, axs = plt.subplots(2, 2, figsize=(13, 6.6), gridspec_kw={"hspace": 0.55, "wspace": 0.22})
a = axs[0, 0]
a.plot(t, audio, lw=0.35, color=C["input"][0])
a.set_title("a   The recording: 11 s of speech, resampled to 16,000 Hz, mono", loc="left")
a.set_xlabel("time (s)"); a.set_ylabel("amplitude"); a.set_xlim(0, dur)
a = axs[0, 1]
pad = np.zeros(30 * SR, dtype=np.float32); pad[:len(audio)] = audio
a.plot(np.arange(len(pad)) / SR, pad, lw=0.3, color=C["input"][0])
a.axvspan(dur, 30, color="#E5E7EB", alpha=0.7, lw=0)
a.text((dur + 30) / 2, 0, "padded with silence\nto exactly 30 s", ha="center", va="center", color=MUTED)
a.set_title("b   Padded (or cut) to Whisper's fixed 30-second window", loc="left")
a.set_xlabel("time (s)"); a.set_xlim(0, 30); a.set_yticks([])
a = axs[1, 0]
fb = processor.feature_extractor.mel_filters  # (201 freq bins, 80 filters)
freqs = np.linspace(0, SR / 2, fb.shape[0])
cmap = plt.get_cmap("viridis")
for k in range(fb.shape[1]):
    a.plot(freqs, fb[:, k] / fb[:, k].max(), color=cmap(k / fb.shape[1]), lw=0.9)
a.set_title("c   80 Mel filters: narrow at low pitch, wide at high pitch", loc="left")
a.set_xlabel("frequency (Hz)"); a.set_ylabel("weight"); a.set_xlim(0, 8000); a.set_yticks([])
a = axs[1, 1]
im = a.imshow(mel, origin="lower", aspect="auto", cmap="magma", extent=[0, 3000, 0, 80])
a.axvline(n_mel_frames, color="white", lw=1, ls="--")
a.text(n_mel_frames + 60, 70, "speech ends", color="white", fontsize=8.5)
a.set_title("d   Model input: log-Mel spectrogram, 80 × 3000", loc="left")
a.set_xlabel("frame (one every 10 ms, each 25 ms long)"); a.set_ylabel("Mel band")
cb = fig.colorbar(im, ax=a, fraction=0.04, pad=0.02); cb.set_label("log energy (scaled)", fontsize=8)
fig.savefig(OUT / "fig2_input.png")
plt.close(fig)

# ===================================================================== FIG 3
fig, ax = canvas(19.5, 9.9, 15)
ax.text(0.2, 9.6, "Inside the layers", fontsize=15, fontweight="bold", color=INK, va="center")


def column(cx, title, color, rows, bottom_label, top_label, note):
    w = 3.9
    x = cx - w / 2
    ax.text(cx, 9.0, title, ha="center", fontsize=12, fontweight="bold", color=color)
    ax.text(cx, 8.65, note, ha="center", fontsize=8.8, color=MUTED)
    ax.text(cx, 0.35, bottom_label, ha="center", fontsize=9, color=INK)
    arrow(ax, (cx, 0.65), (cx, rows[0][1]))
    prev_top = None
    for i, (label, y, h, kind, sub) in enumerate(rows):
        if kind == "plus":
            plus(ax, cx, y)
            prev_top = y + 0.17
            continue
        box(ax, x, y, w, h, label, kind, fs=9.6, bold=kind not in ("norm",))
        if sub:
            ax.text(x + w + 0.15, y + h / 2, sub, va="center", fontsize=8.2, color=MUTED)
        if prev_top is not None:
            arrow(ax, (cx, prev_top), (cx, y))
        prev_top = y + h
    arrow(ax, (cx, prev_top), (cx, 7.95))
    ax.text(cx, 8.08, top_label, ha="center", fontsize=9, color=INK)
    return x, w


# conv stem
column(2.6, "Front end", C["conv"][0], [
    ("Conv1D  k=3, stride 1", 1.3, 0.7, "conv", "80 → 768"),
    ("GELU", 2.35, 0.5, "norm", ""),
    ("Conv1D  k=3, stride 2", 3.2, 0.7, "conv", "halves time"),
    ("GELU", 4.25, 0.5, "norm", ""),
    ("+ sinusoidal position", 5.1, 0.6, "norm", ""),
], "log-Mel  80 × 3000", "1500 × 768  →  encoder", "turns 10 ms frames into 20 ms vectors")


def residual(xl, y_from, y_to):
    ax.add_patch(FancyArrowPatch((xl, y_from), (xl, y_to), arrowstyle="-", color="#9CA3AF", lw=1.2,
                                 connectionstyle="bar,fraction=0", zorder=1))


# encoder block
cx = 9.0
column(cx, "Encoder block  (× 12)", C["enc"][0], [
    ("LayerNorm", 1.3, 0.5, "norm", ""),
    ("Multi-head self-attention", 2.2, 0.8, "attn", "12 heads × 64 dims;\neach frame looks at\nall 1500 frames"),
    ("plus", 3.45, 0, "plus", ""),
    ("LayerNorm", 4.05, 0.5, "norm", ""),
    ("MLP  768 → 3072 → 768", 4.95, 0.8, "mlp", "GELU in the middle;\neach frame on its own"),
    ("plus", 6.2, 0, "plus", ""),
], "1500 × 768", "1500 × 768  (same shape)", "same shape in and out")
for (y_from, y_to) in [(0.95, 3.45), (3.62, 6.2)]:
    xl = cx - 2.35
    ax.plot([cx, xl, xl, cx - 0.17], [y_from, y_from, y_to, y_to], color="#9CA3AF", lw=1.2, zorder=1)
ax.text(cx - 2.5, 2.2, "residual", rotation=90, fontsize=8, color=MUTED, va="center")

# decoder block
cx = 16.3
column(cx, "Decoder block  (× 12)", C["dec"][0], [
    ("LayerNorm", 1.1, 0.42, "norm", ""),
    ("Masked self-attention", 1.85, 0.7, "attn", "looks only at\nearlier tokens"),
    ("plus", 2.88, 0, "plus", ""),
    ("LayerNorm", 3.38, 0.42, "norm", ""),
    ("Cross-attention", 4.1, 0.7, "xattn", "queries: text\nkeys, values: audio"),
    ("plus", 5.13, 0, "plus", ""),
    ("LayerNorm", 5.63, 0.42, "norm", ""),
    ("MLP  768 → 3072 → 768", 6.35, 0.7, "mlp", ""),
    ("plus", 7.38, 0, "plus", ""),
], "tokens so far  (n × 768)", "n × 768  →  next block", "one row per token written so far")
for (y_from, y_to) in [(0.85, 2.88), (3.05, 5.13), (5.3, 7.38)]:
    xl = cx - 2.35
    ax.plot([cx, xl, xl, cx - 0.17], [y_from, y_from, y_to, y_to], color="#9CA3AF", lw=1.2, zorder=1)
box(ax, cx - 4.35, 4.15, 1.55, 0.6, "encoder output\n1500 × 768", "xattn", fs=8.3, r=0.1, lw=1.1)
arrow(ax, (cx - 2.8, 4.45), (cx - 1.95, 4.45), color=C["xattn"][0], lw=1.6)
fig.savefig(OUT / "fig3_layers.png")
plt.close(fig)

# ===================================================================== FIG 4  (real layer outputs)
words = [(" And", 0.0), (" so", 0.52), (" my", 0.86), (" fellow", 1.2), (" Americans", 1.52), (" ask", 3.22),
         (" not", 3.70), (" what", 4.22), (" your", 5.54), (" country", 5.78), (" can", 6.28), (" do", 6.62),
         (" for", 6.86), (" you", 7.08), (" ask", 8.08), (" what", 8.48), (" you", 8.76), (" can", 9.08),
         (" do", 9.36), (" for", 9.58), (" your", 9.78), (" country", 9.94)]
show = [0, 4, 8, 12]
fig, axs = plt.subplots(1, 4, figsize=(15, 4.3), gridspec_kw={"wspace": 0.12})
for a, L in zip(axs, show):
    h = enc.hidden_states[L][0, :n_enc].numpy()
    h = h - h.mean(axis=0)
    h = h / np.linalg.norm(h, axis=1, keepdims=True)
    sim = h @ h.T
    im = a.imshow(sim, cmap="viridis", vmin=-0.2, vmax=1, extent=[0, dur, dur, 0])
    a.set_title(f"layer {L}", loc="center")
    a.set_xlabel("time (s)")
    if L == 0:
        a.set_ylabel("time (s)")
    else:
        a.set_yticklabels([])
cb = fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01); cb.set_label("cosine similarity")
fig.suptitle("Real encoder outputs for the sample recording: how similar is every 20 ms frame to every other frame?",
             x=0.12, ha="left", fontsize=12, fontweight="semibold", y=1.02)
fig.savefig(OUT / "fig4_layer_similarity.png")
plt.close(fig)

# ===================================================================== FIG 5  (cross-attention alignment)
heads = model.generation_config.alignment_heads
att = torch.stack([full.cross_attentions[l][0, h] for l, h in heads])  # (n_heads, tokens, 1500)
att = att[:, prompt_len:-1, :n_enc]                                      # text tokens only
att = (att - att.mean(-2, keepdim=True)) / att.std(-2, keepdim=True)   # as in openai/whisper timing.py
from scipy.ndimage import median_filter
att = median_filter(att.numpy(), size=(1, 1, 7)).mean(0)
labels = [tok.decode([i]) for i in seq[prompt_len:-1].tolist()]
fig, a = plt.subplots(figsize=(12, 6.2))
a.imshow(att, aspect="auto", cmap="Purples", extent=[0, dur, len(labels) - 0.5, -0.5], vmin=0)
a.set_yticks(range(len(labels))); a.set_yticklabels([s.strip() or "␣" for s in labels], fontsize=8.5)
a.set_xlabel("time in the recording (s)")
a.set_title("Cross-attention: where in the audio the decoder “listens” while writing each token",
            loc="left", fontsize=12)
a.text(0.0, -0.14, "Average of whisper-small's 10 alignment heads. This is how word-level timestamps are computed.",
       transform=a.transAxes, fontsize=8.5, color=MUTED)
fig.savefig(OUT / "fig5_cross_attention.png")
plt.close(fig)

# ===================================================================== FIG 6  (sizes)
sizes = [("tiny", 39, 4, 4), ("base", 74, 6, 6), ("small", 244, 12, 12), ("medium", 769, 24, 24),
         ("large-v3-turbo", 809, 32, 4), ("large-v3", 1550, 32, 32)]
fig, a = plt.subplots(figsize=(9, 3.6))
y = np.arange(len(sizes))[::-1]
cols = [C["enc"][0] if s[0] == "small" else "#93C5FD" for s in sizes]
a.barh(y, [s[1] for s in sizes], color=cols, height=0.62)
for yi, (n, p, e, d) in zip(y, sizes):
    a.text(p + 25, yi, f"{p:,} M   ·   {e} enc / {d} dec layers", va="center", fontsize=9, color=INK)
a.set_yticks(y); a.set_yticklabels([s[0] for s in sizes]); a.set_xlim(0, 2300)
a.set_xlabel("parameters (millions)")
a.set_title("Whisper model sizes (whisper-small is used in this guide)", loc="left")
a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
fig.savefig(OUT / "fig6_sizes.png")
plt.close(fig)

# ===================================================================== FIG 7  (self-attention, real)
with torch.no_grad():
    enc_att = model.model.encoder(feats, output_attentions=True).attentions
words_t = [("And", 0.0, 0.52), ("so", 0.52, 0.86), ("my", 0.86, 1.2), ("fellow", 1.2, 1.52), ("Americans", 1.52, 3.22),
           ("ask", 3.22, 3.7), ("not", 3.7, 4.22), ("what", 4.22, 5.54), ("your", 5.54, 5.78), ("country", 5.78, 6.28),
           ("can", 6.28, 6.62), ("do", 6.62, 6.86), ("for", 6.86, 7.08), ("you", 7.08, 8.08), ("ask", 8.08, 8.48),
           ("what", 8.48, 8.76), ("you", 8.76, 9.08), ("can", 9.08, 9.36), ("do", 9.36, 9.58), ("for", 9.58, 9.78),
           ("your", 9.78, 9.94), ("country", 9.94, 10.98)]
qt = 10.2
qf = int(qt / 0.02)
fig, axs = plt.subplots(3, 1, figsize=(13, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.1, 1, 1], "hspace": 0.45})
a = axs[0]
a.plot(t, audio, lw=0.35, color="#9CA3AF")
for i, (w, s0, s1) in enumerate(words_t):
    a.text((s0 + s1) / 2, 0.95 if i % 2 == 0 else 0.78, w, ha="center", fontsize=7.8, color=INK, transform=a.get_xaxis_transform())
a.axvline(qt, color=C["out"][0], lw=1.5)
a.text(qt + 0.08, 0.1, "query frame\n(in the 2nd \u201ccountry\u201d)", color=C["out"][0], fontsize=8.5, transform=a.get_xaxis_transform())
a.set_yticks([]); a.spines["left"].set_visible(False)
a.set_title("Self-attention: one 20 ms frame decides which other frames to take information from", loc="left", pad=22)
for a, (L, h, label, col) in zip(axs[1:], [(0, 0, "layer 1, head 0: looks only at its close neighbours (local sound)", C["conv"][0]),
                                          (10, 1, "layer 11, head 1: looks back at the FIRST \u201ccountry\u201d (same word, 4 s earlier)", C["enc"][0])]):
    w = enc_att[L][0, h, qf, :n_enc].numpy()
    a.fill_between(np.arange(n_enc) * 0.02, w, color=col, alpha=0.85, lw=0, step="mid")
    a.axvline(qt, color=C["out"][0], lw=1.2, ls=":")
    a.axvspan(5.78, 6.28, color="#FEF3C7", zorder=0)
    a.text(6.03, 0.92, "1st \u201ccountry\u201d", ha="center", fontsize=8, color="#92400E", transform=a.get_xaxis_transform())
    a.set_ylabel("attention\nweight", fontsize=8.5)
    a.set_title(label, loc="left", fontsize=10, color=col)
axs[-1].set_xlabel("time in the recording (s)"); axs[-1].set_xlim(0, dur)
fig.savefig(OUT / "fig7_self_attention.png")
plt.close(fig)

# ===================================================================== FIG 8  (decoding, real)
ids = list(prompt)
steps = []
with torch.no_grad():
    for _ in range(6):
        lg = model(encoder_outputs=enc, decoder_input_ids=torch.tensor([ids])).logits[0, -1]
        pr = torch.softmax(lg, -1)
        top = torch.topk(pr, 3)
        steps.append((tok.decode(ids[prompt_len:]).strip(), [(tok.decode([int(i)]).strip() or "\u2423", float(v)) for v, i in zip(top.values, top.indices)]))
        ids.append(int(top.indices[0]))
fig, axs = plt.subplots(len(steps), 1, figsize=(11, 7.2), gridspec_kw={"hspace": 0.9})
for k, (a, (so_far, top3)) in enumerate(zip(axs, steps)):
    names = [n for n, _ in top3][::-1]
    vals = [v for _, v in top3][::-1]
    cols = ["#D1D5DB", "#D1D5DB", C["dec"][0]]
    a.barh(range(3), vals, color=cols, height=0.7)
    a.set_yticks(range(3)); a.set_yticklabels(names, fontsize=9)
    for y, v in enumerate(vals):
        a.text(v + 0.01, y, f"{v:.0%}", va="center", fontsize=8.5)
    a.set_xlim(0, 1.12); a.set_xticks([]); a.spines["bottom"].set_visible(False); a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)
    a.set_title(f"step {k + 1}   written so far: \u201c{so_far or '(nothing yet)'}\u201d   \u2192 top 3 next tokens", loc="left",
                fontsize=9.5, fontweight="normal")
fig.suptitle("The decoder writes one token at a time (real probabilities from whisper-small)", x=0.125, ha="left",
             fontsize=12, fontweight="semibold", y=0.99)
fig.savefig(OUT / "fig8_decoding.png")
plt.close(fig)

# ===================================================================== FIG 9  (Spyder layout, schematic)
fig, ax = canvas(16, 9.6, 13)
ax.add_patch(FancyBboxPatch((0.2, 0.2), 15.6, 9.0, boxstyle="round,pad=0,rounding_size=0.2", fc="#F9FAFB", ec="#9CA3AF", lw=1.5))
ax.add_patch(Rectangle((0.2, 8.5), 15.6, 0.7, fc="#E5E7EB", ec="#9CA3AF", lw=1))
ax.text(0.5, 8.85, "Spyder", fontsize=11, fontweight="bold", va="center")
ax.text(2.0, 8.85, "File   Edit   Search   Source   Run   Debug   Consoles   Projects   Tools   View   Help", fontsize=9, va="center", color="#374151")
# toolbar
ax.add_patch(Rectangle((0.2, 7.85), 15.6, 0.65, fc="#F3F4F6", ec="#D1D5DB", lw=1))
for i, (lbl, kind) in enumerate([("Open", "norm"), ("Save", "norm"), ("Run file  F5", "input"), ("Run cell  Ctrl+Enter", "input"),
                                  ("Run cell, go next  Shift+Enter", "input")]):
    xs = [0.45, 1.6, 2.75, 4.75, 7.6][i]; ws = [1.0, 1.0, 1.85, 2.7, 3.7][i]
    box(ax, xs, 7.95, ws, 0.45, lbl, kind, fs=8.3, r=0.08, lw=1)
ax.add_patch(Rectangle((11.6, 7.95), 4.0, 0.45, fc="white", ec="#9CA3AF", lw=1))
ax.text(11.7, 8.17, "working folder:  ...\\whisper-speech-to-text", fontsize=8, va="center", color="#374151")
# editor
ax.add_patch(Rectangle((0.4, 0.4), 8.6, 7.25, fc="white", ec="#9CA3AF", lw=1.2))
ax.add_patch(Rectangle((0.4, 7.25), 8.6, 0.4, fc="#E5E7EB", ec="#9CA3AF", lw=1))
ax.text(0.6, 7.45, "00_handson_spyder.py", fontsize=8.5, va="center")
code = ["# %% CELL 3 - Load the audio as numbers", "import librosa", "",
        "audio, sr = librosa.load(AUDIO_FILE, sr=16000, mono=True)", "print(len(audio), 'samples')", "",
        "# %% CELL 4 - Load Whisper", "import torch", "from transformers import ..."]
for i, line in enumerate(code):
    y = 6.85 - i * 0.42
    ax.text(0.95, y, f"{30 + i}", fontsize=7.5, color="#9CA3AF", ha="right", family="monospace", va="center")
    ax.text(1.15, y, line, fontsize=8.3, family="monospace", va="center", color="#15803D" if line.startswith("#") else INK)
ax.add_patch(Rectangle((0.42, 4.55), 8.56, 2.55, fc="#FEF08A", ec="none", alpha=0.35, zorder=2))
ax.text(4.7, 1.2, "EDITOR\nyour code; the highlighted block is the current cell", ha="center", fontsize=10,
        fontweight="semibold", color=C["enc"][0])
# variable explorer
ax.add_patch(Rectangle((9.2, 4.25), 6.4, 3.4, fc="white", ec="#9CA3AF", lw=1.2))
ax.add_patch(Rectangle((9.2, 7.25), 6.4, 0.4, fc="#E5E7EB", ec="#9CA3AF", lw=1))
ax.text(9.4, 7.45, "Variable Explorer", fontsize=8.5, va="center")
rows = [("Name", "Type", "Size"), ("audio", "Array of float32", "(176000,)"), ("sr", "int", "1"), ("features", "Tensor", "[1, 80, 3000]")]
for i, (n_, ty, sz) in enumerate(rows):
    y = 6.85 - i * 0.45
    w_ = "semibold" if i == 0 else "normal"
    ax.text(9.4, y, n_, fontsize=8.3, va="center", fontweight=w_)
    ax.text(10.9, y, ty, fontsize=8.3, va="center", fontweight=w_)
    ax.text(13.6, y, sz, fontsize=8.3, va="center", fontweight=w_)
ax.text(12.4, 4.6, "VARIABLE EXPLORER: what each cell created", ha="center", fontsize=9.5, fontweight="semibold", color=C["enc"][0])
# console
ax.add_patch(Rectangle((9.2, 0.4), 6.4, 3.65, fc="#111827", ec="#9CA3AF", lw=1.2))
ax.add_patch(Rectangle((9.2, 3.65), 6.4, 0.4, fc="#E5E7EB", ec="#9CA3AF", lw=1))
ax.text(9.4, 3.85, "IPython Console", fontsize=8.5, va="center")
for i, line in enumerate(["In [3]: runcell(3, ...)", "176000 samples at 16000 Hz = 11.00 seconds", "", "In [4]: _"]):
    ax.text(9.4, 3.3 - i * 0.4, line, fontsize=8.2, family="monospace", color="#E5E7EB", va="center")
ax.text(12.4, 0.8, "CONSOLE: printed results and errors;\nyou can also type commands here", ha="center", fontsize=9.5,
        fontweight="semibold", color="#93C5FD")
fig.savefig(OUT / "fig9_spyder_layout.png")
plt.close(fig)
print("figures saved in", OUT)
