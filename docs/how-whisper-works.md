# The Whisper course: from zero to your own speech-to-text

**Who this is for:** anyone who wants to understand and use OpenAI's Whisper, even with no background in machine learning or speech. You need a computer and some patience. Basic Python helps, but everything you type is shown and explained.

**How it works:** Part 1 explains *how Whisper works*, one idea at a time, as one continuous story that follows a single real recording through the whole model. Part 2 is *hands-on*: you install everything, open Spyder, and run the code cell by cell. It says exactly what to click, what to type, what each line does, and what you should see.

**Everything is real.** Every number, output and figure in this course comes from running the real `whisper-small` model on the same 11-second sample recording, which you'll download yourself in Part 2. You can reproduce all of it.

---

## Contents

**Part 1: Understanding Whisper**
- [Lesson 1. What problem does Whisper solve?](#lesson-1-what-problem-does-whisper-solve)
- [Lesson 2. Six ideas you need first](#lesson-2-six-ideas-you-need-first)
- [Lesson 3. The journey of one sentence through Whisper](#lesson-3-the-journey-of-one-sentence-through-whisper)
- [Lesson 4. Preparing the sound](#lesson-4-preparing-the-sound)
- [Lesson 5. The encoder front end](#lesson-5-the-encoder-front-end)
- [Lesson 6. The encoder blocks and self-attention](#lesson-6-the-encoder-blocks-and-self-attention)
- [Lesson 7. What the encoder layers learn](#lesson-7-what-the-encoder-layers-learn)
- [Lesson 8. The decoder: writing the text](#lesson-8-the-decoder-writing-the-text)
- [Lesson 9. Model sizes and how to choose](#lesson-9-model-sizes-and-how-to-choose)

**Part 2: Using Whisper, hands-on**
- [Lesson 10. Set up your computer](#lesson-10-set-up-your-computer)
- [Lesson 11. A tour of Spyder](#lesson-11-a-tour-of-spyder)
- [Lesson 12. Run the course notebook, cell by cell](#lesson-12-run-the-course-notebook-cell-by-cell)
- [Lesson 13. The ready-made scripts](#lesson-13-the-ready-made-scripts)
- [Lesson 14. Your own recordings and all the options](#lesson-14-your-own-recordings-and-all-the-options)
- [Lesson 15. What else you can do with the layer outputs](#lesson-15-what-else-you-can-do-with-the-layer-outputs)
- [Lesson 16. Problems and fixes, and a glossary](#lesson-16-problems-and-fixes-and-a-glossary)

---

# Part 1: Understanding Whisper

## Lesson 1. What problem does Whisper solve?

When someone speaks, the microphone records changes in air pressure. To a computer, that's just a long list of numbers. **Speech recognition** (also called *automatic speech recognition*, ASR, or *speech-to-text*) is the job of turning that list of numbers into the words that were said.

This is hard for three reasons. First, the same word never sounds the same twice: voices, accents, speed, microphones and background noise all change the numbers. Second, sounds blend into each other, with no clean gaps between words. Third, many words sound alike ("their", "there", "they're"), so you need to know the language to pick the right one.

**Whisper** is a model that does this job very well. It was built by **OpenAI**, the company behind ChatGPT, and released for free in **September 2022** with a research paper called *Robust Speech Recognition via Large-Scale Weak Supervision* (Radford et al.).

What made Whisper different was **how much it learned from**: about **680,000 hours** of audio collected from the internet, each paired with its transcript. That's about 77 years of non-stop listening, in about 100 languages. The transcripts weren't checked by hand (that's what "weak supervision" means), but there were so many of them that Whisper learned to handle accents, noise and different microphones without special training. Later versions (large-v3, 2023) were trained on even more.

From all that data, Whisper learned to do four things:
1. **Transcribe**: write down speech in the same language.
2. **Translate**: write speech from other languages in English.
3. **Identify the language** being spoken.
4. **Give timestamps**: when each sentence, or even each word, was said.

Whisper is **open source under the MIT license**. The code and the trained model are free to download, use, change and build products with. You can get it from [github.com/openai/whisper](https://github.com/openai/whisper), or from Hugging Face ([huggingface.co/openai](https://huggingface.co/openai)), which is the version this course uses because it works smoothly with Python's most popular machine learning tools.

---

## Lesson 2. Six ideas you need first

Before we open up Whisper, here are six ideas that everything else builds on. Each one is short.

### Idea 1: Sound is a list of numbers

A microphone measures air pressure many times per second. Each measurement is called a **sample**, and the number of samples per second is the **sample rate**, measured in hertz (Hz). Whisper uses **16,000 Hz**: 16,000 numbers for every second of sound. So our 11-second sample recording becomes a list of **176,000 numbers** (11 × 16,000). In Python, a list of numbers like this is stored as an **array**.

### Idea 2: A spectrogram is a picture of sound

Looking at raw samples doesn't tell you much. What matters for speech is **which pitches (frequencies) are present and how strong they are** at each moment. The vowel in "see" has different strong frequencies than the vowel in "saw". A **spectrogram** shows this as an image: time goes left to right, frequency goes bottom to top, and brightness shows how much energy is at that frequency at that moment. Whisper never "hears" raw sound. It only ever sees this picture.

### Idea 3: A neural network is a chain of layers with learned numbers

A **neural network** takes numbers in, transforms them step by step, and puts numbers out. Each step is a **layer**. Each layer does simple math (mostly multiplications and additions) using numbers it learned during training. These learned numbers are called **parameters** or **weights**. Whisper-small has about **242 million** of them. Training means adjusting all those numbers, over millions of examples, until the output text matches the real transcripts.

### Idea 4: Information travels as vectors

Inside the network, every moment of sound is represented by a **vector**: a list of numbers, 768 of them in whisper-small. You can think of a vector as a very detailed description, a bit like describing a color with three numbers (red, green, blue), except with 768 "ingredients" that the model invented for itself. Two moments that sound alike get similar vectors. We measure "how alike" with **cosine similarity**, which is 1 for identical directions, 0 for unrelated, and negative for opposite.

### Idea 5: Text is made of tokens

Whisper doesn't write letter by letter or word by word. It writes **tokens**: common pieces of text. A token can be a whole word with its leading space (" country"), a part of a longer word, or a punctuation mark (","). Whisper knows **51,865 tokens**, and each one has an ID number. For example, in our sample, " country" is token **1941** and "," is token **11**. There are also **special tokens** that work as instructions, like `<|en|>` for English or `<|endoftext|>` for "I'm done".

### Idea 6: The model gives probabilities, and softmax makes them

To pick the next token, the network gives every one of the 51,865 tokens a **score**. Scores can be any number, so a function called **softmax** turns them into **probabilities** that are between 0 and 1 and add up to 1. Here's a tiny worked example with three candidates:

| candidate | score | e^score | probability = e^score ÷ total |
|---|---|---|---|
| " my" | 2.0 | 7.39 | 7.39 ÷ 11.21 = **0.66** |
| "," | 1.0 | 2.72 | 2.72 ÷ 11.21 = **0.24** |
| " My" | 0.1 | 1.11 | 1.11 ÷ 11.21 = **0.10** |
| | | total 11.21 | sum = 1.00 |

The highest score always gets the highest probability. Softmax is also used inside the model, in **attention** (Lesson 6), to decide how much to "listen" to each moment.

---

## Lesson 3. The journey of one sentence through Whisper

Now let's follow our sample recording, a famous 11-second line from a 1961 speech, through the whole model. The figure below is the map for the rest of Part 1. Every later lesson zooms into one part of it.

![Whisper architecture](figures/fig1_overview.png)

Whisper is an **encoder–decoder Transformer**. "Transformer" is the type of neural network (the same family as ChatGPT). "Encoder–decoder" means it has two halves with different jobs, like a person who first **listens** and then **writes down** what they heard.

Here is the whole journey in seven steps. Each step has its own lesson.

1. **Audio (green, top left).** The file is loaded as 176,000 numbers at 16 kHz. *(Lesson 4)*
2. **Spectrogram (green, bottom left).** The numbers become a picture of 80 frequency bands × 3000 time steps, which covers 30 seconds. *(Lesson 4)*
3. **Front end (teal).** Two convolution layers scan the picture for small local patterns and halve the number of time steps to 1500. Each step now covers 20 ms. *(Lesson 5)*
4. **Encoder blocks (blue, × 12).** Twelve blocks with the same structure, each with its own learned numbers, refine the description of the sound. Each block lets every moment "look at" every other moment (self-attention) and then "think" about what it found (MLP). *(Lessons 6 and 7)*
5. **Encoder output.** 1500 vectors of 768 numbers each: a rich description of the whole recording, ready for the writer.
6. **Decoder blocks (orange, × 12).** The decoder writes the text one token at a time. At each step, it reads what it has written so far, **listens to the encoder output through cross-attention** (purple arrow), and thinks again. *(Lesson 8)*
7. **Output (red).** A probability for each of the 51,865 tokens. The most likely one is written, appended to the input, and the decoder runs again, until it writes `<|endoftext|>`. *(Lesson 8)*

For our sample, the result is:

> And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.

---

## Lesson 4. Preparing the sound

Before the neural network does anything, the sound is turned into the exact input format Whisper was trained on. In code, one line does all of it (`processor(audio, ...)`). But knowing what happens inside will help you understand errors and choose settings. The four panels below show the real steps on our sample.

![Input preparation](figures/fig2_input.png)

**Panel a: load and resample.** Recordings come in many formats. Phones often record at 44,100 or 48,000 Hz, sometimes in stereo (2 channels). Whisper was trained **only** on 16,000 Hz, single-channel (mono) audio, so the first step converts everything to that. We use the `librosa` library: `librosa.load(file, sr=16000, mono=True)`. Our sample becomes 176,000 numbers between about −0.75 and +0.78.

**Panel b: make it exactly 30 seconds.** Whisper always works on a **30-second window**. Shorter audio is **padded** with zeros (silence) at the end. Our 11 seconds become 30 seconds, which is 480,000 numbers, and the last 19 seconds are silence (gray area). Longer audio is cut into 30-second **chunks**, and each chunk is processed separately. The Hugging Face `pipeline` does that for you with the option `chunk_length_s=30`.

**Panel c: split into frequencies with Mel filters.** The sound is cut into short overlapping slices: each slice is **25 ms** long, and a new slice starts every **10 ms**. 30 seconds ÷ 10 ms = **3000 slices** (called *frames*). For each frame, a mathematical tool called the *Fourier transform* measures how much energy there is at each frequency. Those frequencies are then grouped into **80 bands** with the 80 triangle-shaped **Mel filters** you see in the panel. Notice that the triangles are narrow at low frequencies and wide at high frequencies. That copies human hearing: we tell low pitches apart very finely, high pitches only roughly. (The large-v3 model uses 128 bands instead of 80.)

**Panel d: take the logarithm and scale.** Human hearing works on a logarithmic scale, which is why we measure loudness in decibels. So the energy in each band is converted with a **log**, then clipped and scaled so that the values fall roughly between −1 and +1.5. Neural networks learn best with small, balanced numbers. The result is a grid of **80 × 3000** numbers: the **log-Mel spectrogram**. In our sample, the speech fills the first 1100 frames (11 s), and the rest is the black padding.

You can see speech structure in panel d: bright vertical stripes are syllables, the dark gaps are pauses, and the bright horizontal ridges inside syllables are the vowel's **formants**, the resonances of the mouth that tell vowels apart.

In code, this is what it looks like (you'll run it in Lesson 12):
```python
features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
print(features.shape)     # torch.Size([1, 80, 3000])
```
The shape `[1, 80, 3000]` means: **1** recording, **80** Mel bands, **3000** frames. The "1" is there because models can process several recordings at once (a *batch*).

---

## Lesson 5. The encoder front end

Now the neural network starts. The figure below shows the inside of each part. The left column is the **front end**, the first layers that the spectrogram meets.

![Inside the layers](figures/fig3_layers.png)

**What a convolution does.** A *convolution layer* slides a small window along time and, at each position, multiplies what it sees by learned numbers and adds them up. Whisper's window is **3 frames wide** (30 ms). One convolution "filter" might respond strongly to a sudden burst of noise (like the start of "t" or "k"), another to a steady tone (a vowel), another to hiss (an "s"). Whisper-small has 768 such filters in each convolution layer, so every frame gets 768 numbers that describe its local pattern.

**Layer by layer (whisper-small):**

| # | Layer | What goes in | What it does | What comes out |
|---|---|---|---|---|
| 1 | **Conv1D**, kernel 3, stride 1 | 80 bands × 3000 frames | 768 learned filters, each 80 × 3 numbers, scan every frame and its two neighbours | 768 × 3000 |
| 2 | **GELU** | 768 × 3000 | a smooth "switch": lets positive values pass, squashes negative ones toward 0 | 768 × 3000 |
| 3 | **Conv1D**, kernel 3, **stride 2** | 768 × 3000 | the same idea, but it only computes every *second* position, so time is halved | 768 × 1500 |
| 4 | **GELU** | 768 × 1500 | same switch | 768 × 1500 |
| 5 | **+ sinusoidal position** | 1500 × 768 | adds a fixed pattern of sine waves, different for each position | 1500 × 768 |

Why halve the time? Fewer steps make the rest of the network faster. 20 ms per step is still fine enough for speech sounds, which last 50 to 200 ms.

Why add position? The attention layers that come next treat their input like a **set**, so they don't know which frame came first. Adding a unique wave pattern to each of the 1500 positions acts like a time stamp written into the numbers themselves.

After the front end, our 11-second sample is a table of **1500 rows × 768 numbers**, and the first 550 rows (11 s ÷ 20 ms) contain speech. In Lesson 7 and Lesson 12, this is called **"layer 0"**.

---

## Lesson 6. The encoder blocks and self-attention

The middle column of the figure above shows one **encoder block**. Whisper-small stacks **12** of them. They all have the same structure but **different learned numbers**, so each block learns to do something different. Every block takes 1500 × 768 numbers in and gives 1500 × 768 numbers out, the same shape, but the description gets richer and more abstract each time.

A block has two main parts, each wrapped in the same two helpers.

### Helper 1: LayerNorm

Before each main part, **LayerNorm** (layer normalization) rescales every vector so its numbers have an average of 0 and a standard spread. Without it, numbers can grow or shrink a lot after passing through many layers, and the network becomes unstable. Think of it as resetting the volume before each step.

### Main part 1: Multi-head self-attention ("look around")

This is the heart of the Transformer. **Self-attention lets every moment of the recording collect information from any other moment.** Here's how it works for one frame, in four steps:

1. From its vector, each frame makes three new vectors with learned multiplications:
   - a **query** (Q): "what am I looking for?"
   - a **key** (K): "what do I contain?"
   - a **value** (V): "what information will I give if someone picks me?"
2. The frame compares its **query** with the **key** of every one of the 1500 frames (a multiplication called a *dot product*). A high score means "this frame has what I'm looking for".
3. **Softmax** turns the 1500 scores into **attention weights** that add up to 1 (Idea 6).
4. The frame's new vector is the **weighted average of all the values**. Frames with high weights contribute the most.

**"Multi-head"** means this is done **12 times in parallel** in each block, with 12 different sets of learned Q, K, V multiplications (each using 64 of the 768 numbers). Each **head** can specialize: one may look at immediate neighbours, another at the same sound elsewhere, another at the start of the word. The 12 results are joined together and mixed back to 768 numbers.

Here is **real self-attention** from our sample. We take one 20 ms frame inside the second "country" (red line, at 10.2 s) and plot how much attention it pays to every other moment, for two different heads:

![Self-attention example](figures/fig7_self_attention.png)

- **Layer 1, head 0** puts almost all its attention (nearly 100%) on the frame itself and its immediate neighbours. That's a **local** head: it refines the description of the sound right here.
- **Layer 11, head 1** sends **46%** of its attention, on average over the frames of the second "country", to the **first "country"**, 4 seconds earlier (yellow band). That's 0.5 seconds out of 11, so by chance it would get only about 5%. Deep in the encoder, the model has learned to connect **the same word said twice**.

### Helper 2: the residual connection (⊕)

After the attention, its output is **added to its input** (the ⊕ circle and the gray line that goes around). So the layer only has to learn a *change* to the description, not rebuild it from scratch, and nothing useful gets lost. This is what makes it possible to stack many layers.

### Main part 2: the MLP ("think about it")

Next comes LayerNorm again, then a small two-layer network called an **MLP** (multi-layer perceptron). It's applied to **each frame on its own**, without looking at others:
- first it expands each frame's 768 numbers to **3072** (a learned multiplication),
- then applies GELU,
- then compresses back to **768**.

Attention *gathers* information from other moments, and the MLP *processes* it. Researchers think much of a Transformer's stored knowledge lives in these MLP weights. Then there's another ⊕ residual connection.

That's one block. The output goes into the next block, 12 times. After the last one, a final LayerNorm gives the **encoder output**: 1500 × 768.

---

## Lesson 7. What the encoder layers learn

You can read the output of **every** layer, not just the last one. In whisper-small there are **13** of them: **layer 0** is the output of the front end (Lesson 5), and **layers 1 to 12** are the outputs of the 12 blocks. Each is a table of 1500 rows (20 ms each) × 768 numbers.

What does each layer "know"? One way to see it is to compare every moment of the recording with every other moment, at each layer. Each square below is a 550 × 550 grid (the speech part of our sample). The color at row *i*, column *j* is the cosine similarity between frame *i* and frame *j*. Bright means the layer describes them as alike.

![Layer similarity](figures/fig4_layer_similarity.png)

How to read it:
- The **bright diagonal** is each frame compared with itself, always 1.
- **Layer 0** shows big square **blocks**: it mostly tells speech from pauses and loud from quiet. That's raw **acoustics**.
- **Layer 4** shows finer **short-range** structure: it describes individual sounds, but mostly in their local context.
- **Layer 8** shows bright spots **away from the diagonal**: two moments far apart in time now look alike because they contain **the same speech sounds or words**. We measured this directly. The two times "country" is said have a similarity of **0.38 at layer 8**, compared with **−0.15 at layer 0**. The repeated phrase "can do for" scores **0.26**, while a different phrase scores only **0.05**.
- **Layer 12** is more abstract and is prepared for the decoder. It mixes in context and position in the sentence, so the two "country"s are less alike again (−0.15).

**Rule of thumb:**

| Layers (whisper-small) | Mostly carry | Good for |
|---|---|---|
| 0–3 | acoustics: loudness, pitch, spectral shape | detecting silence, noise, speaker voice qualities |
| 4–7 | local speech sounds in context | phonetic detail |
| 8–11 | speech sounds and word identity | measuring vowels and words, comparing pronunciations |
| 12 | what the decoder needs | transcription; general-purpose features |

This is why my research ([whisper-speech-adaptation](https://github.com/moparsa92/whisper-speech-adaptation)) found that layers 8–11 are best for measuring small changes in how people pronounce vowels.

---

## Lesson 8. The decoder: writing the text

The decoder is the **writer**. It produces the transcript **one token at a time**, from left to right, like the autocomplete on your phone, except it's guided by the sound.

### Step 1: the starting instructions (special tokens)

The decoder never starts from nothing. It's given a short **prompt** of special tokens that tell it what to do. Here is the real prompt for our sample, with token IDs:

| ID | Token | Meaning |
|---|---|---|
| 50258 | `<\|startoftranscript\|>` | "a transcript begins here" |
| 50259 | `<\|en\|>` | the language is English (if you don't give it, Whisper predicts this token itself: that's language detection) |
| 50359 | `<\|transcribe\|>` | the task: write in the same language (`<\|translate\|>` would mean translate to English) |
| 50363 | `<\|notimestamps\|>` | don't write timestamp tokens (leave it out to get timestamps) |

When you write `language="english", task="transcribe"` in code (Lesson 12), all you're doing is choosing these tokens.

### Step 2: tokens become vectors

Each token ID is looked up in a learned table (the **token embedding**, 51,865 rows × 768 numbers), and a learned **position** vector is added (up to 448 positions). Now the decoder has one 768-number vector per token written so far.

### Step 3: twelve decoder blocks

Look at the right column of the "Inside the layers" figure (Lesson 5). Each decoder block has **three** parts (the encoder had two), each with LayerNorm before it and a ⊕ residual connection after it:

1. **Masked self-attention.** The same mechanism as in Lesson 6, but each token may only look at **earlier** tokens, never later ones (the later ones are "masked"). That's natural: when writing word 5, words 6 and 7 don't exist yet. This part handles **language**: grammar, spelling, which word makes sense next.
2. **Cross-attention: the link between hearing and writing.** Here the **queries come from the text** and the **keys and values come from the encoder output** (the 1500 audio vectors). In plain words, each token asks: *"to write what comes next, which moments of the sound should I listen to?"* This is the only place where the decoder hears the audio.
3. **MLP**, the same as in the encoder.

You can **see cross-attention at work**. Each row below is one token the decoder wrote, and the dark band shows where in the 11-second recording it was listening (the average of whisper-small's 10 "alignment heads", the heads that line up best with time):

![Cross-attention](figures/fig5_cross_attention.png)

The **diagonal staircase** shows the decoder moving through the recording as it writes, word after word. Whisper uses exactly this pattern to calculate **word-level timestamps** (Lesson 12, cell 7).

### Step 4: choosing the next token

After the 12th block, a final layer turns the last token's vector into **51,865 scores**, one per token, and softmax turns them into probabilities. Here are the **real** top-3 candidates for the first six steps of our sample:

![Decoding steps](figures/fig8_decoding.png)

Look at **step 3**. After "And so", the model hesitates between " my" (**53%**) and "," (**46%**). Both make sense in English: "And so my…" or "And so, …". The sound decides, but only barely. Steps 2 and 4 are almost certain (99–100%), because once you've heard "And" and "so my", the next word is clear.

There are two ways to pick:
- **Greedy decoding** (the default): always take the most likely token. Fast.
- **Beam search** (`num_beams=5`): keep the 5 best *partial sentences* at every step and choose the best *complete* sentence at the end. It's slower, and it sometimes fixes mistakes where the best first choice leads to a bad sentence.

### Step 5: repeat until done

The chosen token is added to the input, and the whole decoder runs again to choose the next one. This loop continues until the model writes `<|endoftext|>` (token 50257), or until it reaches the limit of 448 tokens. For our sample, that's 25 text tokens plus the end token.

Finally, the token IDs are turned back into text (**decoding**). Special tokens are removed, and the pieces are joined: *"And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country."*

---

## Lesson 9. Model sizes and how to choose

Whisper comes in several sizes. They all work the same way. The bigger ones simply have more and wider layers.

![Whisper model sizes](figures/fig6_sizes.png)

| Size | Parameters | Layers (enc / dec) | Vector width | Heads | Approx. download | Use it when |
|---|---|---|---|---|---|---|
| tiny | 39 M | 4 / 4 | 384 | 6 | 150 MB | quick tests, very weak computers |
| base | 74 M | 6 / 6 | 512 | 8 | 290 MB | quick tests on a laptop |
| **small** | **244 M** | **12 / 12** | **768** | **12** | **970 MB** | **the best balance on a normal computer** |
| medium | 769 M | 24 / 24 | 1024 | 16 | 3 GB | higher accuracy, ideally with a GPU |
| large-v3 | 1,550 M | 32 / 32 | 1280 | 20 | 3 GB | best accuracy, needs a GPU |
| large-v3-turbo | 809 M | 32 / 4 | 1280 | 20 | 1.6 GB | nearly large-v3 accuracy, much faster |

Names ending in **`.en`** (`tiny.en`, `base.en`, `small.en`, `medium.en`) are English-only versions, a little more accurate for English.

**How to choose:** start with `small`. If it's too slow, use `base`. If it makes too many mistakes and you have a GPU (or use Google Colab), use `large-v3-turbo`. In the code, you change only one line: `MODEL_NAME = "openai/whisper-small"`.

---

# Part 2: Using Whisper, hands-on

## Lesson 10. Set up your computer

You do this **once**. It takes about 15 minutes plus download time. The steps are for Windows. On a Mac they're the same, except you use the "Terminal" app instead of the "Anaconda Prompt".

### 10.1 Install Anaconda

Anaconda installs Python together with the tools scientists use, including **Spyder**, the program we'll write code in.

1. Go to [anaconda.com/download](https://www.anaconda.com/download) and download the installer for your system.
2. Run the installer and accept the defaults ("Just Me", default folder).
3. When it's finished, open the Windows **Start** menu, type **Anaconda Prompt**, and open it. A black window appears, with a line like:
   ```
   (base) C:\Users\yourname>
   ```
   `(base)` is the active **environment**, and `C:\Users\yourname` is the folder you're in.

### 10.2 Create a separate environment for Whisper

An **environment** is a separate box of Python packages, so Whisper's packages don't clash with other projects. In the Anaconda Prompt, type each line and press **Enter**, waiting for each one to finish:

```
conda create -n whisper python=3.11 -y
```
- `conda create` makes a new environment.
- `-n whisper` names it "whisper".
- `python=3.11` puts Python version 3.11 in it.
- `-y` answers "yes" to the confirmation question automatically.

```
conda activate whisper
```
This switches into the new environment. The start of the line now shows `(whisper)` instead of `(base)`. **You need to do this every time you open a new Anaconda Prompt.**

```
pip install torch transformers librosa soundfile matplotlib pandas jiwer tqdm spyder
```
`pip install` downloads and installs packages. This takes a few minutes. Here's what each one is for:

| Package | What it does in this course |
|---|---|
| `torch` (PyTorch) | the engine that runs neural networks |
| `transformers` | Hugging Face's library with Whisper in it |
| `librosa`, `soundfile` | load audio files and resample them |
| `matplotlib` | draw figures |
| `pandas` | tables and CSV files |
| `jiwer` | word error rate (accuracy) |
| `tqdm` | progress bars |
| `spyder` | the code editor, installed inside this environment |

To check that it worked, type:
```
python -c "import torch, transformers, librosa; print('all good', transformers.__version__)"
```
You should see `all good` followed by a version number. If you see `ModuleNotFoundError`, run the `pip install` line again.

### 10.3 Get the course files

1. On the GitHub page of this repository, click the green **Code** button, then **Download ZIP**.
2. Unzip it somewhere easy to find, for example `C:\Users\yourname\Documents\whisper-speech-to-text`.
3. In the Anaconda Prompt, go to that folder with `cd` ("change directory"):
   ```
   cd C:\Users\yourname\Documents\whisper-speech-to-text
   ```

### 10.4 Start Spyder

In the same Anaconda Prompt (with `(whisper)` showing), type:
```
spyder
```
Spyder opens after a few seconds. **Always start Spyder this way**, so it uses the `whisper` environment with all the packages.

---

## Lesson 11. A tour of Spyder

*(The picture below is a drawn sketch of Spyder's layout, not a screenshot. Your colors may differ, but the panes are in the same places.)*

![Spyder layout](figures/fig9_spyder_layout.png)

Spyder has three main areas:

- **Editor (left).** Your code file. Line numbers are on the left. Lines that start with `#` are **comments**: notes for humans that Python ignores.
- **Variable Explorer (top right).** Every variable your code has created, with its **name**, **type** (e.g. array, number, text) and **size**. Double-click a variable to look at the numbers inside. If you don't see it, use the menu **View → Panes → Variable Explorer**. In the same top-right area there's also a **Plots** tab, where figures appear.
- **IPython Console (bottom right).** Where results are **printed**, and where error messages appear. You can also type Python commands here directly and press Enter.

### Open the course file

Use **File → Open**, go to your `whisper-speech-to-text` folder, open the `examples` folder, and choose **`00_handson_spyder.py`**.

### Set the working folder

The code reads and writes files like `audio/jfk.flac` *relative to* the **working folder**. It must be the main `whisper-speech-to-text` folder. To set it, click in the **Console** and type (with your own path):
```python
cd C:\Users\yourname\Documents\whisper-speech-to-text
```
and press Enter. To check, type `pwd` ("print working directory") and press Enter. It should print that folder.

### How cells work

The course file is divided into **cells**. A cell starts with a line beginning with `# %%`. Spyder draws a line between cells and highlights the cell your cursor is in.

| To do this | Press | Or click |
|---|---|---|
| run the cell you're in | **Ctrl + Enter** | "Run cell" button |
| run the cell and jump to the next | **Shift + Enter** | "Run cell and advance" button |
| run the whole file | **F5** | green ▶ "Run file" button |

**Run the cells one at a time, in order.** Later cells use variables made by earlier ones. If you restart Spyder, start again from cell 1.

---

## Lesson 12. Run the course notebook, cell by cell

For each cell you'll find: **what it's for**, **what to do**, **the code explained line by line**, **what you should see** (real output), and **something to try**.

### Cell 1: settings

**What it's for:** all the choices you might want to change live in one place at the top.

**What to do:** click anywhere inside cell 1 and press **Ctrl + Enter**. Nothing is printed. That's normal.

```python
from pathlib import Path

MODEL_NAME = "openai/whisper-small"
AUDIO_URL = "https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac"
AUDIO_FILE = Path("audio") / "jfk.flac"
LANGUAGE = "english"
SAMPLE_RATE = 16000
```

| Line | Meaning |
|---|---|
| `from pathlib import Path` | loads `Path`, a helper for file paths that works on Windows and Mac |
| `MODEL_NAME = ...` | which Whisper size to download (Lesson 9) |
| `AUDIO_URL = ...` | where to download the sample from: the official Whisper repository on GitHub |
| `AUDIO_FILE = Path("audio") / "jfk.flac"` | where to save it: the file `jfk.flac` in the `audio` folder. The `/` joins folder and file name. |
| `LANGUAGE = "english"` | the spoken language. Set it to `None` to let Whisper detect it. |
| `SAMPLE_RATE = 16000` | Whisper's required sample rate (Lesson 4) |

**Check:** in the Variable Explorer you now see `MODEL_NAME`, `LANGUAGE`, `SAMPLE_RATE` and the others.

### Cell 2: download the sample recording

**What it's for:** gets an 11-second recording to practise on, so you don't need your own yet.

**What to do:** put your cursor in cell 2 and press **Ctrl + Enter**.

```python
import urllib.request

AUDIO_FILE.parent.mkdir(exist_ok=True)
if not AUDIO_FILE.exists():
    urllib.request.urlretrieve(AUDIO_URL, AUDIO_FILE)
print("Audio file:", AUDIO_FILE.resolve())
```

| Line | Meaning |
|---|---|
| `import urllib.request` | Python's built-in tool for downloading files |
| `AUDIO_FILE.parent.mkdir(exist_ok=True)` | creates the `audio` folder; `exist_ok=True` means "no error if it's already there" |
| `if not AUDIO_FILE.exists():` | only download if we don't have the file yet. The indented line below runs only when this is true. |
| `urllib.request.urlretrieve(AUDIO_URL, AUDIO_FILE)` | downloads from the web address and saves the file |
| `print(...)` | shows where the file is. `.resolve()` gives the full path. |

**What you should see** (your path will differ):
```
Audio file: C:\Users\yourname\Documents\whisper-speech-to-text\audio\jfk.flac
```
**Try it:** open that folder in File Explorer and double-click `jfk.flac` to listen to it.

### Cell 3: load the audio as numbers

**What it's for:** turns the file into the list of numbers Whisper needs: 16 kHz, mono (Lesson 4, panel a).

**What to do:** cursor in cell 3, **Ctrl + Enter**.

```python
import librosa

audio, sr = librosa.load(AUDIO_FILE, sr=SAMPLE_RATE, mono=True)
print(f"{len(audio)} samples at {sr} Hz = {len(audio) / sr:.2f} seconds")
print("first 5 samples:", audio[:5])
```

| Line | Meaning |
|---|---|
| `import librosa` | loads the audio library |
| `audio, sr = librosa.load(...)` | reads the file, converts it to 16,000 Hz (`sr=SAMPLE_RATE`) and one channel (`mono=True`). It gives back **two** things: the numbers (`audio`) and the sample rate (`sr`). |
| `print(f"...")` | an **f-string**: anything in `{ }` is calculated and inserted. `len(audio)` counts the numbers. `:.2f` means "show 2 decimals". |
| `audio[:5]` | the first 5 numbers (`[:5]` means "from the start up to position 5") |

**What you should see:**
```
176000 samples at 16000 Hz = 11.00 seconds
first 5 samples: [-2.6821890e-08 -6.1538458e-08 -6.2748477e-08 -9.7480644e-08
 -5.4966819e-08]
```
The first samples are tiny (`e-08` means × 0.00000001) because the recording starts in near silence.

**Check:** in the Variable Explorer, `audio` is an *Array of float32* with size *(176000,)*. Double-click it to scroll through the numbers.

**Try it:** type `audio.max()` in the Console and press Enter to see the loudest sample (0.78).

### Cell 4: load Whisper

**What it's for:** downloads the model the first time (about 1 GB for small) and loads it into memory. Next time it loads from your computer in seconds.

**What to do:** **Ctrl + Enter**, then wait. The first time, you'll see download progress bars in the Console.

```python
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = WhisperProcessor.from_pretrained(MODEL_NAME)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME).to(device).eval()
print(f"{MODEL_NAME} loaded on {device}: "
      f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f} million parameters")
```

| Line | Meaning |
|---|---|
| `import torch` | loads PyTorch, the neural network engine |
| `from transformers import ...` | loads the two Whisper classes from Hugging Face |
| `device = "cuda" if ... else "cpu"` | uses an NVIDIA graphics card (`cuda`) if you have one, otherwise the normal processor (`cpu`) |
| `WhisperProcessor.from_pretrained(...)` | the **processor** has two jobs: making the spectrogram (Lesson 4) and converting between tokens and text (Lesson 2, Idea 5) |
| `WhisperForConditionalGeneration.from_pretrained(...)` | the **model**: encoder + decoder + output layer, with all 242 million learned numbers |
| `.to(device)` | moves the model onto the GPU or CPU |
| `.eval()` | switches the model to "use" mode (as opposed to "training" mode) |
| `sum(p.numel() for p in model.parameters())` | counts every learned number in the model; `/ 1e6` converts to millions |

**What you should see:**
```
openai/whisper-small loaded on cpu: 242 million parameters
```
(You may also see some yellow or red *warning* lines. Warnings are not errors, and you can ignore them.)

### Cell 5: speech to text in three lines

**What it's for:** the main event. This is the minimal code that turns sound into text.

**What to do:** **Ctrl + Enter**. On a normal laptop it takes a few seconds.

```python
features = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(device)
token_ids = model.generate(features, language=LANGUAGE, task="transcribe")
text = processor.batch_decode(token_ids, skip_special_tokens=True)[0]
print("TEXT:", text)
```

| Line | Meaning | Lesson |
|---|---|---|
| `processor(audio, ...)` | pads to 30 s and makes the **80 × 3000 log-Mel spectrogram**. `return_tensors="pt"` asks for a PyTorch **tensor** (a multi-dimensional array). | 4 |
| `.input_features.to(device)` | takes the spectrogram out of the result and moves it to the CPU or GPU | |
| `model.generate(features, language=..., task=...)` | runs the **encoder once**, then the **decoder loop** token by token until `<\|endoftext\|>`. `language` and `task` choose the special tokens. | 5–8 |
| `processor.batch_decode(token_ids, skip_special_tokens=True)` | turns token IDs back into text and removes any special tokens. It returns a list (one text per recording), and `[0]` takes the first. | 8 |

**What you should see:**
```
TEXT:  And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
```

**Check:** in the Variable Explorer, `features` has size `[1, 80, 3000]`, and `token_ids` has one ID per written token: `[1, 25]` with recent versions of `transformers`, which leave out the special prompt tokens here. Older versions also include the 4 prompt tokens and the end token.

**Try it:** with a recording in another language, change `task="transcribe"` to `task="translate"`, and Whisper writes it in English.

### Cell 6: the options you'll use most

**What it's for:** shows how to change the decoding: beam search and timestamps.

**What to do:** **Ctrl + Enter**.

```python
out = model.generate(features, language=LANGUAGE, task="transcribe",
                     num_beams=5, return_timestamps=True)
print(processor.batch_decode(out, skip_special_tokens=False, decode_with_timestamps=True)[0])
```

| Option | Meaning |
|---|---|
| `num_beams=5` | beam search with 5 beams (Lesson 8, step 4) |
| `return_timestamps=True` | lets Whisper write time tokens such as `<\|0.00\|>` at the start and end of each segment |
| `skip_special_tokens=False, decode_with_timestamps=True` | keeps the time tokens in the printed text so you can see them |

**What you should see:**
```
<|0.00|> And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.<|11.00|>
```
The whole sentence is one segment, from 0.00 to 11.00 seconds. Longer recordings are split into several segments, each with its own times.

### Cell 7: word-level timestamps

**What it's for:** gets the start and end time of **every word**, using the cross-attention pattern from Lesson 8. The **pipeline** is Hugging Face's all-in-one tool. It handles long files, batching and timestamps for you.

**What to do:** **Ctrl + Enter**.

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
               feature_extractor=processor.feature_extractor, device=device, chunk_length_s=30)
result = asr({"raw": audio, "sampling_rate": SAMPLE_RATE},
             return_timestamps="word", generate_kwargs={"language": LANGUAGE})
for w in result["chunks"]:
    print(f"{w['timestamp'][0]:5.2f}-{w['timestamp'][1]:5.2f}s  {w['text']}")
```

| Line | Meaning |
|---|---|
| `pipeline("automatic-speech-recognition", model=model, ...)` | builds the all-in-one tool from the model and processor we already loaded (so nothing is downloaded again) |
| `chunk_length_s=30` | splits recordings longer than 30 s into chunks and joins the results |
| `asr({"raw": audio, "sampling_rate": ...}, ...)` | gives the pipeline our numbers and their sample rate |
| `return_timestamps="word"` | asks for one timestamp per word (`True` gives one per segment) |
| `generate_kwargs={...}` | passes the same options as `model.generate` |
| `for w in result["chunks"]:` | a **loop**: repeats the indented line once for each word |

**What you should see:**
```
 0.00- 0.52s   And
 0.52- 0.86s   so
 0.86- 1.20s   my
 1.20- 1.52s   fellow
 1.52- 3.22s   Americans,
 3.22- 3.70s   ask
 3.70- 4.22s   not
 4.22- 5.54s   what
 5.54- 5.78s   your
 5.78- 6.28s   country
 ...
 9.94-10.98s   country.
```
**Try it:** compare these times with the cross-attention figure in Lesson 8. "Americans" takes long (1.52–3.22 s) because it's followed by a long pause.

### Cell 8: look at what Whisper sees

**What it's for:** draws the log-Mel spectrogram (Lesson 4, panel d) of your recording.

**What to do:** **Ctrl + Enter**, then click the **Plots** tab in the top-right pane.

```python
import matplotlib.pyplot as plt

mel = features[0].cpu().numpy()
print("input shape:", mel.shape)
plt.figure(figsize=(10, 3))
plt.imshow(mel[:, :int(len(audio) / SAMPLE_RATE * 100)], origin="lower", aspect="auto", cmap="magma")
plt.xlabel("frame (10 ms each)"); plt.ylabel("Mel band"); plt.title("log-Mel spectrogram")
plt.colorbar(); plt.tight_layout(); plt.show()
```

| Line | Meaning |
|---|---|
| `features[0]` | the first (and only) recording in the batch: 80 × 3000 |
| `.cpu().numpy()` | converts the PyTorch tensor into a NumPy array, which matplotlib can draw |
| `mel[:, :int(... * 100)]` | all 80 bands (`:`), but only the frames with speech: 11 s × 100 frames per second = 1100 |
| `plt.imshow(..., origin="lower", cmap="magma")` | draws the grid as an image with low bands at the bottom, in the "magma" colors |
| the rest | axis labels, title, color scale, and show the figure |

**What you should see:** `input shape: (80, 3000)` in the Console, and in the Plots tab a picture like Lesson 4 panel d, but only the speech part.

### Cell 9: read the output of every encoder layer

**What it's for:** runs only the **encoder** and keeps the output of all 13 layers (Lesson 7).

**What to do:** **Ctrl + Enter**.

```python
with torch.no_grad():
    enc = model.model.encoder(features, output_hidden_states=True)
layers = enc.hidden_states
n_speech = int(len(audio) / SAMPLE_RATE / 0.02)
for i, h in enumerate(layers):
    h = h[0, :n_speech]
    print(f"layer {i:2d}: shape {tuple(h.shape)}  mean size of a vector {h.norm(dim=1).mean():7.1f}")

layer8 = layers[8][0, :n_speech].cpu().numpy()
print("layer 8 as a NumPy array:", layer8.shape)
```

| Line | Meaning |
|---|---|
| `with torch.no_grad():` | tells PyTorch "we're not training", which saves memory and time. The indented line runs inside it. |
| `model.model.encoder(features, output_hidden_states=True)` | runs only the encoder, and keeps every layer's output (not only the last one) |
| `layers = enc.hidden_states` | a **tuple** (fixed list) of 13 tensors, each `[1, 1500, 768]` |
| `n_speech = int(11.0 / 0.02)` | number of 20 ms frames with speech = 550 |
| `for i, h in enumerate(layers):` | loops over the layers; `enumerate` also gives the number `i` (0 to 12) |
| `h[0, :n_speech]` | first recording, only the 550 speech frames, all 768 numbers |
| `h.norm(dim=1).mean()` | the average "length" of the vectors: a rough sign of how big the numbers in that layer are |
| `layer8 = layers[8][0, :n_speech].cpu().numpy()` | keeps layer 8 as a normal NumPy table of 550 rows × 768 columns |

**What you should see:**
```
layer  0: shape (550, 768)  mean size of a vector    23.3
layer  1: shape (550, 768)  mean size of a vector    17.3
layer  2: shape (550, 768)  mean size of a vector    17.4
...
layer  8: shape (550, 768)  mean size of a vector    25.2
...
layer 12: shape (550, 768)  mean size of a vector    43.8
layer 8 as a NumPy array: (550, 768)
```
**Check:** double-click `layer8` in the Variable Explorer. You'll see a table with 550 rows (time, 20 ms each) and 768 columns (features).

### Cell 10: ways to use a layer's output

**What it's for:** turns a layer's table into something useful (more ideas in Lesson 15).

**What to do:** **Ctrl + Enter**.

```python
import numpy as np

clip_vector = layer8.mean(axis=0)
window_vector = layer8[int(1.0 / 0.02):int(1.5 / 0.02)].mean(axis=0)
cos = float(np.dot(clip_vector, window_vector) / (np.linalg.norm(clip_vector) * np.linalg.norm(window_vector)))
print(f"clip vector {clip_vector.shape}, window vector {window_vector.shape}, cosine {cos:.2f}")
np.savez("whisper_layers.npz", **{f"layer{i}": l[0, :n_speech].cpu().numpy() for i, l in enumerate(layers)})
print("saved whisper_layers.npz")
```

| Line | Meaning |
|---|---|
| `layer8.mean(axis=0)` | the average over all 550 rows: **one vector (768 numbers) for the whole recording** |
| `layer8[50:75].mean(axis=0)` | the average over a **time window**, here 1.0–1.5 s (frames 50 to 75), roughly "my fellow" |
| `np.dot(...) / (norm × norm)` | **cosine similarity** between the two vectors (Lesson 2, Idea 4) |
| `np.savez("whisper_layers.npz", ...)` | saves all 13 layers to one file, so you can analyze them later without running Whisper again |

**What you should see:**
```
clip vector (768,), window vector (768,), cosine 0.85
saved whisper_layers.npz
```
**Try it:** later, load the saved file with `d = np.load("whisper_layers.npz")` and check `d["layer8"].shape`.

### Cell 11: how sure was the model about each token?

**What it's for:** shows the probability Whisper gave to each token it wrote (Lesson 8, step 4). This is useful for spotting words the model is unsure about.

**What to do:** **Ctrl + Enter**.

```python
out = model.generate(features, language=LANGUAGE, task="transcribe",
                     return_dict_in_generate=True, output_scores=True)
seq = out.sequences[0].tolist()
new_tokens = seq[len(seq) - len(out.scores):]
for t, s in zip(new_tokens, out.scores):
    p = torch.softmax(s[0], dim=-1)[t].item()
    print(f"{t:6d}  {processor.tokenizer.decode([t])!r:18}  p = {p:.2f}")
```

| Line | Meaning |
|---|---|
| `return_dict_in_generate=True, output_scores=True` | also return the **scores** of all 51,865 tokens at every step |
| `out.sequences[0].tolist()` | all token IDs (prompt + written tokens) as a normal Python list |
| `seq[len(seq) - len(out.scores):]` | only the tokens the model chose itself (there's one score list per chosen token) |
| `for t, s in zip(...)` | loops over each chosen token `t` and its scores `s` together |
| `torch.softmax(s[0], dim=-1)[t]` | softmax over the 51,865 scores, then the probability of the chosen token |
| `processor.tokenizer.decode([t])` | the text of that token. `!r` shows it in quotes, so you can see the leading space. |

**What you should see:**
```
   400  ' And'              p = 0.80
   370  ' so'               p = 0.99
   452  ' my'               p = 0.53
  7177  ' fellow'           p = 1.00
  6280  ' Americans'        p = 0.95
    11  ','                 p = 0.68
  1029  ' ask'              p = 0.94
   ...
    13  '.'                 p = 0.88
 50257  '<|endoftext|>'     p = 0.98
```
" my" has the lowest probability (0.53). That's the same moment of hesitation you saw in the decoding figure in Lesson 8. (A few numbers differ slightly from that figure, because `generate` blocks some tokens, such as timestamps, before applying softmax.)

**Congratulations: you've gone from a sound file to text, and seen inside every part of the model.**

---

## Lesson 13. The ready-made scripts

The `examples` folder also has four complete scripts that you run in one go with options, rather than cell by cell. You can run them in two ways:

- **In Spyder's Console:** `%run examples/01_quick_transcribe.py audio/jfk.flac`
- **In the Anaconda Prompt** (in the course folder, with `(whisper)` active): `python examples/01_quick_transcribe.py audio/jfk.flac`

The words after the file name are **arguments**: the recording to use, plus optional settings that start with `--`. Add `--help` to any script to list its options.

| Script | What it does | Example | Output |
|---|---|---|---|
| `01_quick_transcribe.py` | text, and text with timestamps, for one file | `... audio/jfk.flac --model openai/whisper-base` | printed text |
| `02_look_inside_whisper.py` | every stage on its own: spectrogram, 13 layers, language detection, tokens with probabilities | `... audio/jfk.flac` | printed steps + `spectrogram.png` |
| `03_transcribe_folder.py` | every file in a folder, optional accuracy scoring | `... audio/ --reference audio/reference.csv` | `transcripts.csv`, accuracy, WER |
| `04_layer_embeddings.py` | compares two recordings layer by layer | `... audio/a.wav audio/b.wav --start 0.1 --end 0.3` | similarity per layer, `embeddings.npz` |

Real output of script 02 on the sample, for example:
```
STEP 5  language: <|en|> 0.96, <|ar|> 0.01, <|ru|> 0.00
```
That's Whisper's language detection: 96% sure the speech is English.

---

## Lesson 14. Your own recordings and all the options

### Use your own file in the course notebook

1. Copy your recording into the `audio` folder, e.g. `audio/my_recording.wav`.
2. In **cell 1**, change the line to `AUDIO_FILE = Path("audio") / "my_recording.wav"`.
3. Run cell 1, then skip cell 2 (no download needed), then run cells 3 to 11.

**Formats:** `.wav` and `.flac` always work. `.mp3` and `.m4a` work after installing ffmpeg once: `conda install -c conda-forge ffmpeg`. Any sample rate and stereo or mono are fine, because cell 3 converts them.

### Many files at once

Put them all in a folder and run:
```
python examples/03_transcribe_folder.py audio/ --out transcripts.csv
```
To measure accuracy, create `audio/reference.csv` in Excel with two columns, **file** and **reference** (what was really said), save it as CSV, and add `--reference audio/reference.csv`. The script reports **accuracy** (the share of files transcribed exactly right, ignoring capitals and punctuation) and **word error rate** (WER = (wrong + missing + extra words) ÷ number of real words; lower is better).

### Audio stored in MATLAB `.mat` files

```python
import scipy.io, librosa
m = scipy.io.loadmat("trial.mat")
signal = m["signal"].ravel().astype("float32")                     # use the name of your variable
audio = librosa.resample(signal, orig_sr=44100, target_sr=16000)   # use your real sample rate
```
Then continue from cell 5.

### All the options

**`model.generate(...)`**

| Option | Values | Effect |
|---|---|---|
| `language` | `"english"`, `"persian"`, `"en"`, … or leave out | fixes the language; leaving it out lets Whisper detect it (slower, can go wrong on very short clips) |
| `task` | `"transcribe"` / `"translate"` | same language / into English |
| `num_beams` | 1 (default), 5 | beam search: slower, sometimes more accurate |
| `return_timestamps` | `True` | segment start and end times |
| `max_new_tokens` | e.g. 100 | stops very long or runaway outputs |
| `temperature` | 0.0 (default) | above 0 adds randomness; keep it at 0 for research |
| `return_dict_in_generate`, `output_scores` | `True` | also returns scores, for confidence |

**`pipeline("automatic-speech-recognition", ...)`**

| Option | Effect |
|---|---|
| `model="openai/whisper-small"` | which model size (or pass a model you already loaded) |
| `device="cuda"` / `"cpu"` | where to run |
| `chunk_length_s=30` | handles recordings longer than 30 s |
| `batch_size=8` | processes several chunks or files at once: faster, but uses more memory |
| `return_timestamps=True` / `"word"` | segment or word times |
| `generate_kwargs={"language": ..., "task": ...}` | the options from the table above |

### Speed and hardware

On a laptop CPU, whisper-small takes roughly as long as the recording or less. A GPU makes it many times faster. Without a GPU, you can use **Google Colab** for free: go to colab.research.google.com, choose *Runtime → Change runtime type → T4 GPU*, run `!pip install librosa` in the first cell, then paste the course cells one by one.

---

## Lesson 15. What else you can do with the layer outputs

Speech-to-text uses only the decoder's final answer. But the **encoder layers** (cells 9 and 10) are a powerful general **description of sound** that you can reuse for many other tasks:

| Goal | How | Which layers |
|---|---|---|
| **Classify whole recordings** (speaker, accent, emotion, healthy vs. disordered speech) | average each recording's speech rows → one 768-number vector → train a simple classifier (e.g. `LogisticRegression` from scikit-learn) | try all, often 6–12 |
| **Measure one sound** (a vowel, a word) | average the rows inside its time window | 8–11 for speech sounds (my research) |
| **Compare two pronunciations** | cosine similarity between their vectors (script 04) | 8–11 |
| **Track changes over time** | compute the vector for each window and plot it | depends on what changes |
| **Find similar moments** | similarity matrix, as in Lesson 7 | 8 |
| **Confidence** | token probabilities (cell 11) | output |
| **Word timing / subtitles** | `return_timestamps="word"` (cell 7) | cross-attention |
| **Language detection** | the probability of each language token (script 02, step 5) | output |

One practical tip: when you compare vectors from different recordings, use the **same layer** and the **same kind of time window**, and remember that only the first *duration ÷ 0.02* rows contain speech. The rest is padding.

---

## Lesson 16. Problems and fixes, and a glossary

### Problems and fixes

| What you see | Why | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'transformers'` | Spyder isn't using the `whisper` environment | close Spyder, open the Anaconda Prompt, `conda activate whisper`, then `spyder` |
| `FileNotFoundError: ... audio/jfk.flac` | the working folder is wrong | in the Console: `cd` to the course folder (Lesson 11), check with `pwd` |
| `NameError: name 'features' is not defined` | a cell was run before the cells it depends on | run the cells from cell 1, in order |
| very slow | big model on CPU | use `openai/whisper-base`, or a GPU / Colab |
| `CUDA out of memory` / computer freezes | not enough memory | smaller model, or `batch_size=1` |
| text appears during silence ("Thank you.") | Whisper sometimes invents text on silence or noise ("hallucination") | trim silence; check probabilities (cell 11) |
| a nonword becomes a real word ("hep" → "help") | the decoder has learned the language and prefers real words | keep this in mind when scoring nonwords |
| wrong language | auto-detection on a short clip | set `language="english"` |
| many yellow "warning" messages | information from the libraries | safe to ignore unless there's also an error |

### Glossary

| Term | Meaning |
|---|---|
| **ASR** | automatic speech recognition, speech-to-text |
| **sample / sample rate** | one measurement of the sound / measurements per second (Whisper: 16,000) |
| **spectrogram / log-Mel** | picture of sound over time and frequency / Whisper's version, with 80 hearing-like bands on a log scale |
| **frame** | one time step: 10 ms in the spectrogram, 20 ms in the encoder |
| **parameter / weight** | a number the model learned in training |
| **layer** | one step of computation in the network |
| **vector** | a list of numbers describing one moment (768 in whisper-small) |
| **tensor** | a multi-dimensional array, e.g. `[1, 80, 3000]` |
| **encoder / decoder** | the part that listens / the part that writes |
| **attention** | a way for each position to gather information from the positions most relevant to it |
| **self- / cross-attention** | looking within the same sequence / the decoder looking at the encoder's audio vectors |
| **head** | one of the parallel attention "looks" in a layer (12 in whisper-small) |
| **MLP** | a small two-layer network applied to each position separately |
| **residual connection** | adding a layer's input to its output |
| **LayerNorm** | rescaling vectors to a standard range |
| **token / special token** | a piece of text / an instruction like `<\|en\|>` |
| **softmax** | turns scores into probabilities that add up to 1 |
| **greedy / beam search** | always take the best token / keep several candidate sentences |
| **hidden states** | the outputs of the layers inside the model |
| **cosine similarity** | how alike two vectors are: 1 = same direction, 0 = unrelated |
| **WER** | word error rate: (substitutions + deletions + insertions) ÷ reference words |

---

*All figures were made with [`docs/make_figures.py`](make_figures.py) from the real `whisper-small` model and the sample recording. The Spyder picture in Lesson 11 is a drawn sketch. Run the script to recreate every figure yourself.*
