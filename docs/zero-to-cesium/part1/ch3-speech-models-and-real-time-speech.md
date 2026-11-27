# Chapter 3 Speech Models and Real-Time Speech

The first two chapters were about text. From this chapter on, the output has a clock. Speech is the first modality that makes being on time a hard requirement: a player consumes a fixed number of samples every second, anything that comes late is heard as a gap of silence, and the ear is very sensitive to that kind of break.

This chapter first describes what sound looks like as data, then the neural codecs that turn sound into tokens, and then three kinds of model in turn: a speech synthesis model that speaks codec tokens directly (Orpheus), a Thinker-Talker model that speaks while it thinks (Qwen3-Omni), and full-duplex models that speak while they listen (Moshi and PersonaPlex, and MiniCPM-o, which also watches a camera). Each kind comes down to the same question: what does it ask of an inference system? Those requirements are where the data structures of cesium in Part II come from.

## 1 Learning objectives

After this chapter you will be able to:

1. Work out the size and duration of sound from its sample rate and frames, and explain why a player is a clock.
2. Explain how a neural audio codec turns sound into discrete tokens, and what its frame rate and number of codebooks mean.
3. Explain why a decoder needs left context, and why a window whose first step is small and grows lowers the time to first audio.
4. Describe the structure and inference pipeline of three speech models: Orpheus, Qwen3-Omni and PersonaPlex.
5. List what real-time speech asks of an inference system: clocks, deadlines, several models, windows, barge-in and admission.

## 2 What sound looks like as data

### 2.1 Sample rate and frames

A microphone samples the sound pressure a fixed number of times a second, one number each time, and that sequence of numbers is PCM audio. Speech models commonly use 24 kHz: 24,000 samples a second. Each sample is stored as a 16-bit integer, so one second of mono speech is 48 KB.

Models usually do not process sound sample by sample but **frame** by frame, where a frame is a fixed run of samples. This chapter keeps coming back to 80 ms: at 24 kHz, 80 ms is 1,920 samples, and a second is 12.5 frames.

### 2.2 A player is a clock

Generated sound has to be played. A player takes a frame every 80 ms, and it does not slow down because the data is not ready. If the data comes late, the player can only play silence or skip, and the user hears a stutter. If it comes early, it waits in a buffer until it is taken.

So every frame of a speech output has a definite **deadline**: the moment it is played. If the first frame starts playing at time `start` and the frame rate is `rate`, frame p's deadline is:

```text
deadline of frame p = start + p / rate
```

This formula appears in cesium as it is, and it is called a stream's **clock**. Coming any earlier than the deadline is worth nothing more; coming later, even by a millisecond, is heard. That is the opposite of text: text has no player, and earlier is always better.

A client usually buffers a little before it starts playing, trading a little delay for tolerance to jitter. When a cesium server opens a session that speaks, it puts the start of playback 0.3 s ahead (`PLAYBACK_S` in `python/cesium/assembly.py`), and those 0.3 s are all the time the first frame has.

## 3 Neural audio codecs

### 3.1 Turning sound into tokens

Language models are good at predicting discrete tokens, but sound is continuous. A **neural audio codec** bridges the two: its encoder compresses a frame of sound into a vector, **residual vector quantization** (RVQ) turns that vector into a few integers, and its decoder turns those integers back into sound.

RVQ approximates in stages. The first codebook picks the closest code word, the difference goes to the second codebook, what is left of it goes to the third, and so on. The more codebooks, the finer the result. So a frame of sound is not one token but a group of tokens, one per codebook. SoundStream and EnCodec established this approach, and most codecs since have followed it.

The two numbers that matter most for a codec are its **frame rate** (frames a second) and its **codebooks per frame**. Three of the codecs used by the models cesium serves:

| Codec | Used by | Frame rate | Tokens per frame | Notes |
|---|---|---|---|---|
| SNAC (24 kHz) | Orpheus | about 11.7 frames/s (2,048 samples a frame) | 7, in three levels of 1, 2 and 4 | Multi-scale: the coarse level has a low frame rate, the fine level a high one |
| Mimi | Moshi / PersonaPlex | 12.5 frames/s (80 ms) | 8 codebooks | The first codebook is distilled to carry semantics, the rest carry acoustic detail |
| Qwen3-Omni's codec | Qwen3-Omni | 12.5 frames/s (80 ms) | 16 codebooks | Its decoder, code2wav, is a causal convolutional network |

### 3.2 The decoder's window

A codec's decoder has convolutions, and some also have attention. To compute a frame of sound it has to see some of the frames before it; otherwise there are clicks at the seams between frames. Those earlier frames are its **left context** (lookback).

Streaming decoding is therefore a window: every step takes some new frames, feeds them to the decoder along with some frames before them, and keeps only the sound of the new frames. The number of new frames is the **stride**. A large stride spreads the cost of a step over more frames, but sound comes out only once a stride's worth has arrived; a small stride speaks sooner but costs more.

In cesium, Qwen3-Omni's code2wav is a window with a stride of 25 frames and a lookback of 25 frames, plus one more parameter, `first=1`: the first step decodes 1 frame, and after that each step's length grows with the frames already decoded (1, 1, 2, 4, 8, 16) until it reaches 25. The first frame's sound does not have to wait for 2 s of frames to arrive; it can come out as soon as there is one. After that the steps grow and the cost per frame comes down. Because the decoder is causal, a chunk of sound is final at its right edge and needs no context on the right.

<div align="center">
    <img src="./images/3-1-a-decoders-window.svg" alt="A decoder's window: the stride, the lookback, and a first step that grows" width="800">
<p><em>Figure 1. A decoder's window: the stride, the lookback, and a first step that grows</em></p>
</div>

## 4 Speech synthesis: an LLM that speaks codec tokens

### 4.1 Orpheus

Orpheus is a speech synthesis model trained further from Llama 3.2 3B. SNAC's code words were added to its vocabulary. Given some text, it generates SNAC tokens one by one, just as it would generate text; every 7 tokens make a frame, which SNAC decodes into sound.

This brings a constraint that text generation does not have: a **required speed**. A frame is 2,048 samples, about 85 ms, and holds 7 tokens. To play in real time, each stream must generate at least about 82 tokens a second, and keep that speed the whole time. Being fast on average is not enough: falling behind anywhere is a stutter. The Orpheus project page gives a streaming time to first audio of about 200 ms.

### 4.2 A pipeline

In cesium, Orpheus is a pipeline of three nodes:

```text
lm                        -> lm.text
filter   <- lm.text       -> filter.codes
snac     <- filter.codes  -> snac.audio
outputs  snac.audio
```

`lm` is the 3B language model; `filter` picks the SNAC code words out of its output (the model also generates other special tokens); `snac` is a window with a stride of 7 tokens and a lookback of 21 tokens, which turns code words into sound. The client reads `snac.audio`, and that stream has a clock: a frame every 2,048 samples, counted from the start of playback.

## 5 An assistant that talks: Thinker-Talker

### 5.1 Qwen3-Omni

An assistant that talks does more than read aloud: it has to work out what to say before it says it, and preferably say it while it is still working it out. Qwen2.5-Omni and Qwen3-Omni use a **Thinker-Talker** structure:

- The **thinker** is a large language model that reads the user's input and generates the text of the answer. Qwen3-Omni's thinker is a mixture-of-experts model with about 30B parameters in all, of which about 3B are active per token.
- The **talker** is a smaller autoregressive model that reads the thinker's **hidden states** (not only its text) and generates a frame of speech codes every 80 ms. At every step, Qwen3-Omni's talker first samples a frame's first codebook, and a small code predictor then samples the other 15 in turn.
- **code2wav** decodes the frames of codes into 24 kHz sound; it is the window of the previous section.

```text
thinker                      -> thinker.text, thinker.hidden
talker    <- thinker.hidden  -> talker.codes
code2wav  <- talker.codes    -> code2wav.audio
outputs   thinker.text, code2wav.audio
```

The talker reads the hidden state the thinker has at every token it generates, so the talker can start speaking as soon as the thinker has written its first token. The three models run at the same time: while the thinker writes its 30th token, the talker may be saying the frame for the 20th, and code2wav decoding frame 15.

<div align="center">
    <img src="./images/3-2-thinker-talker-pipeline.svg" alt="Thinker-Talker: three models running at once" width="800">
<p><em>Figure 2. Thinker-Talker: three models running at once</em></p>
</div>

### 5.2 First audio

For an assistant that talks, what the user notices first is **first audio**: the time from sending the request to hearing the first sound. Along that path, in order, the thinker reads the prompt (prefill) and generates its first few tokens, the talker does its own prefill and generates the first frame, and code2wav decodes that frame into sound. The three models' first steps run end to end, and if any one of them waits in a queue, first audio is late.

The Qwen3-Omni technical report gives a theoretical first-packet latency of 234 ms for a cold start with one request at a time; at 6 concurrent requests, it measured 1,172 ms. The model sets the lower bound; the inference system decides how far from it you end up once load arrives.

### 5.3 Real-time factor

After first audio, the sound has to keep up with playback. The usual reading is the **real-time factor** (RTF): the time taken to generate a piece of sound divided by its duration. It keeps up only if RTF is below 1, but the number is usually an average over the whole piece, and it hides the stutters in the middle: a 10-second answer with an RTF of 0.5 can still fall a second behind playback partway through. What a real-time system really cares about is whether every frame arrives before its deadline. Chapter 6 turns that into a reading.

## 6 Full duplex: speaking while listening

### 6.1 The trouble with half duplex

A traditional voice assistant is a cascade: voice activity detection (VAD) decides the user has finished, speech recognition (ASR) turns the speech into text, a language model generates the answer, and TTS reads it out. Each stage waits for the one before it, and the delays add up. The deeper problem is that it is **half duplex**: only one side speaks at a time. It has to guess when the user has finished; guess too early and it cuts in, too late and there is a dead pause. If the user cuts in while it is speaking, either it cannot hear, or it needs extra logic to take back the sound it has generated but not yet played.

When people talk, the gap between turns averages only about 200 ms, while saying a word takes 600 ms or more: people prepare their answer while they listen, and give backchannels such as "mm" and "right" as they do. A cascade finds this very hard.

### 6.2 Moshi

Moshi takes a different approach: the model models two audio streams at once, the user's voice and its own, at a frame every 80 ms. Whether anyone is speaking or not, every 80 ms the model reads a frame of the user's and outputs a frame of its own, which may be speech, silence or a backchannel. Whether to speak, when to cut in, and whether to stop when interrupted are all learned by the model; no external turn detection is needed.

Moshi's backbone is a 7B temporal Transformer that advances one step a frame; within each step, a small depth Transformer generates the frame's 8 Mimi codebooks in turn. It also first generates a text token as an "inner monologue", which helps it organize what it says. The streams are offset by a frame or two, and at each step the model sees the user's previous frame and its own, which lets it listen and speak at once. The paper gives a theoretical latency of 160 ms (an 80 ms frame plus 80 ms of acoustic delay), and about 200 ms measured on an L4. To hear it speak, Kyutai's talk at AI Engineer Paris 2025, [Scaling real-time voice AI](https://www.youtube.com/watch?v=3z9eWEy207w), explains how Moshi does full duplex, and [the Moshi repository](https://github.com/kyutai-labs/moshi) has a server and a web client you can run locally.

### 6.3 PersonaPlex

PersonaPlex is a full-duplex model NVIDIA trained from Moshi, with control over voice and role: at the start of a call it is given a sample of a speaker's voice and a text prompt describing a role, and it converses in that voice, in that role. In cesium this prompt is the session's prompt, prefilled once at the start; after that the model advances a step every 80 ms:

```text
inputs    mic
mimi_enc  <- mic             -> mimi_enc.codes
moshi     <- mimi_enc.codes  -> moshi.text, moshi.codes
mimi_dec  <- moshi.codes     -> mimi_dec.pcm
outputs   moshi.text, mimi_dec.pcm
```

### 6.4 MiniCPM-o: full duplex with a camera

MiniCPM-o 4.5 is OpenBMB's full-duplex model, and it also sees. It takes a call a second at a time: it hears the second, sees what the camera showed in it, and either says a second of speech or goes on listening. cesium serves the whole model: the ear (Whisper), the eye (SigLIP), the backbone (Qwen3-8B), a speech decoder, and the flow model and vocoder that turn its codes into a waveform. A position of the `mic` stream is a tenth of a second of microphone, with whatever the camera sent in that tenth:

```text
inputs   mic
hear     <- mic          -> hear.heard
omni     <- hear.heard   -> omni.text, omni.hidden
speech   <- omni.hidden  -> speech.s3
flow     <- speech.s3    -> flow.pcm
outputs  omni.text, flow.pcm
```

Its beat is a second, not 80 ms, but the shape is the same as PersonaPlex's: the input never stops, and every beat has a deadline.

### 6.5 What full duplex means for an inference system

A full-duplex call is a stream with no end, and its beat is fixed: every 80 ms the microphone sends a frame, and the answer to that frame must go through Mimi's encoder, a step of the model and Mimi's decoder, and back to the user's ear, within 80 ms. Some consequences:

- **Every step has a deadline, and it comes from the input.** The deadline of text generation, if it has one, comes from a player at the output end; a call's deadline comes from the microphone too: the moment frame k was sent, plus one frame.
- **Every call's step of the same beat should run together.** A large part of a step's cost is fixed (Chapter 2): 64 calls each running their own step every beat pay the fixed cost 64 times; waiting until the beat's frames are all in and running them together pays it once. But it cannot wait too long, or they are all late together.
- **Capacity is a hard number.** How many calls a machine can hold at once depends on whether one step of every call in a beat can finish within 80 ms. Take on too many, and it is not one call that slows down but every call that stutters at once. So the system must refuse, at the door, the call that would make everyone late.

PersonaPlex learned barge-in itself: it is always listening, and when the user cuts in, it stops by itself. For a cascade, barge-in needs support from the inference system: the text and sound generated but not yet played must be taken back, and the state of the downstream models rolled back to where the interruption came. cesium provides truncation (truncate) for this, and Part II, Chapter 6 covers what it can roll back and what it cannot.

## 7 What real-time speech asks of an inference system

Put this chapter's models together and you get a list. Later chapters will show that each data structure of cesium answers one of its items:

| Requirement | From | What answers it in cesium |
|---|---|---|
| Every output stream has its own clock | A player consumes at the sample rate | A stream's clock: `start`, `rate`, `lead` |
| Deadlines are passed upstream to every model in the pipeline | If the thinker writes slowly, the talker and code2wav cannot keep up | Inherited deadlines |
| Deadlines can come from the input too | A full-duplex microphone | An input stream's clock |
| A session spans several models | Thinker-Talker; encoder, backbone and decoder | A pipeline: nodes and streams |
| Decoders advance by windows | A codec's lookback and stride | One of the three ways a stepper advances: a window |
| Models pass hidden states to each other, not only tokens | The talker reads the thinker's hidden states | Hidden states are pages in the arena too |
| Taking back what has been generated | Barge-in | Truncating a stream, rolled back with everything downstream |
| Refusing what cannot be served on time | Full-duplex capacity | Admission at the scheduler's door |

## 8 Summary and exercises

### 8.1 Summary

24 kHz speech is 24,000 samples a second, and models process it in frames of 80 ms. A player is a clock: every frame has a definite deadline, coming early is worth nothing and coming late is heard. A neural audio codec turns a frame of sound into a group of tokens by residual vector quantization; its decoder needs left context, streaming decoding is a window, and a small first step lowers the time to first audio. Orpheus generates SNAC tokens directly, and each stream has a required speed it must keep up. Qwen3-Omni's thinker, talker and code2wav run at the same time, and first audio is their three first steps end to end. Moshi and PersonaPlex read a frame and say a frame every 80 ms, MiniCPM-o a second at a time, with a camera; the beat is fixed and capacity is a hard number. Together these models ask an inference system to see clocks, to see the whole pipeline, to take things back, and to refuse.

### 8.2 Exercises

1. How many bytes are 3 seconds of 24 kHz, 16-bit mono speech? At 80 ms a frame, how many frames is that?
2. Why is a frame of sound worth nothing more however early it arrives before its deadline? Give a counterexample: when is arriving early useful?
3. A codec runs at 12.5 frames/s with 8 codebooks a frame and 2,048 code words per codebook. What is its bit rate in bit/s?
4. If code2wav decoded 25 frames in its first step, what would happen to first audio? Why let the steps grow after `first=1` instead of staying at 1?
5. An Orpheus stream needs at least 82 tokens a second. With 32 streams on one card at once, how fast must each decode step be?
6. Where does a full-duplex call's deadline come from? How is it different from the deadline of an assistant that talks?
7. Why, when full-duplex capacity is exceeded, is it "not one call that slows down but every call that stutters at once"?

## References

- [SoundStream: An End-to-End Neural Audio Codec (Zeghidour et al., 2021)](https://arxiv.org/abs/2107.03312)
- [High Fidelity Neural Audio Compression (EnCodec, Défossez et al., 2022)](https://arxiv.org/abs/2210.13438)
- [SNAC: Multi-Scale Neural Audio Codec (Siuzdak et al., 2024)](https://arxiv.org/abs/2410.14411)
- [Orpheus TTS (Canopy Labs)](https://github.com/canopyai/Orpheus-TTS)
- [Moshi: a speech-text foundation model for real-time dialogue (Défossez et al., 2024)](https://arxiv.org/abs/2410.00037)
- [The Moshi repository (Kyutai)](https://github.com/kyutai-labs/moshi)
- [Scaling real-time voice AI (Kyutai, AI Engineer Paris 2025, video)](https://www.youtube.com/watch?v=3z9eWEy207w)
- [PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models (Roy et al., 2026)](https://arxiv.org/abs/2602.06053)
- [PersonaPlex-7B (NVIDIA, Hugging Face model page)](https://huggingface.co/nvidia/personaplex-7b-v1)
- [MiniCPM-o 4.5 (OpenBMB, Hugging Face model page)](https://huggingface.co/openbmb/MiniCPM-o-4_5)
- [Qwen2.5-Omni Technical Report (2025)](https://arxiv.org/abs/2503.20215)
- [Qwen3-Omni Technical Report (2025)](https://arxiv.org/abs/2509.17765)
- [Universals and cultural variation in turn-taking in conversation (Stivers et al., PNAS 2009)](https://www.pnas.org/doi/10.1073/pnas.0903616106)
- [Timing in turn-taking and its implications for processing models of language (Levinson & Torreira, 2015)](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2015.00731/full)
