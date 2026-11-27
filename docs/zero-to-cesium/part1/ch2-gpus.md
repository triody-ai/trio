# Chapter 2 GPUs

The last chapter said that decode is memory-bound, so batching gives throughput almost for free. This chapter turns that sentence into numbers you can work out. After it, you should be able to take a GPU's spec sheet and a model's configuration and estimate the fastest a decode step can be, how large a batch can grow before it starts to slow down, and how many sessions one card's memory holds.

Many engineering decisions in an inference engine that look like details, such as why CUDA graphs are captured, why batch sizes come in a few fixed buckets, or why a vocoder runs on a thread of its own, follow from the few numbers in this chapter. They come back again and again when we get to cesium's scheduling and memory.

## 1 Learning objectives

After this chapter you will be able to:

1. Give the orders of magnitude of a GPU's compute and memory bandwidth, and say what each one limits.
2. Use the roofline model to tell whether a computation is compute-bound or memory-bound, and work out the lower bound of a decode step.
3. Explain where kernel launch overhead comes from, how CUDA graphs remove it, and what they cost.
4. Say what CUDA streams do for running several things at once on one card.
5. List where a card's memory goes.

## 2 The two numbers of a GPU

### 2.1 Compute and bandwidth

A GPU is made of over a hundred streaming multiprocessors (SMs). Each SM has Tensor Cores, which do matrix multiplication, and a small, very fast on-chip store (shared memory and registers). Outside the SMs is an L2 cache of tens of MB, and outside that, tens of GB of device memory (HBM). Data has to be read from HBM into an SM before it can be computed on. You need not remember these names the first time you see them: Modal's [GPU Glossary](https://modal.com/gpu-glossary) explains them one entry at a time, to look up as you go.

For inference estimates, two numbers are all you need. For the H100 SXM:

| Quantity | H100 SXM | What it means |
|---|---|---|
| bf16 dense compute | about 989 TFLOPS | how many floating-point operations a second |
| HBM bandwidth | about 3.35 TB/s | how many bytes a second can be read from memory |
| Memory | 80 GB | where the weights, the KV cache and every intermediate state have to fit |

Divide one by the other: for every byte read from memory, the compute units can do about 989 / 3.35 ≈ 295 operations. A computation that does far fewer than 295 operations for each byte it reads leaves the compute units waiting for data, and its bottleneck is bandwidth; one that does far more is limited by compute.

### 2.2 The roofline model

Drawn as a picture, that ratio is the **roofline model**. The horizontal axis is **arithmetic intensity**: the total operations of a computation divided by the total bytes it reads and writes. The vertical axis is the compute it can reach. At low intensity, the reachable compute is "bandwidth × intensity", a sloping line; past a point it meets the ceiling of compute and becomes flat. The two meet at about 295 FLOP/byte.

<div align="center">
    <img src="./images/2-1-roofline-model.svg" alt="The roofline model" width="800">
<p><em>Figure 1. The roofline model</em></p>
</div>

Use it on matrix multiplication. A linear layer's weights are a `d_in × d_out` matrix, `2 × d_in × d_out` bytes in bf16. Applying it to b positions takes `2 × b × d_in × d_out` operations (a multiply-add counts as 2). Counting only the reads of the weights, the arithmetic intensity is about b:

```text
intensity ≈ (2 × b × d_in × d_out) / (2 × d_in × d_out) = b   FLOP/byte
```

Decode has 1 position a session a step, so with b sessions in the batch the intensity is b. While b is under two or three hundred, decode sits on the sloping line and is memory-bound: one more session still reads the weights only once, and the time of a step hardly changes. Prefill processes thousands of positions at once; its intensity is in the thousands, it sits on the ceiling, and it is compute-bound. Google DeepMind's [How To Scale Your Model](https://jax-ml.github.io/scaling-book/roofline/) works through the roofline of matrix multiplication and of communication in the same way in its first chapter, with more examples.

## 3 The fastest a decode step can be

Since decode is limited by reading the weights, the lower bound of a step is "bytes of weights ÷ bandwidth":

| Model | bf16 weights | Time to read them once on an H100 |
|---|---|---|
| Qwen2.5-0.5B | about 1 GB | about 0.3 ms |
| A 7B model | about 14 GB | about 4.2 ms |
| A 30B model (all parameters) | about 60 GB | about 18 ms |

A mixture-of-experts (MoE) model activates only some of its experts each step. Qwen3-Omni's thinker has about 30 billion parameters in all and activates about 3 billion for each token. With a small batch, only the chosen experts are read; with a large one, nearly every expert is chosen by some session, and the step is back to reading all the weights.

A real step takes longer than the lower bound: the KV cache has to be read as well, and it grows with the context; and attention, sampling and other kernels do not access memory as well. But the bound gives one important intuition: **a large part of a step's cost is fixed**, and has little to do with how many sessions are in the batch; the rest grows with the number of sessions and with each session's context. cesium's cost model is built this way: the time of a step is a fixed overhead plus terms proportional to the rows, the tokens, the tokens times their context length, and the bytes of state read. Part II chapter 4 shows how these terms are fitted online.

The same intuition explains why waiting a little before running is sometimes right. If another group of sessions will have its input in 10 milliseconds, paying the fixed overhead now for one session and again in 10 milliseconds for the rest costs more than waiting 10 milliseconds and letting them all pay it once. The condition is that waiting those 10 milliseconds makes no session late. cesium's scheduler calls this a hold; Part II chapter 4 covers it.

## 4 Kernels and launch overhead

### 4.1 The CPU hands the GPU its work

Every computation on a GPU is a **kernel**: a matrix multiplication, an attention, a normalization, each is a kernel. The CPU submits kernels to the GPU one by one, and each submission takes a few microseconds. A model with 24 layers and a dozen or so kernels a layer runs a few hundred kernels in a decode step, and submitting them alone takes a millisecond or two.

For a small model like Qwen2.5-0.5B, the GPU reads the weights in 0.3 ms but the CPU needs a millisecond or two to submit the kernels, so the GPU spends most of its time waiting for the CPU. Add the overhead of the Python interpreter itself, and a small model's decode is often **overhead-bound**, limited neither by compute nor by bandwidth. Horace He's [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) explains this three-way split, compute-bound, memory-bound and overhead-bound, best. To see for yourself where the time goes, GPU MODE's first lecture, [How to profile CUDA kernels in PyTorch](https://www.youtube.com/watch?v=LuhJEEJQgUM), shows how to find them with a profiler.

### 4.2 CUDA graphs

A **CUDA graph** records the whole sequence of kernels a step submits; after that, each step submits it once, and the GPU runs it in the recorded order. A few hundred submissions become one, and the overhead nearly disappears.

The price is that the recorded graph is fixed: the shapes of the tensors and their memory addresses are set. A batch of 3 sessions and a batch of 5 are two different graphs. So an engine picks a few batch sizes as buckets and records one graph a bucket; an actual batch is padded up to the nearest bucket, and the padding rows do useless work. cesium's buckets are `1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256` (`BUCKETS` in `python/cesium/graph.py`).

Padding has an effect on scheduling that is easy to miss: a batch that grows from 32 rows to 33 runs the graph of 48, and its time can jump by a third. A scheduler that assumes "one more row costs a little more" gets its estimate of the step wrong. In cesium, a stepper declares its buckets in its manifest (`position_rows`), and the scheduler estimates a step's time from the padded size.

## 5 Several things at once on one card

A GPU can have several **CUDA streams**. Each stream is a queue of kernels run in order, and kernels on different streams can run at the same time, each on part of the SMs.

This is useful in a pipeline of several models. Qwen3-Omni's code2wav turns speech codes into sound, dozens of frames at a time, and one of its steps can take much longer than one of the talker's. If it shared a queue with the talker, every talker step would wait for it to finish. cesium gives each device a worker (a thread with CUDA streams on every device). The steppers on one device share that worker by default and run one after another; a stepper whose manifest sets `own_worker` gets a worker of its own and runs beside the others. Today the steppers that turn codes into sound do: Qwen3-Omni's code2wav, Qwen2.5-Omni's token2wav, PersonaPlex's Mimi decoder and MiniCPM-o's waveform stepper. Only a stepper whose steps hold no arena pages can do this, for a reason that comes in Part II chapter 5: a page can be freed while a step that uses it is still in flight, and the other worker could then be given it.

## 6 Where the memory goes

A card's memory goes roughly to these:

1. **Weights**: 2 bytes a parameter in bf16; about 14 GB for a 7B model.
2. **The KV cache**: the formula of the last chapter, growing with each session's context.
3. **Other per-session state**: in a pipeline of several models, the hidden states passed between models; a diffusion model's latents; the recurrent state of a model with recurrent layers.
4. **Activations and workspaces**: the temporary tensors of a forward pass, and the kernels' workspaces.
5. **CUDA graphs**: each recorded graph keeps its static buffers.

An inference engine usually takes most of the memory at startup, in one go, and manages it itself. vLLM's parameter for this is `gpu_memory_utilization`; SGLang's is `mem_fraction_static`. cesium sets aside an **arena** on each device, by default 0.9 of the first device and 0.6 of the others, changed with `--gpu-memory-utilization`. The first three items are taken from the arena in pages; activations, workspaces and CUDA graphs use what is left outside it.

The last generation of multi-model engines does it another way: each model (each stage) starts an engine of its own, and each takes a fixed share of the memory. With Qwen3-Omni's three models on two cards, how much of one card the thinker takes, and how much of the other the talker and code2wav each take, all has to be configured before startup. Part II shows that cesium's "one arena a device, shared by every model" is a direct answer to this.

## 7 Several cards

When a model does not fit on one card, or one card is not fast enough, it runs on several. There are two common ways: **tensor parallelism** cuts each layer's matrices, each card computes a part, and the results are exchanged at the end of each layer; **pipeline parallelism** puts different layers on different cards.

A pipeline of several models has a more natural way: put different models on different cards. When cesium serves Qwen3-Omni on two cards, it puts the thinker on `cuda:0` and the talker and code2wav on `cuda:1`, and the thinker's hidden states cross to the talker. A step of a video model is so expensive that cesium also splits MiniMax-H3's transformer over several cards by sequence (sequence parallelism, chapter 4). Tensor parallelism of a language model, and several machines, cesium does not support yet.

## 8 Summary and quiz

### 8.1 Summary

A GPU's ratio of compute to bandwidth is about 300 FLOP/byte, and the roofline model uses that ratio to sort computations into memory-bound and compute-bound. The arithmetic intensity of decode is about the batch size, so it is memory-bound up to two or three hundred sessions; the lower bound of a step is "bytes of weights ÷ bandwidth", and a large part of a step's cost is fixed. A small model is also limited by kernel launch overhead, which CUDA graphs remove by recording fixed shapes, at the price of padding a batch up to a bucket. CUDA streams let one card run several things at once, and a stepper with long steps can have a worker of its own. The memory holds the weights, the KV cache, other per-session state, activations and graphs; cesium manages the first three with one arena a device.

### 8.2 Quiz

1. The A100's bf16 dense compute is about 312 TFLOPS and its HBM bandwidth about 2 TB/s. At how many FLOP/byte is its roofline's ridge?
2. A 7B model decodes on an H100. As the batch grows from 1 to 64, how does the time of a step change, roughly? Why?
3. Why does an MoE model read a different amount of weights with a small batch than with a large one?
4. What goes wrong if the CUDA graph buckets are only 1, 64 and 256?
5. Why can only a stepper that holds no arena pages have a worker of its own? (Hint: think about what happens when a session is cancelled midway.)
6. A card of 80 GB holds a 7B model, the arena takes 0.9, each session's KV is 112 KiB a token, and the average context is 2,000 tokens. About how many sessions fit at once?

## References

- [NVIDIA H100 Tensor Core GPU Datasheet](https://www.nvidia.com/en-us/data-center/h100/)
- [Roofline: An Insightful Visual Performance Model for Multicore Architectures (Williams et al., 2009)](https://dl.acm.org/doi/10.1145/1498765.1498785)
- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html)
- [CUDA Graphs, CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Dao et al., 2022)](https://arxiv.org/abs/2205.14135)
- [zero-to-sglang: GPUs](https://zero-to-sglang.datawhale.cc/ch/)
- [Modal: GPU Glossary](https://modal.com/gpu-glossary)
- [How To Scale Your Model: All About Rooflines (Google DeepMind)](https://jax-ml.github.io/scaling-book/roofline/)
- [GPU MODE Lecture 1: How to profile CUDA kernels in PyTorch (video)](https://www.youtube.com/watch?v=LuhJEEJQgUM)
