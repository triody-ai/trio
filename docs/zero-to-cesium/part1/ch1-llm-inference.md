# Chapter 1 LLM inference

cesium serves very different models: assistants that speak, full-duplex calls, video generation. Taken apart, though, almost all of them have an autoregressive Transformer as their backbone. Qwen3-Omni's thinker and talker are, and so is PersonaPlex's main model. So understanding real-time inference starts with understanding how a large language model (LLM) generates one token after another, and what an inference engine does to make that faster.

This chapter starts from tokens and the Transformer, goes through autoregressive generation, the KV cache, and prefill and decode, and then covers the core techniques of the last generation of engines: continuous batching, the paged KV cache and prefix caching. The last section points out the goal these techniques share, "as soon as possible", and explains why it is not enough. That question runs through the whole course.

## 1 Learning objectives

After this chapter you will be able to:

1. Say what the tokenizer, the embedding, attention, the MLP and the logits each do in one forward pass.
2. Explain why autoregressive generation needs a KV cache, and work out how many bytes of KV a model keeps for each token.
3. Tell the prefill and decode phases apart, and explain why their costs behave differently.
4. Say what problem each of continuous batching, the paged KV cache, prefix caching and chunked prefill solves.
5. Explain why "generate as soon as possible" and "deliver on time" are two different goals.

## 2 From text to logits

### 2.1 Tokens

A model does not read text; it reads integers. The tokenizer cuts a piece of text into fragments, and each fragment has a number in the vocabulary: that number is a token. Qwen2.5's vocabulary has over 150,000 tokens. A common English word is often one token, and so are most common Chinese characters and words.

A chat model adds one step: a chat template joins the turns of a conversation into one text, with special tokens between the roles, such as `<|im_start|>user`. What the model sees is always a sequence of integers.

### 2.2 One forward pass

A Transformer turns this sequence of integers into a probability distribution over the next token, always through the same steps:

1. **Embedding**: each token's number is looked up in a table and becomes a vector whose length is the model's hidden size; for Qwen2.5-0.5B it is 896.
2. **A stack of Transformer blocks**, each in two parts:
    - **Attention**: each position compares its query with the keys of all positions before it, and weights their values by the similarity. This is the only place where positions exchange information. Because a position sees only itself and the positions before it, this is called causal attention.
    - **MLP**: each position goes through a two-layer feed-forward network on its own, exchanging nothing with the others.

    Each part has a residual connection and a normalization. Qwen2.5-0.5B has 24 blocks.
3. **LM head**: the output of the last block is multiplied by a "hidden size × vocabulary size" matrix, which gives every token a score. These scores are the logits.

The query, key and value of attention are the same vector multiplied by three different weight matrices. To save memory, modern models often have fewer key and value heads than query heads, and several query heads share one key/value head. This is grouped-query attention (GQA). Qwen2.5-0.5B has 14 query heads and only 2 key/value heads.

If you have no intuition for attention yet, 3Blue1Brown's two animated videos, [Transformers, the tech behind LLMs](https://www.youtube.com/watch?v=wjZofJX0v4M) and [Attention in transformers, step-by-step](https://www.youtube.com/watch?v=eMlx5fFNoYc), make the rest of this chapter much easier to read.

### 2.3 Sampling

A softmax turns the logits into a probability distribution, and picking one token from it is sampling. The simplest way is greedy: take the most probable token. More common is random sampling with a temperature: the lower the temperature, the sharper the distribution and the steadier the output. Top-p or top-k is often added, so that the draw is only among the most probable tokens.

Random sampling needs random numbers. An inference engine has to decide where they come from: different on every run, or reproducible from a seed. This looks like a detail, but it matters once a session has to be rolled back and recomputed (Part II chapter 6): a recomputed token should be the same as the first time.

## 3 Autoregressive generation

### 3.1 One token at a time

One forward pass predicts only the next token. Generating an answer goes like this: send the prompt in and sample the first token; append it and run another forward pass to sample the second; and so on, until an end token is sampled or a length limit is reached. Each new token depends on all the tokens before it; this is **autoregression**.

So an answer of 500 tokens needs at least 500 forward passes, one after another; they cannot run in parallel. How fast generation is comes down to how fast one forward pass is.

### 3.2 Repeated work

The naive way sends the whole sequence into the model every time. But causal attention has a property: the output at position i depends only on the first i positions, and appending new tokens does not change it. So once the key and value of position i are computed, they never change. Recomputing them every time is pure waste, and the waste grows with the sequence: generating the n-th token recomputes n positions, so the total cost grows with the square of the length.

## 4 The KV cache

### 4.1 Keep the keys and values

The fix is direct: once a position's key and value are computed, store them in device memory. The next step computes the query, key and value of the new token only, and attention takes the new token's query together with all the keys and values in the store. This store is the **KV cache**. With it, each step processes one new position, and the cost grows linearly with the length.

<div align="center">
    <img src="./images/1-1-autoregressive-decoding-and-kv-cache.svg" alt="Autoregressive decoding and the KV cache" width="800">
<p><em>Figure 1. Autoregressive decoding and the KV cache</em></p>
</div>

The price is memory. The KV cache grows with the sequence, and the more sessions run at once, the more it takes. In an LLM server, nearly all the memory besides the weights goes to the KV cache, and it decides directly how many sessions can be served at once.

### 4.2 How large the KV cache is

The KV cache of one token can be worked out directly:

```text
KV bytes per token = 2 (K and V) × layers × KV heads × head dimension × bytes per number
```

For Qwen2.5-0.5B: 24 layers, 2 KV heads, 64 dimensions a head, and 2 bytes a number in bf16:

```text
2 × 24 × 2 × 64 × 2 = 12,288 bytes = 12 KiB / token
```

A conversation of 4,000 tokens takes about 47 MiB. For Orpheus-3B (the architecture of Llama 3.2 3B: 28 layers, 8 KV heads, 128 dimensions a head) it is 112 KiB a token, and the same conversation takes about 440 MiB. The value of GQA is plain here: the number of KV heads is a factor in the formula. kipply's [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) works out the parameters, the KV cache and the bytes each step reads and writes in the same way, and is a good model for this kind of estimate.

## 5 Prefill and decode

### 5.1 Two phases

With a KV cache, generation falls into two phases:

- **Prefill**: the whole prompt goes into the model at once; the KV of every position is computed and stored, and the logits of the first token come out. A prompt has hundreds or thousands of tokens, and they are computed in parallel in one forward pass.
- **Decode**: after that, each step sends one new token, reads the whole cache, and computes the next token.

The two phases do the same computation; they differ only in how many positions one pass processes. cesium says it plainly: prefill is just a step over n tokens. Whether a prompt runs in one step or is cut into chunks run over several steps is the scheduler's choice.

### 5.2 Different bottlenecks

One forward pass reads all of the model's weights from device memory once. Prefill processes thousands of positions at once, so each weight read is used in thousands of multiply-adds: the compute units are the bottleneck, and the pass is **compute-bound**. Decode has one position a step: it reads the whole model's weights and does very little computation with them, and spends most of its time waiting for memory to deliver the data. It is **memory-bound**.

This difference sets the direction of almost every inference optimization. Since decode is limited by reading the weights, letting many sessions share one read of the weights, which is **batching**, gives throughput almost for free. Chapter 2 turns this into numbers with the roofline model.

## 6 Four core techniques of the last generation

### 6.1 Continuous batching

The earliest batching was static: gather a batch of requests, run them all to the end, then gather the next batch. The trouble is that answers in a batch have different lengths: the slots that finish first wait idle for the longest one, and a new request waits for the whole batch to end before it can come in.

**Continuous batching** shrinks the unit of batching from a batch of requests to a step: every step decides afresh who is in the batch; a session that has finished leaves at once, and a new session joins at once. The idea comes from the "iteration-level scheduling" of the Orca paper and is now standard in every inference engine. Anyscale's [How continuous batching enables 23x throughput in LLM inference while reducing p50 latency](https://www.anyscale.com/blog/continuous-batching-llm-inference) compares static and continuous batching with measured numbers. It also brings in a new role: every step, something has to decide what runs next, and that is the **scheduler**.

<div align="center">
    <img src="./images/1-2-static-and-continuous-batching.svg" alt="Static and continuous batching" width="800">
<p><em>Figure 2. Static and continuous batching</em></p>
</div>

### 6.2 The paged KV cache

When sessions come and go at any step, managing the KV cache's memory becomes a problem. If each session is given a contiguous stretch of memory sized for the longest possible answer, most of it is wasted: how long an answer will be is not known in advance, so the stretch has to be generous.

vLLM's **PagedAttention** borrows virtual memory from operating systems. The KV cache is cut into blocks of a fixed size (pages), each holding the KV of a few tokens. Each session has a page table that records which page holds each of its blocks. Pages are allocated as they are needed and given back when the session is done, and the attention kernel follows the page table to read the scattered pages. The only waste left is the unfilled part of each session's last page, so the same memory holds far more sessions. The vLLM team's [blog post](https://blog.vllm.ai/2023/06/20/vllm.html) and the talk Anyscale published, [Fast LLM Serving with vLLM and PagedAttention](https://www.youtube.com/watch?v=5ZlavKF_98U), explain where this design came from.

<div align="center">
    <img src="./images/1-3-paged-kv-cache.svg" alt="Paged KV cache" width="800">
<p><em>Figure 3. Paged KV cache</em></p>
</div>

### 6.3 Prefix caching

Many requests begin the same way: the same system prompt, the same document, the earlier turns of a conversation. The KV of these prefixes needs computing only once. **Prefix caching** lets a new session reuse pages already computed and compute only what differs. SGLang organizes the prefixes in a radix tree (RadixAttention; see LMSYS's [Fast and Expressive LLM Inference with RadixAttention and SGLang](https://lmsys.org/blog/2024-01-17-sglang/)); vLLM hashes each full page by its content, and pages with the same content point to the same storage. Both do the same thing: a page can be shared by several sessions, so it needs a reference count, and when memory runs short, cached pages nobody is using are evicted, least recently used first.

### 6.4 Chunked prefill

The prefill of a very long prompt can take hundreds of milliseconds in one step. If it shares a step with other sessions' decode, the sessions that are generating wait hundreds of milliseconds more for that step, and the user sees the output stall. **Chunked prefill** cuts a long prompt into chunks of a fixed size and runs one chunk a step, mixed with decode, so that every step takes about as long as the last. The technique comes from Sarathi-Serve. The other route is to put prefill and decode on different machines, which is called prefill-decode disaggregation (DistServe, Mooncake).

To see these four techniques together in one real engine, Aleksa Gordić's long article [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://www.aleksagordic.com/blog/vllm) follows a request through the scheduler, paging, prefix caching and chunked prefill. Lilian Weng's [Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/) surveys the model side: distillation, quantization, pruning, sparsity and cheaper attention.

## 7 "As soon as possible" and "on time"

Look back at these four techniques: they optimize the same goal, generating text **as soon as possible** within the limits of memory and compute. The measures are about speed too: how soon the first token arrives (TTFT), how soon each later token arrives (TPOT), and how many tokens are generated a second in all (throughput).

For a chat window, this goal is right. Text is shown as soon as it arrives, the sooner the better, and the reader sets the pace of reading.

Sound is different. A 24 kHz voice is consumed by the player at 24,000 samples a second, no more and no less. If the sound for 100 ms is ready only at 120 ms, the player can only play silence for those 20 ms. But if it is ready at 10 ms, being 90 ms early is of no use at all: it just waits in the buffer. For sound, what matters is not "as soon as possible" but "on time": every piece arrives before it is played, and arriving earlier than that is worth nothing more.

A scheduler that only knows "as soon as possible" makes two kinds of mistakes when there is sound. It keeps a session that is far ahead of its playback in the batch while a session about to stutter waits in line. And it cannot see that "if this step is late, someone hears silence", because it does not know there is a player consuming at 24 kHz at all. The next chapters cover the inference of speech, video and robots. You will find that "on time" is what all of them need, and that is where cesium's design starts.

## 8 Summary and quiz

### 8.1 Summary

One forward pass turns tokens into a distribution over the next token: embedding, a stack of attention and MLP blocks, the LM head. Autoregressive generation produces one token at a time; the KV cache keeps every position's key and value to avoid recomputing them, at the price of memory that grows with the length. Generation has a prefill phase and a decode phase: the first processes the whole prompt at once and is compute-bound; the second processes one token a step and is memory-bound, so batching gives throughput almost for free. The core techniques of the last generation of engines, continuous batching, the paged KV cache, prefix caching and chunked prefill, all optimize "as soon as possible". Sound, video and actions have clocks, and what they need is "on time": that is the question the next generation of engines has to answer.

### 8.2 Quiz

1. Which property of causal attention makes the KV cache possible?
2. A model has 32 layers, 8 KV heads and 128 dimensions a head, and keeps its KV in bf16. How much memory does a conversation of 8,000 tokens take?
3. Why does batching in the decode phase add almost nothing to the time of a step, while in the prefill phase it does?
4. A paged KV cache brings the waste down to "the unfilled part of each session's last page". What happens if the pages are very large? Very small?
5. Why does prefix caching need reference counts?
6. Give an example of how a scheduler that generates "as soon as possible" goes wrong when the output is sound.

## References

- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762)
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (Ainslie et al., 2023)](https://arxiv.org/abs/2305.13245)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI 2022)](https://www.usenix.org/conference/osdi22/presentation/yu)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP 2023)](https://arxiv.org/abs/2309.06180)
- [SGLang: Efficient Execution of Structured Language Model Programs (NeurIPS 2024)](https://arxiv.org/abs/2312.07104)
- [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve (OSDI 2024)](https://arxiv.org/abs/2403.02310)
- [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving (OSDI 2024)](https://arxiv.org/abs/2401.09670)
- [zero-to-sglang: the chapters on LLMs, inference and the KV cache](https://zero-to-sglang.datawhale.cc/ch/)
- [3Blue1Brown: Transformers, the tech behind LLMs (video)](https://www.youtube.com/watch?v=wjZofJX0v4M)
- [3Blue1Brown: Attention in transformers, step-by-step (video)](https://www.youtube.com/watch?v=eMlx5fFNoYc)
- [kipply: Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/)
- [Anyscale: How continuous batching enables 23x throughput in LLM inference while reducing p50 latency](https://www.anyscale.com/blog/continuous-batching-llm-inference)
- [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention (vLLM blog, 2023)](https://blog.vllm.ai/2023/06/20/vllm.html)
- [Fast LLM Serving with vLLM and PagedAttention (Anyscale, video)](https://www.youtube.com/watch?v=5ZlavKF_98U)
- [Fast and Expressive LLM Inference with RadixAttention and SGLang (LMSYS blog, 2024)](https://lmsys.org/blog/2024-01-17-sglang/)
- [Aleksa Gordić: Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://www.aleksagordic.com/blog/vllm)
- [Lilian Weng: Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/)
