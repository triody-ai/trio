# Chapter 5 Pages and memory

Chapter 2 described the shape of the arena: one arena per device, cut into chunks, chunks cut into pages, a reference count on every page, and an index by content inside the arena. This chapter follows a page through its life: who asks for pages and when, how another session finds a page and shares it, and when it goes back. It also covers what the scheduler does when memory runs out, and how it chooses between waiting, preempting and giving up.

The subject of this chapter is not a model but a rule: **a stepper never allocates device memory itself**. All device memory comes from the arena, so the scheduler sees all of it and can decide about all of it.

## 1 Learning objectives

After this chapter you will be able to:

1. Say how large the arena is, and what is left outside it.
2. List the four kinds of memory a stepper takes from the arena, and when it takes each.
3. Explain how the prefix cache publishes, looks up and evicts, which steppers do not use it, and why.
4. Name the moments a page goes back to the arena.
5. Describe the scheduler's three responses when memory runs out, and which sessions cannot be preempted.
6. Explain why the door works out the memory of a session the world is still feeding before it opens it.
7. Compare how vLLM, SGLang and the two omni systems divide device memory.

## 2 How large the arena is

### 2.1 A share of a device

`--gpu-memory-utilization` (also written `--memory`) gives each device a fraction; `cesium serve` defaults to 0.9 for the first device and 0.6 for the rest. The arena's size in bytes is (`arena_bytes` in `arena.py`):

```text
arena = whole device × fraction - what is already taken
```

What is already taken includes this process's CUDA context and memory other processes hold. The size can also be given in bytes (`8G`). On a CPU there is no whole device, and a fraction is taken of 8 GiB.

The memory left outside the arena is for what the arena does not manage: the activations of a step, the memory pools of CUDA graphs, and the workspaces of cuBLAS and Triton. The first device usually holds the thinker, and most of its memory is the thinker's weights and KV, so it gets 0.9. The other devices hold small models such as the talker and the vocoder, whose CUDA graphs and activations take a larger share, so they get 0.6. The fraction is still a knob to tune by hand, but there is one of it, and it says how much to leave outside the arena, not how much each model gets.

### 2.2 The size of a chunk

The chunk size is fixed when the engine starts (`chunk_for`). It is the smallest whole number of the largest page that is at least 2 MiB, where the largest page is the largest KV page or resident-state page of all the steppers. A page never spans two chunks, so a chunk must hold the largest page. A chunk holds whole pages of one class, and what is left at its end belongs to nobody, so the chunk is cut to fit the largest page exactly. An 8B decoder with KV pages of 2.25 MiB gets 2.25 MiB chunks. Rounding up to a power of two, as cesium used to, would give it 4 MiB chunks, and nearly half the arena behind its KV would lie empty.

### 2.3 Weights come first

At `bind`, each stepper first works out how many bytes its weights take, asks the arena for a contiguous run of chunks and pins it (`reserve`), then carves each weight tensor out of that run in turn, aligned to 256 bytes. If the weights do not fit, cesium fails at startup and says to give the arena a larger fraction, or to give the model a second device.

Once every model's weights are pinned, the remaining chunks are pages shared by all models and all sessions. No model's KV has a limit set in advance.

## 3 What a stepper takes

### 3.1 Four kinds of memory

| Memory | Page class | What a page holds | Who takes it, and when |
|---|---|---|---|
| Weights | none (a pinned run of chunks) | contiguous tensors | the stepper itself, at `bind` |
| KV | `{name}.kv` | the KV of `tokens_per_page` positions | the scheduler, when it packs a batch, for the positions the step writes |
| Resident state | `{name}.state` | a node's recurrent state or latents | the scheduler, at the node's first step |
| Emitted pages | `{name}.emit` | one vector handed downstream | the scheduler, when it packs a batch, with the step |

`Engine.add` creates the page classes from the manifest when it registers a stepper: a `kv_page_bytes` gives a KV class, a `state_pages` gives a state class, and an `emit` gives an emit class. Some real examples:

- Qwen3.5's linear-attention layers keep recurrent state, and its manifest says `state_pages=(state_bytes, 1)`: one page of state per node.
- A DiT's latents are resident state too, `state_pages=(latent_bytes, 1)`. All the denoising steps rewrite that one page.
- Qwen3-Omni's thinker says `emit=talker hidden size × bytes per number`: each position hands the talker one vector, one page each.
- PersonaPlex's `mimi_enc` is a window that emits pages too: the codes the microphone's frame is encoded to, one page per frame.
- MiniCPM-o's backbone emits the vectors its speech decoder reads, and its microphone encoder (`hear`) emits the encoded audio; a step of it may emit more pages than it has positions (`emit_beside`), for the camera frame that came during that second of microphone.

### 3.2 Why a stepper does not allocate

In `step`, a stepper is given page numbers, not tensors. At `bind` it gets one view of each page class (`arena.pages(class, shape, dtype)`), shaped `[chunks, pages per chunk, *page shape]`; page p is `view[p // pages per chunk, p % pages per chunk]`. The attention kernel reads and writes KV by page number, exactly as PagedAttention does.

The rule buys three things:

1. **The scheduler sees all device memory.** Preemption, admission and the prefix cache all need to know who holds memory. If a stepper called `torch.empty` for some state inside `step`, the scheduler would not know it exists: it could not free it when preempting, nor count it when admitting.
2. **Memory flows between models.** When a page class runs out of pages, it takes a chunk from the free chunks; when every page of a chunk has come back, the chunk can go to another class (`reclaim`, done only when an allocation fails).
3. **A step is just a list of numbers.** Page numbers are integers, and a batch handed to a worker is a few hundred bytes of step descriptions. The same holds when the worker is another process (`Engine(processes=True)`): the scheduler never touches the bytes; the accounts are in the arena, the memory is in the worker.

### 3.3 Pages are taken when a batch is packed

KV pages are not all taken when a session opens. They are taken when a batch is packed, for the positions that step writes: a node that already has k pages and computes up to position `end` in this step is topped up to `ceil(end / tokens_per_page)` pages. Emitted pages work the same way: as many pages as the step will produce positions, plus the manifest's `emit_extra` for an autoregressive step or `emit_beside` for a window.

This is **admission at packing time**: a step enters the batch only if it got its pages, and if it cannot get them, it stays out. What happens then is section 6.

If a step is packed and then pushed out again (because the batch went over budget, for example), its pages go back at once (`unstep`). So "has its pages" and "is in the batch" are always true together or false together.

### 3.4 Pages across devices

With several devices, all the arenas share one allocator, and each page class lives on one device. A stepper can read a page class on another device: Qwen3-Omni's talker reads the vectors the thinker emits.

The server puts the thinker's emit class on the talker's device (`emit_device` in `Engine.add`). When the thinker writes those vectors, it writes them straight onto the talker's device, which is the only copy; each step of the talker then reads them locally. A page is read in the process of its device, so this works while the devices' workers are threads of one process.

## 4 The prefix cache

Chapter 2 described the shape of the index: one hash per page, each hash chained to the one before, the chain starting from the stepper's name and the node's cond. This section shows how the scheduler uses it.

<div align="center">
    <img src="./images/5-1-arena.svg" alt="The arena: chunks, page classes and the index" width="800">
<p><em>Figure 1. The arena: chunks, page classes and the index</em></p>
</div>

### 4.1 Publishing

After every step, the scheduler checks whether the node has newly filled pages: the number of positions computed divided by positions per page is the number of full pages. Each newly full page is entered in the index under its hash (`insert`), and the index takes a reference on that page itself.

This is not only for the prompt. Each time a node that reads no stream says a token, the scheduler extends its hash chain with it, so what the node says is published too once it fills a page. Two things follow. In a multi-turn conversation, the next turn's prompt contains the last answer and hits the cache. And a preempted session that starts over finds the KV of what it had already said.

There are three cases where nothing is published:

- The stepper keeps resident state (`state_pages`). KV can be found in the cache, recurrent state cannot: if the prefix were skipped, the state would be wrong.
- The stepper emits pages (`emit`). Every position of the thinker hands the talker a vector; if the prefix were skipped, those vectors would be missing.
- The node's window has moved (a sliding window, see section 5). Its pages no longer start from position 0, and they no longer match their hashes.

### 4.2 Lookup

Before a node's first step, the scheduler walks its hash chain and looks each page up in the index (`resume`). For each page it finds, it takes a reference (`share`) and puts the page in the node's page table; at the first miss it stops. It then sets the node's count of computed positions to the positions found, but at most the prompt length less one: the last token is always computed again, because sampling needs its logits.

The condition for lookup is the same as for publishing: a stepper with resident state or emitted pages does not look up. A node that reads a stream does: its prompt is positions like any other, and if a PersonaPlex call has the same voice and persona as the one before, the KV of that prompt is found in the cache.

The hash covers the prompt only up to its first `-1`. A `-1` is a placeholder whose content comes from the stream the node reads (pages from an audio encoder, for example); the token does not say what it is, so the KV from there on cannot be named by tokens. In the same way, when a node's cond is pages (rather than tokens or bytes), it is named by the moment it arrived: nobody can say what the pages contain, and naming them so guarantees nobody else uses them by mistake.

### 4.3 Eviction

Index entries are kept in order of last use. When an allocation runs short (`alloc_or_evict`), entries are evicted from the least recently used on, until there is enough or nothing is left to evict. Only one kind of entry can be evicted: one whose every page has a reference count of 1, which means nobody but the index is using it.

So the cache only takes pages nobody wants. Until someone needs them, they stay in the index; when someone does, they are the first to be given up. When pages are allocated, no session goes without because of the cache.

### 4.4 Against the prefix caches of vLLM and SGLang

cesium's prefix cache is the same kind of design as vLLM's: a hash per full block, each hash chained to its parent, only full blocks cached, LRU eviction. vLLM's hash also includes the LoRA, the hashes of multimodal inputs and a cache salt; cesium's chain starts from the stepper's name and the node's cond, to the same effect: different models and different voices never share a page. SGLang organises the KV of all requests by token in a radix tree and orders requests by longest prefix match to raise the hit rate. cesium does not order by hit rate: its order is set by deadlines (Chapter 4).

## 5 When pages go back

A page goes back to the free list only when its reference count reaches zero. These are the moments a reference is dropped:

| Moment | What goes back |
|---|---|
| A node is done | all its KV and state pages; pages entered in the index still have the index's reference and stay in the cache |
| A sliding window moves past a page | the KV pages wholly before the window (but the prompt's, where the manifest says `keep_prompt`) |
| Every reader of a stream of pages has read an element | that element's pages (`drop_behind` in Chapter 2) |
| A step was given emit pages and did not use them all | the unused ones (`give_back`); all of them if the step's output is refused |
| A step did not make it into the batch | the pages it took for that step (`unstep`) |
| A truncation | the pages of the positions after the truncation point (Chapter 6) |
| A session ends or is cancelled | every node's pages, and the pages of the elements left in each stream |

The sliding window deserves a word more. PersonaPlex's language model attends only to the last `context` positions (the manifest's `sliding_window`). A call can last a long time, but its KV is never much more than one window: after each step the scheduler gives back the pages wholly before the window and moves the node's start, `base`, forward. MiniCPM-o's backbone keeps a window too, and also says `keep_prompt`: the pages of its prompt (who it is, the voice it answers in) stay at the front of the page table when the window moves past them, so a call that outlasts its window still has what it was told. Either way a call's memory has a bound, and the door in section 7 counts on that bound.

## 6 When memory runs out

When a step needs pages and the arena cannot give them (even after evicting the cache), the scheduler has three cases.

### 6.1 A newcomer: it waits

If the node has not started (its count of computed positions is 0), the step stays out of the batch and is tried again next round. A new session's prompt starts after others give pages back. Window and denoising nodes that cannot get pages do the same: they only wait.

### 6.2 A running node: it preempts another session

The node is already running and cannot grow. If it waited too, every running session might end up waiting for another to give pages back, and none would. So the scheduler preempts a session: among the other sessions it picks **the most recently admitted** one that can start over and has computed something, gives back all its KV and state pages, and resets its count of computed positions to zero (`forget`). It later starts again from its prompt, and the full pages it published are still in the index, so most of its KV is found again.

This is what vLLM V1 does: it preempts the most recently admitted running request and recomputes it later. SGLang, when KV runs short, also retracts some decoding requests to recompute them.

### 6.3 A node that cannot start over: failure

One kind of node cannot start over: **a node that reads pages**. Qwen3-Omni's talker reads the vectors the thinker emits; PersonaPlex's language model reads the pages the microphone is encoded to. Those pages go back once they are read, and would be gone on a restart. So a session with such a node is never preempted.

If there is no session to preempt, the session that cannot grow fails itself with `out of memory`, and all its pages go back. Better to fail one session than to leave every running session spinning in place.

vLLM-Omni met the same problem and came to the same answer: its Qwen3-Omni talker sets `recompute_preemption` to `fail`, and the reason in the code is that replaying the prompt cannot rebuild the intermediate state it had computed (`last_talker_hidden` and others). The difference is where the answer comes from. vLLM-Omni writes a flag in one stage's configuration; cesium derives it from the data structures: a node that reads pages cannot start over, and nobody has to remember to set anything.

## 7 The door: a session the world feeds is counted first

The rules of section 6 are enough for an answer: its input is all there from the start, starting tens of milliseconds late does no harm, and if it is preempted it finds its KV in the cache again.

A call is different. A frame of microphone arrives every 80 ms, and when it arrives there must be a page for it; the call's nodes read pages and cannot be preempted; if one cannot grow, it can only fail, or force another call to fail. So for a session **the world is still feeding** (a stream the client gives is still open), the door does a sum before opening it (`owed`): for all the sessions already open plus the new one, **how many more pages they may still take at most**, and whether the arena can give that many now.

"How many more at most" is counted only for memory with a bound:

- KV with a sliding window: the pages of a window of positions (with the prompt beside it, to the page it ends in, where the manifest says `keep_prompt`; and a chunk of prompt more when the prompt is longer than the window), plus one page, less the pages already held.
- Resident state: the pages the manifest says, less those already held.
- Emitted pages: as many pages as the buffer of the stream it writes them on.

A node that keeps every position has no bound and is not counted. When the arena answers whether it can give the pages, it evicts no cache and reclaims no chunk, so it would rather say no.

If it cannot, the door refuses with `memory` and the client gets a 503. The sum at the door guarantees this: a session the door lets in never runs short of pages because of another session.

## 8 Compared: how earlier engines divide memory

| | vLLM / SGLang | vLLM-Omni / SGLang-Omni | cesium |
|---|---|---|---|
| Division | one fraction per model (`gpu_memory_utilization`, `mem_fraction_static`); what is left after the weights goes to KV | one fraction per stage (`gpu_memory_utilization`, `gpu_memory_fraction`); the fractions of the stages on one device add up to at most 1 | one arena per device; nothing is divided between models, memory flows as needed |
| Other kinds of state | state other than KV (recurrent state and so on) is kept in groups by dedicated managers | each stage keeps its own engine's | one page class per kind of state, in the same chunks |
| Prefix cache | vLLM: chained hashes of full blocks, LRU; SGLang: radix tree, LRU, requests ordered by hits | each stage its own | chained hashes of full pages, LRU, the chain starting from the stepper and the cond |
| Out of memory | preempt the most recently admitted, recompute (SGLang retracts decoding requests) | as the underlying engine; vLLM-Omni's talker is set to fail at once | preempt the most recently admitted session that can start over; sessions that read pages are never preempted |
| Sessions the world feeds | not told apart | refused by capacity such as a number of sessions | the door counts the most pages every session may still take, first |
| Data between models | not applicable | connectors: vLLM-Omni uses host shared memory by default; SGLang-Omni uses CUDA IPC on one machine | references to pages; across devices the writer writes straight onto the reader's device, one copy |

Two points about this table. First, "one arena manages different kinds of state" is not in itself unique to cesium: vLLM has a KV manager for the state of hybrid models, and vLLM-Omni is working on paged KV shared by AR and DiT. What differs in cesium is the scope: one process, one scheduler, every state of every model in one set of accounts. The door's memory sum, preemption across models and the derivation that the talker cannot be preempted all depend on that.

Second, there are things cesium does not do yet. How much memory to leave outside the arena is still a fraction tuned by hand. "A stepper never allocates" also has exceptions: PersonaPlex's Mimi codec still runs as kyutai published it, a slot per call, its streaming state in its own object and not in pages, and MiniCPM-o's microphone encoder and its vocoder keep per-call state the same way. Such a stepper says how many slots it has (`Manifest.slots`), and the door lets in no more sessions than the fewest slots of the engine's steppers, so one session too many is refused at the door (`sessions`) rather than failing at the step that finds no slot. Sharing pages between processes (each device's arena exported once over CUDA IPC) is still to come; for now a page can only be read in the process of its own device.

## 9 Summary and exercises

### 9.1 Summary

The arena is a share of a device: the fraction less what is already taken, with room left outside for activations and CUDA graphs. A chunk is the smallest whole number of the largest page that is at least 2 MiB. Weights are pinned as contiguous runs of chunks at `bind`, and the remaining chunks are shared by all models. A stepper never allocates: KV, resident state and emitted pages are all handed out by the scheduler as it packs a batch, and a step enters the batch only once it has its pages. The prefix cache falls out of reference counts and the index: full pages are published, the hash chain is looked up before the first step, the last token is always computed again, and only entries nobody else uses are evicted; steppers with resident state or emitted pages do not use it. Pages go back when a node is done, when a window moves, when an element has been read, when a step does not use them or does not make it into the batch, on truncation, and when a session ends. When memory runs out, a newcomer waits, a running node preempts the most recently admitted session that can start over, and if there is none it fails itself; a node that reads pages cannot start over, so it is never preempted. A session the world feeds can neither wait nor be preempted, so before opening it the door counts the most pages every session may still take.

### 9.2 Exercises

1. An 80 GB device already has 4 GB taken by other processes before the server starts, with `--gpu-memory-utilization 0.9`. How large is the arena?
2. An engine has two steppers whose KV pages are 1.5 MiB and 3 MiB. What is the chunk size? How many pages of each class does a chunk hold?
3. A stepper calls `torch.empty` in `step` to allocate recurrent state for each session, and it works. What does it break?
4. Two sessions' prompts are both 20 tokens, the first 16 the same, with 4 positions a page. The first session has finished. At which position does the second session's first step start computing? How many pages does it share with the first?
5. Why does Qwen3-Omni's thinker not use the prefix cache?
6. A running session needs a page and the arena cannot give one. There is also a plain text answer admitted later, and a Qwen3-Omni answer admitted later. What does the scheduler do?
7. Why does the door count memory only for sessions the world feeds? Why is a node that keeps every position not counted?

## References

- [Efficient Memory Management for Large Language Model Serving with PagedAttention (Kwon et al., SOSP 2023)](https://arxiv.org/abs/2309.06180)
- [SGLang: Efficient Execution of Structured Language Model Programs (Zheng et al., NeurIPS 2024)](https://arxiv.org/abs/2312.07104)
- [vLLM design docs: Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html)
- [Fast and Expressive LLM Inference with RadixAttention and SGLang (LMSYS blog, 2024)](https://lmsys.org/blog/2024-01-17-sglang/)
- [The Slab Allocator: An Object-Caching Kernel Memory Allocator (Bonwick, USENIX Summer 1994)](https://www.usenix.org/legacy/publications/library/proceedings/bos94/bonwick.html)
- [The Page section of cesium's `docs/DESIGN.md`](https://github.com/justkyriecai/cesium/blob/main/docs/DESIGN.md)
