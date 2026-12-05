# Realtime-Venus's memory: the window is served, the archive is not

Realtime-Venus-Omni's `memory_adapter` does two things.  cesium serves the first, token for token
(`sliding_elements`, `tests/models/test_minicpm_o_venus.py`); this note is the evidence for leaving out the second
for now, and the design if it is wanted.  Paths below are in the checkpoint
(`inclusionAI/Realtime-Venus`, `Realtime-Venus-Omni/memory_adapter/`) and in the vendor's repository
(`demos/`), as of snapshot a1d95d3 and commit e53ae8d.

## The window

`omni_memory/duplex/engine/config.py:33` `online_context_seconds = 120`; `model_adapter.py:611`
`enforce_online_context_window` drops the oldest unit of any kind once the newest second is 120 past the oldest
kept, and moves the keys after it down (`utils.py`, `realign_rotary_suffix`).  This is what cesium now does.

## The archive

- Kept: a unit leaving the window is archived with its KV and its frame's visual embeddings
  (`duplex/engine/memory.py:203-235`, `add_unit`, `keep_after_hot_window`), for `archive_retention_seconds`
  (`memory.py:127`, default 1800; `config.py:38`), on the card (`config.py:40`, `kv_archive_device = "cuda"`),
  with no budget unless one is set (`config.py:39`, `:41`).  Expired by time at `pipeline.py:445`.
- The demo sets retention to 40 minutes: `demos/model/adapter.py:802` `model.use_memory(memory_minutes)`, which
  `memory_adapter/model_adapter.py:48-55` turns into `{"duplex": {"archive": {"retention_seconds": ...}}}`.
- Read only for a question: `duplex/runtime.py:146-170`, `streaming_prefill` routes a non-empty `text_list` to
  Memory as a question (`submit_question`, `:238`).  It scores archived and recent units against the question
  (`memory.py:269-335`, `select`: relevance from visual embeddings, then novelty; a pool of 128, the best 64,
  `config.py:35-36`) and answers on a branch: the prompt, the chosen units re-rotated to sit after it
  (`duplex/engine/model_adapter.py:668`, `_assemble_branch_cache`), and the question.  The live call goes on.
- What the demo exercises: none of it.  Results reach the model through `self._official.streaming_prefill`
  (`demos/model/adapter.py:440`, `:600`), which bypasses Memory, and media through `self._model` (`:618`);
  nothing in `demos/` calls `submit_question` or sends `text_list` to Memory.  The demo pays for the archive and
  never reads it.
- What it costs: the backbone's KV is 144 KiB a position (36 layers, 8 KV heads of 128, bf16, keys and
  values).  A unit is about 80 positions with a frame (64 of the frame, the second's audio, what is said), so
  40 minutes is 2400 × 80 × 144 KiB ≈ 27 GiB a call, on top of the window's 1.8 GB.  Three calls fill an H200.

## If it is wanted: cesium's design

- Archived pages are pages: a stretch that leaves the window is not freed but handed to an archive of the
  session's, in the arena, under a retention (seconds of the session's clock) after which it is freed.  The door
  counts it: a session that keeps an archive books `retention × positions a second × page bytes` at admission,
  so a call is refused rather than run out of memory forty minutes in.  No rotation on archiving; the keys keep
  the positions they had, and are re-rotated when read.
- A question is a client's text (`/v1/realtime` `conversation.item.create` with text, or `calls.py`'s errand
  text) and starts a branch: a node of its own, whose context is the prompt's pages (shared, as the prefix
  cache shares them) followed by copies of the top-k archived stretches, moved to sit after the prompt as
  `forget` moves them now, then the question.  The scoring (visual embeddings against the question's tokens)
  is a stepper's step, run where the scheduler puts it; the branch's answer is a stream of the session's.
- Held to the vendor the same way: a tiny random model, a short retention, a question, the vendor's
  `select` and `_assemble_branch_cache`, token for token.
- Not before a client asks questions of a long call: until then it costs fifteen times the window's memory
  for nothing the demo reads.
