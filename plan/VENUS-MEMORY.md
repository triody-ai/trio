# Realtime-Venus's memory: what is kept, where, and how a question reads it

Realtime-Venus-Omni's `memory_adapter` does two things.  cesium serves the first, token for token
(`sliding_elements`, `tests/models/test_minicpm_o_venus.py`): a call keeps its last 120 seconds.  The second,
an archive of what left the window and questions asked of it, is served with `cesium serve --remember SECONDS`
and off unless said.  This note is the evidence for how, and for the default.  Paths below are in the checkpoint
(`inclusionAI/Realtime-Venus`, `Realtime-Venus-Omni/memory_adapter/`) as of snapshot a1d95d3.

## What the vendor does

- Kept: every unit, with its KV and its frame's visual embeddings, past the window (`duplex/engine/memory.py`,
  `add_unit`), on the card (`kv_archive_device = "cuda"`), for the demo's 40 minutes (`use_memory(40)`).  A unit
  past the last four frames is kept only if its frame differs enough from the one before (`pcost.py`).
- Read only for a question (`duplex/runtime.py:146-170`: a non-empty `text_list`).  It scores the archived units
  with a frame against the question's token embeddings (`select_from_view`: MAD-weighted top-1 late interaction,
  a pool of 128, then half relevance and half novelty, the best 96 of `omni_memory/config.py`, not the 64 of
  the engine's own defaults), adds every unit since the fourth frame from the end and the audio of the second
  either side of each chosen one (`audio_context.py`), and answers on a branch: the system prompt's cache, the
  chosen units' KV re-rotated to sit after it (`_assemble_branch_cache`), the question as a unit of its own
  (`streaming_prefill(text_list=[question])`), and the media that comes after, through a clone of the call's
  audio encoder state (`capture_input_audio_state(clone=True)`).  The live call goes on, its output suppressed
  while the answer runs (`proactive_output = "pause_during_answer"`).
- The demo itself never asks one.

## What each choice costs

The backbone's KV is 144 KiB a position (36 layers, 8 KV heads of 128, bf16, keys and values).  A second with
the camera on is about 81 positions (measured: a call's window holds 9.75k positions for 120 s): 66 of the
frame, 10 of the ear, what was said.  What the backbone read of it is 76 vectors of 4096, 608 KiB.

| What is kept | Bytes a call a second | 40 minutes a call | 47 calls (an H200's) |
|---|---|---|---|
| KV of every unit | 11.4 MiB | 26.7 GiB | 1.25 TiB |
| what was read and said | 0.6 MiB | 1.4 GiB | 67 GiB |
| the raw camera and microphone | ~0.1 MiB (JPEG, PCM16) | ~0.3 GiB | ~14 GiB |

- KV on the card leaves room for four calls an H200 (the vendor's design); on the host, a TiB and more of
  pinned memory for a card's calls.  Neither is a card's worth of calls.
- What was read is a twentieth of it, and needs only the backbone to compute the KV again: no ear, no eye.  The
  raw inputs are smaller still but need the ear and the eye run again for every recalled second (and the ear's
  state is a function of all the call before it, so a second's vectors cannot be made again alone).
- So: what was read and said, in pinned host memory; nothing of it on the card, so the door counts nothing for
  it.  A question recalls (scoring on the card, from host memory) and computes the KV of what it recalls as a
  prompt, the branch's own, counted by the door as any session's.

How a question reads it, per question, for the ~100 seconds (~8.1k positions) the vendor recalls:

- Reading kept KV: 1.14 GiB from the host, some tens of milliseconds at a card's copy rate.  Only if KV were kept: ruled
  out above.
- Computing it again: one prompt of ~8.1k positions on the backbone, about 130 TFLOP, run by the scheduler
  between the beats of the other calls.

## Measured

Pending (`scripts/minicpm_o_calls.py --remember 2400 --ask 60`, camera calls at 8, 24 and 40, against the same
without; and recall alone over 360, 1200 and 2400 seconds kept).

## The default

Off, as the vendor's demo leaves it, until the measurement above says a card keeps as many calls with it on.
The switch and its cost are in `docs/cookbook/realtime-venus.md`.

## Held to the vendor

- Which seconds are recalled: `memory.Memory` against the vendor's own `OmniLongTermMemory` and
  `select_audio_neighbours`, imported from the checkpoint, over 600 seconds with a frame every second and every
  third (`tests/models/test_minicpm_o_memory.py`): the same units in the same order.
- What a second is: what the vendor's loop fed the backbone of it, vector for vector, and the branch's answer is
  that loop's over the same positions, token for token, the ear forked as the vendor clones it
  (`test_a_question_is_answered_on_a_branch_of_what_the_call_recalls_as_the_vendors_loop_reads_it`).
- Where it differs, on purpose: the KV of a recalled second is computed after the seconds recalled before it,
  where the vendor's was made after the whole call before it; and every second with a frame is kept, where the
  vendor keeps those `pcost` finds different enough (its KV is dear; the vectors are not).  Answers may differ
  for the first; the second only adds candidates to the ranking.
