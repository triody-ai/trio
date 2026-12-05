# Realtime-Venus, full duplex with tasks, on one H200

What cesium says against the vendor's own loop, and how many calls one card
keeps good. 2026-12-05, NUS Hopper, one H200 141 GB and the 12 cores that
come with it, the site's PyTorch container; `inclusionAI/Realtime-Venus` at
`a1d95d3a`, its `Realtime-Venus-Omni` folder, the backbone in bf16.

## cesium against the vendor's loop

`scripts/minicpm_o_vendor.py`: the checkpoint's own duplex loop
(`as_duplex`, `streaming_prefill` and `streaming_generate`), unchanged,
greedy, in float32 (transformers 4.51.0), over 110 s of microphone: the
20 s of SGLang-Omni's duplex test, then MiniCPM-o's 90 s call. It is told
two results, with seconds 30 and 60, as its own `text_list` tells one
(`<backend>` ... `</backend>`). `scripts/minicpm_o_calls.py check`:
cesium, greedy, given what the vendor's ear made of the microphone (cesium's
own ear is MiniCPM-o's, held to the vendor's there), and told the same results
with the same seconds as the line tells them (`check-float32.json`, `check-bfloat16.json`).

| | text tokens | S3 codes | turns ended |
|---|---|---|---|
| vendor, float32 | 542 | 985 | 11 |
| cesium, float32 | 542, all equal | equal to the 113th | 11 |
| cesium, bfloat16 | equal to the 42nd | | 5 |

In the vendor's precision the backbone is the vendor's token for token
through the whole call: the task it hands off (`<delegate>Plan a
three-day road trip with safe pacing, including stops for rest and
food.</delegate>`, which is never spoken), the two results read after the
audio of seconds 30 and 60, and what it says of them. The speech
decoder's codes are the vendor's for 113, and the 114th is a tie: the
vendor's loop drew 805 at a probability of 0.1752 over 77 at 0.1746, and
cesium drew 77. A code is read back by the decoder, so from there its
codes are its own, the text it speaks the same. Of the vendor's 985
draws 14 were within 1e-3 of a tie, and this was the ninth nearest
(`scripts/minicpm_o_vendor.py` writes each draw's two likeliest codes
down).

In the precision it serves in the text parts at the 42nd token, as a
greedy decoder's does in bf16, and the call goes its own way from there.

The vendor's loop took 100 ms a second of call, one call at a time; the
check took 7.4 s for the 110.

Through the server (`cesium serve`), a call of the first 30 s of the
microphone over the WebSocket (`examples/realtime.py`): 18.4 s of reply
at 24 kHz, no unit late.

## Good calls under random arrivals

The method, client and reader of
[`goodcall`](../goodcall/README.md), as MiniCPM-o was measured there:
Poisson arrivals, a call's length log-normal (45 s at the median), a window
of 300 s, 20 ms of microphone a packet, one seed a load. 96 slots, 3200
positions a call, the flow at five steps in half precision; commit
`deff640`. The model is asked tasks by what it hears and hands them off
(the client is asked them as function calls); the client tells it no
results. F, the model alone, is 142.6 ms.

| calls on the line | 1 | 32 | 48 | 56 | 64 | 72 |
|---|---|---|---|---|---|---|
| calls measured, all let in and whole | 12 | 189 | 297 | 349 | 397 | 453 |
| each call's p99, mean over calls | 143 ms | 274 ms | 338 ms | 374 ms | 398 ms | 421 ms |
| the worst call's p99 | 151 ms | 406 ms | 744 ms | 643 ms | 699 ms | 826 ms |
| good within F + 300 ms | 100 % | 100 % | 96.0 % | 87.7 % | 81.9 % | 67.5 % |
| good within F + 500 ms | 100 % | 100 % | 99.7 % | 100 % | 99.2 % | 99.3 % |

C(B), the most calls at which 99 % are good: 36 at B = 300 ms, 50.5 at
400, and at least 72 (the most run) from 500. MiniCPM-o on the same card
and harness, at 96 slots, has 35.1, 57.7 and 58.9, and SGLang-Omni's
MiniCPM-o 16.4, 17.6 and 24.2: the same backbone, ear and speech decoder,
so this model has no baseline of its own (the vendor's loop is one call a
card, 100 ms a second; neither SGLang-Omni nor vLLM-Omni serves
`realtime_venus_omni`). No call was refused at any load: at 64 MiniCPM-o's
door refused 2.8 % (`goodcall`, at `fd62782`).

The runs before the line counted a second by the backbone's rule
(`da0d4bb`) had 2 to 3 % of the calls not whole at every load: a second
that only hands a task off gives the speech decoder nothing, and the line
waited for its sound. Their latency was the same. `progress.log` in
`goodcall` has both runs; each call's record is on the lab's scratch.
