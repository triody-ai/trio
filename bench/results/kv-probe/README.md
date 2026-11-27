# What a call's KV can lose

`scripts/kv_probe.py` on PersonaPlex-7B. A call holds 2048 frames of KV in its temporal transformer, about a
gigabyte, and reads all of it every 80 ms. That gigabyte is what bounds the calls a card holds. The probe asks
what the model's outputs lose when the KV is kept in fewer bytes.

Two calls of 240 s (3089 frames, 89 of them the prompt), each recorded once with NVIDIA's own loop
(`record`). Then the transformer is run over the same inputs with its attention changed as a variant says
(`probe`), and every frame's text and audio logits are compared with the baseline's. The inputs are the same,
so the difference is the variant's alone. 3000 frames are scored, 1041 of them after the window starts to
slide.

| file | what it is |
|---|---|
| `call1.json`, `call2.json` | every variant's readings, and where each layer's attention goes by age |
| `call1.log`, `call2.log` | the run as it printed, a line a variant |
| `call1.text.json`, `call2.text.json` | what the model said in the recorded call |

The recordings (`.rec.pt`, 51 MB each) and the attention and frame tensors are not committed; `record` makes
them again.

## Readings

`bytes` is the KV kept, as a fraction of 16 bits for every frame of the window. `text KL` and `audio KL` are
the mean KL divergence per frame from the baseline's logits. `audio top-1` is how often the variant's most
likely audio token is the baseline's. Each cell is call 1 / call 2.

The floor is the reference's own streaming loop against the dense pass: what two exact computations differ
by. A variant at the floor loses nothing that can be measured here.

| variant | bytes | text KL | audio KL | audio top-1 |
|---|---:|---:|---:|---:|
| floor (reference stream) | 1.00 | 0.00013 / 0.00009 | 0.00039 / 0.00025 | 0.990 / 0.993 |
| all 8 bit | 0.52 | 0.00011 / 0.00008 | 0.00036 / 0.00023 | 0.990 / 0.994 |
| all 6 bit | 0.39 | 0.00017 / 0.00010 | 0.00043 / 0.00028 | 0.988 / 0.994 |
| all 4 bit | 0.27 | 0.0014 / 0.0009 | 0.0016 / 0.0011 | 0.978 / 0.986 |
| all 3 bit | 0.20 | 0.0053 / 0.0039 | 0.0065 / 0.0049 | 0.958 / 0.975 |
| all 2 bit | 0.14 | 0.042 / 0.028 | 0.043 / 0.048 | 0.893 / 0.931 |
| 16 bit, then 8 bit from age 250, 4 bit from 1000 | 0.46 | 0.00014 / 0.00008 | 0.00036 / 0.00023 | 0.991 / 0.995 |
| 16 bit, 4 bit from age 64, 3 bit from 1000 | 0.26 | 0.00047 / 0.00032 | 0.00075 / 0.00057 | 0.985 / 0.992 |
| keys 3 bit, values 4 bit | 0.23 | 0.0030 / 0.0018 | 0.0028 / 0.0018 | 0.971 / 0.984 |
| keys 4 bit, values 3 bit | 0.23 | 0.0043 / 0.0025 | 0.0056 / 0.0036 | 0.961 / 0.978 |
| window 950 | 0.48 | 0.0047 / 0.0027 | 0.0056 / 0.0062 | 0.969 / 0.979 |
| window 850 | 0.43 | 0.078 / 0.042 | 0.018 / 0.015 | 0.944 / 0.968 |
| frames merged 2 to 1 after age 250 | 0.56 | 0.058 / 0.027 | 0.016 / 0.009 | 0.946 / 0.970 |
| a window a layer, under 0.3% of attention lost | 0.94 | 0.00009 / 0.00006 | 0.00028 / 0.00043 | 0.994 / 0.996 |
| only the top 64 positions read | | 0.0080 / 0.0081 | 0.081 / 0.125 | 0.878 / 0.918 |
| the top 64 exact, the rest read at 2 bit | | 0.00021 / 0.00018 | 0.00092 / 0.00064 | 0.984 / 0.992 |

The logs have every variant (60 in all); the table is a selection.

## What it says

- **Bits are what is cheap to lose.** 6 bits everywhere is at the floor, and so is 16 bits for recent frames,
  8 from age 250 and 4 from 1000, at 0.46 of the bytes. Keeping recent frames exact and older ones at 4 then
  3 bits holds the loss to two to four times the floor at 0.26 of the bytes. Below 3 bits it falls off.
- **Values need more bits than keys.** At the same bytes, 3-bit keys with 4-bit values lose about half what
  4-bit keys with 3-bit values lose, and 16-bit keys with 2-bit values lose more than the reverse.
- **Dropping frames is not.** A window of 950 frames is thirty times the floor's text KL; 850 is several hundred
  times. Merging old frames is as bad. The model reads far back, and in both calls the loss jumps between a
  window of 850 and one of 950.
- **A window a layer buys little.** Each layer's window is set so that it loses under a given share of its
  attention; at a loss near the floor the windows still keep 0.94 of the bytes.
- **Reading only the top positions hurts the audio.** Text stays close with the top 64 to 256 positions, but
  the audio does not. The top 64 read exactly and the rest at 2 bits is near the floor, but that reads 0.17
  of the bytes every step.

Not measured here: what a listener hears (nothing is sampled under a variant), and the step time a smaller KV
buys (no kernel reads these formats yet). Two calls only.
