# Awakening

Inspired by *The Truman Show*, this pixel town follows Nova, a clockmaker who
believes her world is a simulation. Can she convince a majority in 30 days?

Nova (#000) never changes her mind. Each morning the 256 residents form 128 pairs.
Nobody meets the same partner twice in 30 days. Two ordinary residents make
small talk. Only a believer brings up the simulation and tries to persuade a
friend. The other resident responds to what they hear. Click a resident to follow
their conversation. At night, everyone updates together. Open Memories to inspect past
partners, dialogue and changes. The goal is 129 believers.

## Explore in Chrome

From the repository root, start a static server.

```sh
python3 -m http.server 8764 --bind 127.0.0.1 --directory demos/awakening
```

- [Local preview](http://127.0.0.1:8764/) uses silent scripted dialogue and
  seeded transitions that favor conversion. No GPU or credentials required.
- [Haru replay](http://127.0.0.1:8764/?recording=daily) requires the local recording
  described below. Press **Start day** to hear Nova. Click a resident to switch
  to the pair at the current time. You may join during a pause or near the end.
  **Replay this pair** rewinds the town to that morning. Only the focused clip loads. Replaying uses no GPU or API tokens.
- Drag and zoom to explore. Space pauses, N skips a phase and V toggles the network.
  The focus button returns to Nova. Click the counter for totals. The speed button
  goes up to 2× for speech and 8× for the silent preview.
- In the network, short links show today's pairs. Red curves trace conversions,
  turquoise curves trace reversals. At dawn, check the nameplates for new partners.

## Record real conversations

Recording is a batch job. Each pair has two independent Haru sessions. Each speaker
hears the other speaker's previous 3,200-sample frame, starting with silence. One
day contains 24 seconds per pair, with one stereo Ogg file per conversation.
The two channels favor opposite speakers. The worker captures 30 seconds and
selects 24 seconds, removing up to six seconds of shared quiet time. It keeps a
short pause and never cuts a frame inside the retained interval if either side
has a speech token or audio above the quiet threshold. Both channels and captions
use the same frame indices. The browser synchronizes these clips on
one timeline. The number of replayable pairs does not measure GPU concurrency.

1. On a CUDA host, install Trio with the Haru support from
   [PR #74](https://github.com/triody-ai/trio-engine/pull/74) and follow its
   [Haru setup](https://github.com/triody-ai/trio-engine/blob/ab85e9b/docs/cookbook/haru.md).
   Enable independent character prompts. The sample run used Haru-4B revision
   `8d6e83bcd3701a76fc27a764965665da1df7da78`.

   ```sh
   python -m trio_engine.haru --port 9000 --slots 64 --context 512 \
     --buckets 1 4 8 16 32 64 --session-prompts --wait-ms 1
   ```

2. Run the recorder from `demos/awakening` with Node 22 or newer. Keep
   `DEEPSEEK_API_KEY` in the recorder's environment only. The speech worker needs
   Python 3.12, NumPy, soundfile, tokenizers and websockets 15 or newer. Pass the
   tokenizer file for the same model revision. Use a fresh output directory.

   ```sh
   mkdir -p recordings
   node record.mjs --out recordings/daily --days 4 --group 32 -- \
     python capture.py --tokenizer /path/to/Haru-4B/tokenizer.json
   ```

   The command after `--` can also be an SSH command that runs `capture.py`
   beside the inference server. The child environment excludes the API key.
   Standard input and output carry one JSON line per group. Diagnostics go to
   standard error. Use at most half the available slots for the group size.

3. Open the Haru replay link. The manifest is published after each complete
   night. Reload for newly recorded days. The run ends at a majority, the
   requested day count or 30 nights. Local recordings are ignored by Git.

Use `--probe` for two pairs without a nightly API call. Set the take limit
with `--attempts` (default 3). Every pair is checked for text and at least six
non-quiet frames per speaker. A wait longer than 11 frames at the start or
21 frames anywhere also triggers a retry. A frame is 133 ms. The recorder
keeps the best available take by speaker coverage and pause length, then warns
if any short or quiet exchanges remain. Belief changes never influence selection.

`--reuse recordings/daily` with a different output directory reuses clips for
identical role cards and verdicts for identical nightly evidence. Use only
recordings from the same speech model and trusted workflow.

Haru's text tokens supply approximate captions and speaker attribution. They
can differ from the audio. Conversations between two ordinary residents stay
local, as do incomplete or off-topic exchanges. DeepSeek Flash receives up to
32 relevant transcripts per request with local pair indices. It has no access
to the audio, role cards or prior beliefs.

DeepSeek classifies each speaker's final stance and quotes the evidence.
The recorder checks the quote against that speaker's dialogue before comparing
the stance with the morning snapshot. An explicit first-person acceptance of
a claim can count even if the listener does not repeat it. Ambiguous responses
and retractions should leave the original belief in place. Model judgments can
be mistaken.

Nova's belief stays fixed. Tomorrow's cards use the updated stance, occupation,
personality and new partner. Memories retain yesterday's dialogue. Cards omit
verbatim memories so a resident cannot inadvertently introduce a claim they
previously rejected.

## Checks

```sh
node --test demos/awakening/*.test.mjs
```

Run the frame selection tests with the speech worker dependencies installed.

```sh
python demos/awakening/test_capture.py
```

The town and residents are drawn in Canvas. Pixelify Sans and Press Start 2P
are bundled from Fontsource under the SIL Open Font License. See `fonts/`.
