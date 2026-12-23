# Awakening

Inspired by *The Truman Show*, this pixel town follows Nova, a clockmaker who
believes her world is a simulation. Can she convince a majority in 30 days?

Nova (#000) never changes her mind. Each morning the 256 residents form 128 pairs.
Nobody meets the same partner twice in 30 days. Click a resident to follow their
conversation. At night, everyone updates together. Open Memories to inspect past
partners, dialogue and changes. The goal is 129 believers.

## Explore in Chrome

From the repository root, start a static server.

```sh
python3 -m http.server 8764 --bind 127.0.0.1 --directory demos/awakening
```

- [Local preview](http://127.0.0.1:8764/) uses silent scripted dialogue and
  seeded transitions that favor conversion. No GPU or credentials required.
- [Haru replay](http://127.0.0.1:8764/?recording=town) requires the local recording
  described below. Press **Start day** to hear Nova. Click a resident to switch
  to the pair at the current time. **Replay this pair** rewinds the town to that
  morning. Only the focused clip loads. Replaying uses no GPU or API tokens.
- Drag and zoom to explore. Space pauses, N skips a phase and V toggles the network.
  The focus button returns to Nova. Click the counter for totals. The speed button
  goes up to 2× for speech and 8× for the silent preview.
- In the network, short links show today's pairs. Red curves trace conversions,
  turquoise curves trace reversals. At dawn, check the nameplates for new partners.

## Record real conversations

Recording is a batch job. Each pair has two independent Haru sessions. Each speaker
hears the other speaker's previous 3,200-sample frame, starting with silence. One
day contains 24 seconds per pair, with one stereo Ogg file per conversation.
The two channels favor opposite speakers. The browser synchronizes these clips on
one timeline. The number of replayable pairs does not measure GPU concurrency.

1. On a CUDA host, install Trio with the Haru support from
   [PR #74](https://github.com/triody-ai/trio-engine/pull/74) and follow its
   [Haru setup](https://github.com/triody-ai/trio-engine/blob/ab85e9b/docs/cookbook/haru.md).
   Enable independent character prompts. The sample run used Haru-4B revision
   `8d6e83bcd3701a76fc27a764965665da1df7da78`.

   ```sh
   python -m trio_engine.haru --port 9000 --slots 64 --context 384 \
     --buckets 1 4 8 16 32 64 --session-prompts --wait-ms 1
   ```

2. Run the recorder from `demos/awakening` with Node 22 or newer. Keep
   `DEEPSEEK_API_KEY` in the recorder's environment only. The speech worker needs
   Python 3.12, NumPy, soundfile, tokenizers and websockets 15 or newer. Pass the
   tokenizer file for the same model revision. Use a fresh output directory.

   ```sh
   mkdir -p recordings
   node record.mjs --out recordings/town --days 2 --group 16 -- \
     python capture.py --tokenizer /path/to/Haru-4B/tokenizer.json
   ```

   The command after `--` can also be an SSH command that runs `capture.py`
   beside the inference server. The child environment excludes the API key.
   Standard input and output carry one JSON line per group. Diagnostics go to
   standard error. Use at most half the available slots for the group size.

3. Open the Haru replay link. The manifest is published after each complete
   night. Reload for newly recorded days. The run ends at a majority, the
   requested day count or 30 nights. Local recordings are ignored by Git.

Use `--probe` for two pairs without a nightly API call. The recorder retries
one-sided exchanges and very short responses. For the featured pair it also
retries slow openings. Set the number of takes with `--attempts` (default 3).
It checks for text and at least six non-quiet frames per speaker, then favors
earlier openings.
`--reuse recordings/town` with a different output directory reuses clips for
identical role cards and verdicts for identical nightly evidence. Use only
recordings from the same speech model and trusted workflow.

Haru's text tokens supply approximate captions and speaker attribution. They
can differ from the audio. The recorder sends DeepSeek Flash compact batches
of up to 32 relevant exchanges, with beliefs and local pair indices. It skips
incomplete or off-topic exchanges. Neither audio nor complete role cards are
sent to DeepSeek. A flip requires a different stance and a quote found in that
speaker's text. The origin is immutable. The next day's card includes the new
stance and, when available, a short excerpt from the previous partner. Verdicts
are model judgments and may be mistaken.

## Checks

```sh
node --test demos/awakening/*.test.mjs
```

The town and residents are drawn in Canvas. Pixelify Sans and Press Start 2P
are bundled from Fontsource under the SIL Open Font License. See `fonts/`.
