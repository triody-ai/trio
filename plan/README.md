# plan

Working notes: what a change was planned in. Research, design drafts, the
log of a branch. They are dated, they are not kept true after the change
lands, and none of them is published; what the outside reads is
[docs/](../docs/).

| Note | Date | What it planned |
|---|---|---|
| [ROADMAP.md](ROADMAP.md) | kept current | What comes next, each item with the model that forces it |
| [STREAMS.md](STREAMS.md) | kept current | Where the four data structures go when the input is the world |
| [H3.md](H3.md) | 2026-11-03 | MiniMax-H3 on trio: one video end to end, then served by deadline |
| [FIRST-DEMO.md](FIRST-DEMO.md) | 2026-11-04 | Which model the first demo is, across five directions |
| [DUPLEX.md](DUPLEX.md) | 2026-11-09 | Full duplex: PersonaPlex and MiniCPM-o in one scheduler |
| [BENCH.md](BENCH.md) | 2026-11-10 | The ruler `trio bench` reads from; the code cites its sections |
| [PRODUCTION.md](PRODUCTION.md) | 2026-11-12 | What an engine owes the layers outside it: on time, or refused |
| [WEBRTC.md](WEBRTC.md) | 2026-11-17 | A browser's call over WebRTC: why a WebSocket stutters across the internet |
| [MINICPM-O.md](MINICPM-O.md) | 2026-11-24 | MiniCPM-o 4.5: a turn is a stream opened and closed; microphone and camera in, speech out |
| [CONSTANTS.md](CONSTANTS.md) | 2026-12-03 | Every number on the decision path, and where it comes from: derived, measured, a knob, or swept |
| [COOKBOOK.md](COOKBOOK.md) | 2026-12-03 | A fixed recipe for each model and card: the knobs leave the core |
| [TIME-SPACE.md](TIME-SPACE.md) | 2026-12-03 | Serve the period, not the request: the scheduler's time and memory read from a week of runs |
| [GOODCALL.md](GOODCALL.md) | 2026-12-03 | Good calls under random arrivals as the bench's core reading, and what it read on an H200 |
| [VENUS-MEMORY.md](VENUS-MEMORY.md) | 2026-12-06 | Realtime-Venus's memory: the 120-second window is served, the archive is not, and why |

A note that becomes true of the product is rewritten into `docs/`, not
linked from it.
