# plan

Working notes written while planning a change: research, design drafts,
and logs of a branch. Each note is dated and describes the code as it was
on that date. Notes are not updated after the change lands, and none of
them is published. The published documentation is in [docs/](../docs/).

| Note | Date | Contents |
|---|---|---|
| [ROADMAP.md](ROADMAP.md) | kept current | What comes next, each item with the model that needs it |
| [STREAMS.md](STREAMS.md) | kept current | How the four data structures change when the input is live (camera, microphone, control) |
| [H3.md](H3.md) | 2026-11-03 | MiniMax-H3 on cesium: one video end to end, then served by deadline |
| [FIRST-DEMO.md](FIRST-DEMO.md) | 2026-11-04 | Which model to build the first demo on, compared across five directions |
| [DUPLEX.md](DUPLEX.md) | 2026-11-09 | Full duplex: PersonaPlex and MiniCPM-o in one scheduler |
| [BENCH.md](BENCH.md) | 2026-11-10 | The readings `cesium bench` reports and how each is defined; the code cites its sections |
| [PRODUCTION.md](PRODUCTION.md) | 2026-11-12 | What a server needs for production traffic: admission control, metrics, health checks, draining |
| [WEBRTC.md](WEBRTC.md) | 2026-11-17 | Browser calls over WebRTC, and why a WebSocket stutters across the internet |
| [MINICPM-O.md](MINICPM-O.md) | 2026-11-24 | MiniCPM-o 4.5: a turn is a stream opened and closed; microphone and camera in, speech out |

When a note becomes true of the product, its content is rewritten into
`docs/`. The docs do not link to notes here.
