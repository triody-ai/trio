# Browser calls over WebRTC

2026-11-17 · branch `realtime-webrtc`

## Why

On the evening of 11-17 we recorded a PersonaPlex demo on an H200 on
Hopper. The caller was in China, on the NUS VPN, and opened the
playground through an SSH tunnel. The GPU was never late (`late` was 0),
but the call missed 676 beats in 76 seconds (`slipped`). On a separate
tunnel it still missed 95 beats in 39 seconds. At the same time, the 28
calls the room ran next to the GPU missed none. The call sounded choppy.

Ping was steady at 107 ms with 2.8 ms of jitter, so neither bandwidth nor
average latency was the cause. The cause was TCP. The audio went over a
WebSocket, the WebSocket over TCP, and TCP inside SSH inside the VPN. When
the cross-border link drops one packet, every packet after it waits for
the retransmission (head-of-line blocking), and several hundred
milliseconds of microphone audio arrive late at once. The server allows
the microphone at most one frame (80 ms) of slack, which is not enough.
The browser's playback buffer was also only 80 ms.

Between two machines in a data center this path works, and `/v1/realtime`
was designed for that case (the benchmark and the LiveKit agent run next
to the server). Between a browser and a server there is the public
internet, and that leg cannot be TCP. OpenAI's Realtime API splits it the
same way: browsers use WebRTC, and the WebSocket is for server-to-server
use.

## What to build

The server speaks WebRTC itself, with the same interface as OpenAI:
`POST /v1/realtime/calls` takes the browser's SDP offer as the request
body and returns an SDP answer. Audio in both directions is an Opus RTP
stream over UDP. Events are JSON on a data channel, identical to the
events of `/v1/realtime`. A WebRTC client written for OpenAI can call
cesium by changing the URL.

No SFU such as LiveKit sits in between: it would add a hop, a service and
an account. The LiveKit integration stays, for phone lines (SIP) and for
people who already use LiveKit.

## Layers

- **A call does not depend on its wire.** `calls.Line` was tied to the
  WebSocket. It now needs only two things: a line that can `send_text`
  and `close(code)` (a WebSocket already can), and a function that sends
  the model's voice out (`response.output_audio.delta` on a WebSocket, an
  audio track on WebRTC). The microphone is handled the same way: base64
  `append` on a WebSocket and decoded PCM on WebRTC both go into the same
  `Mic`.
- **Lost packets and late packets are handled separately.** A lost packet
  is filled with silence at its RTP timestamp, so the beat keeps its
  length and the call does not shift later. A late packet is passed to
  `Mic` as it is, and the slack `Mic` already has absorbs it. aiortc's own
  audio jitter buffer, after one lost packet, waits until it holds 16
  packets (320 ms) before releasing anything. That is exactly the stall we
  want to remove, so it is replaced with a buffer that releases each
  packet as it arrives: a packet older than one already released is
  dropped, and every other packet is passed on at once. The buffer is a
  private attribute in aiortc. We replace it in one place only, and fail
  loudly if the aiortc version changes it.
- **The browser's NetEQ handles the downlink.** The server sends a frame
  every 20 ms on its own clock, and silence when it has nothing. The
  jitter buffer, packet loss concealment and echo cancellation are in the
  browser, which WebRTC already provides.
- **The playground tries WebRTC first and falls back to the WebSocket**,
  and the page says which one it is using and why. Its readings switch to
  WebRTC's own statistics: round-trip time, jitter buffer and packet loss
  rate.

## Connectivity (a deployment concern)

WebRTC needs UDP to get through. A cloud machine with a public IP and UDP
open works directly. RunPod pods do not support UDP, and SSH tunnels
forward only TCP. In those places a TURN relay is needed:

```bash
cesium serve --ice-server 'turn:user:pass@host:3478?transport=tcp'
```

The server reaches the relay over TCP (a leg inside the data center,
where TCP is fine). The browser reaches the relay over UDP (the public
internet leg, which is the one that matters). The browser needs a STUN
server to learn its public address; the playground uses Cloudflare's by
default.

## Tests

- CPU: in `tests/serving`, an aiortc client makes a WebRTC call on the
  same machine (UDP loopback). It asserts the same things as the WebSocket
  tests: the call connects, every frame is answered, the events arrive,
  the server lets go after hang-up, and a full server refuses the call.
  Silence for lost packets, dropping out-of-order packets, and a buffer
  that never waits are tested separately.
- GPU: start a real PersonaPlex on Hopper, call it from a Mac, and read
  `slipped` and the browser's `getStats`.
