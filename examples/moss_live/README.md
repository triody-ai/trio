# Live video playground

Run MOSS-VL-Realtime on one clip at a time. Select a case, edit its opening
prompt, set a target FPS and press **Start demo**. The player starts when
the model accepts the prompt. Ask questions while it plays, while paused or
after the last frame. **End demo** closes the session. Switching cases closes
the session and loads the new default prompt. The play button alone previews
the video without connecting to the GPU. Game 7 plays its original broadcast
audio by default. Toggle the speaker in the playback controls to mute or
restore it. If the browser blocks audible playback, use the speaker to unmute.
Only the browser plays audio. The model receives no sound. For Game 7,
automatic comments triggered by frames start at least 2.5 seconds of playback
apart to limit repeated commentary. This interval does not apply to questions
or change with the model timestamp setting.

**Model time** controls the timestamp text seen by the checkpoint.
**Video time** uses the original playback time rounded to tenths of a second.
**1 s per frame** is experimental. It labels frames 1.0, 2.0, 3.0, … after
queue drops, regardless of playback speed. This distorts elapsed time and
speed estimates. The player, chat clock, upload rate and latency measurements
still use real time. Switching clips restores video time. In a [matched
replay](../../bench/results/moss-vl/README.md#does-one-second-per-frame-help)
both modes gave the same wrong answer. The current prompt asks the model
to acknowledge uncertainty. Use **Reveal answer** to check it yourself.

**Reply at end** is on by default for Shell game. The player supplies the
end-of-video signal. While the video plays, the server commits silence on
unprompted steps and allows normal replies to questions. Uncheck this for
spontaneous speech, the default for Game 7. The opening prompt is sent once.
The first reply shows the time from the browser's video end event to the
first visible text received, including transport and any remaining frames.
This measures response to a playback signal, not autonomous game-end detection.

![Live conversation in Chrome](session.jpg)

## Lights out

Start a static server from the repository root with
`python -m http.server 8765 --bind 127.0.0.1 --directory examples/moss_live`.
Open [Lights out](http://127.0.0.1:8765/lights.html) or choose **03 Lights out**
in the video playground. The existing playground server also serves this page.

![Five lights before blackout at 26 FPS](lights.jpg)

Press **Space** once to start. Press it again the moment all five lights go
dark. On a phone, tap the red button. Reacting early counts as a false start.
Changing tabs cancels a race. Choose 10 or 26 FPS and a frame policy before
starting. The default is **26 FPS** with **Latest frame**. The selected rate applies to the recorded model runs, independent
of your display refresh rate.

Your browser measures your input locally. The model lanes replay one of five
[paired GPU measurements](../../bench/results/moss-vl/README.md#five-start-lights)
with the same delay before blackout. No GPU is required to play. Results
remain hidden until you react or time out. **Show results** skips the rest
of the replay without changing any time. The breakdown shows when the model
sampled the relevant frame, how long it waited in the queue and how long it
took to generate GO. Your score includes device lag. The model times exclude
the display and network.

## Run locally

Use Python 3.12, Chrome and FFmpeg with libx264. Follow the
[Trio installation and pinned checkpoint instructions](../../bench/results/moss-vl/README.md#try-it)
on a CUDA host. The checkpoint executes custom Python. Only use a trusted copy.

From this directory on the machine serving the page:

```sh
python -m pip install 'aiohttp>=3.10,<4' pillow
./prepare.sh
python server.py /path/to/model
```

Open [127.0.0.1:8765](http://127.0.0.1:8765). The service binds to loopback
and admits one active session. It has no public authentication. Keep it private.

### Local clips with a remote GPU

The GPU only needs the Trio checkout, checkpoint, aiohttp and Pillow.
On the GPU, from this directory:

```sh
python server.py /path/to/model --port 8766
```

On the laptop, prepare the clips as above. Run these in separate terminals:

```sh
ssh -N -L 127.0.0.1:8766:127.0.0.1:8766 your-gpu-host
python server.py --model-port 8766
```

The page and previews work without a GPU. A missing backend reports an
offline error on Start. No answers or performance numbers are simulated.
To run the protocol tests without a checkpoint, use `python -m unittest`
in this directory.

## Video sources

The MP4s stay local. The page does not send the case name, source URL,
score, labels or a reference answer to the model.

1. [Shell game, Pexels 7061381](https://www.pexels.com/video/a-person-playing-the-shell-game-7061381/).
   The source has no audio and opens with the cups already down. The
   opening prompt gives the starting position, inferred by following
   the cups backwards from the lift. The player holds the first frame for
   0.8 s and shows the forward shuffle from 6.78 to 14.40 s, stopping
   before the spectator points. The prompt allows an uncertain answer.
   **Reveal answer** loads a separate clip starting at 16.90 s on demand.
   Its player never participates in frame capture. Compare the answer
   yourself. A single trial cannot establish a minimum tracking rate.
2. [Game 7 replay](https://streamable.com/p51i5k) of
   [Brooklyn vs. Milwaukee](https://www.nba.com/nets/news/feature/2021/07/06/brooklyn-nets-top-10-plays).
   To enable this case, run `./prepare.sh /absolute/path/to/replay.mp4`
   with an authorized local copy starting at the same point. The script
   uses the full 39.5 seconds, including the original audio track.
   The editable prompt identifies Kevin Durant and the Brooklyn Nets.
   The model supplies the commentary without a script or score feed.
   Evaluate the action it describes separately from the supplied identity.

## What is measured

Chrome samples displayed frames on the video clock up to the selected rate.
It sends 320 × 192 JPEGs with a sequence number and media timestamp over a
WebSocket. Playback never waits for an inference acknowledgment. At most
14 frames are in flight. Under pressure the browser skips captures and the
server replaces stale queued frames, preserving the order of chat messages.
At EOF the server sends `[Video ended]` to the model as text. In **Reply
at end** mode it appends `Please answer the opening question now.`
If this step selects silence, the server opens one speaking turn with
the checkpoint's `<|response|>` token. This does not supply answer text.
Every answer comes from the live model. No tracker or frame annotation is used. Model replies may be wrong or silent.

- **Sent / processed** count uploads and acknowledged frame steps in the last
  second as seen by the browser. On completion the averages use clip seconds.
  These rates depend on the source, browser, network and inference load.
- **Model step** times the latest frame on the server from JPEG decode through
  one model token. **Round trip** runs from the video callback to its acknowledgment,
  including JPEG encoding, transport and queueing. The chart shows recent round
  trips with an adaptive scale. Neither value times a full text response.
- **Dropped** counts captures skipped under backpressure and frames explicitly
  discarded by the server. It excludes intentional sampling and video callbacks
  missed by the browser. Keep the tab visible.
- The time on a follow-up measures submission to acknowledgment of its first
  model step, which can return silence. Cache capacity is finite. Restart the
  session if it fills. Idle sessions time out after three minutes.
