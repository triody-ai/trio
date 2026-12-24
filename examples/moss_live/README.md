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

Choose **03 Lights out** or open [the starting grid](http://127.0.0.1:8765/lights.html).
The two lanes show you and [OpenMOSS MOSS-VL-Realtime](https://github.com/OpenMOSS/MOSS-VL)
running on Trio Engine. The charts below the starting grid use
[recorded trials](../../bench/results/moss-vl/README.md#five-start-lights).
No other engine runs during a race.

![Five lights before blackout](lights.jpg)

Choose 10 or 26 FPS and press **Space** to start. Tap the button on a phone.
Each lamp lights one second after the previous one, with an optional short
beep. After the fifth light, the page draws a fresh 0.4–3.0 second hold each
round. This range is a game setting. There is no sound at blackout. React as
soon as all five go out. Jumping early is a false start. Hiding the tab
cancels the round.

- **Live.** Start the model below. Each round opens a fresh session. The browser
  sends 320 × 192 JPEGs of the same light sequence with simplified circles
  and actual timestamps over the existing WebSocket. Only the opening prompt
  and these images with timestamps reach the model. There is no blackout
  message, answer trigger or detector. The selected FPS is an upload target.
  Congestion can cause skipped frames.
- Both clocks start on the browser animation frame that extinguishes the
  lights. Your time ends at local input and includes device lag. The model
  time ends when GO arrives in the browser, including network and queueing.
  A reply to a still-red image counts as early even if received late.
  Results stay hidden until you respond or the 2.5 s player timeout passes.
  The browser sends up to one second of dark images and waits up to 3.5 s
  from lights out for the model.
- **Practice.** Run `python server.py` from this directory without a checkpoint
  or forwarded port. Only your reaction is measured. The model lane shows a
  labeled historical A100 median for the chosen rate with stale frames skipped.
  It excludes network time and stays independent of the random hold.

### Race history

Results are saved in this browser's local storage, separated by mode and
frame rate. The history menu selects a group. **Save CSV** exports its
rounds with UTC timestamps. **Clear** asks before removing that group.
Storage is local to the page origin. If unavailable, results last until
the page closes or reloads.

Mean, median and best use valid reactions for each participant. Early starts
and timeouts stay in the log. A dash means no result was collected. Cancelled
and disconnected rounds are discarded. Practice shows statistics from the
five recorded Trio starts and compares each player time with their median.
Live rows contain the two reactions from that round.

### Engine benchmarks

- **Lights out** shows the median time to GO. Switch between skipping stale
  frames and processing every sample, including any queueing delay.
- **One frame** compares average processing time for identical updates.
- **FPS sweep** plots the median of three P95 frame delays at each tested
  input rate on a logarithmic scale. Move over the chart or pick an FPS to
  inspect it. This separate test includes Trio and SGLang-Omni only.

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
