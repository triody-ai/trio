# Follow the ball

Two shuffles test how often MOSS-VL-Realtime can locate a hidden yellow ball.
The red cups are identical. The numbers belong to the table. Two independent
runs on the same source clock sample at 10 and 26 FPS. The right panel replays
the 26 FPS answers and compares both runs at the bottom.

![Six cups in motion, with the answers so far](preview.jpg)

## Replay without a GPU

Run these commands from `examples/shell_game` with Python 3.12, FFmpeg with
libx264, and Work Sans (SemiBold, Bold) and IBM Plex Mono (Medium) TTF files
in `TRIO_FONT_DIR`. The renderer falls back to DejaVu Sans and DejaVu Sans Mono.

```sh
python -m pip install numpy==2.3.5 pillow==12.3.0
python score.py traces
python render.py traces Trio-Shell-Game.mp4
python render.py traces Trio-Shell-Game-Tracker.mp4 --mode assisted --cups 3 6
```

The **six-cup replay shows one successful 26 FPS trial**. Use `--cups 3 6` on
the first render command to include the three-cup failure, too. The second
movie shows the separate tracking experiment. The green dot marks what the
tracker selected. Both movies are 1920 × 1080 at 26 FPS. The table is rendered
at 1280 × 768 and the model sees only the 320 × 192 downsample. It never sees
the chat, score, correct slot or reveal. The player shortens the questions
for readability and formats a one-digit model answer as “Cup N”.

## Run on a GPU

Use the [MOSS-VL setup and pinned checkpoint](../../bench/results/moss-vl/README.md).
The recorded runs used one A100 SXM 80 GB, BF16, torch 2.11.0+cu130,
transformers 5.12.1, OpenCV 5.1.0, and the Pillow and NumPy versions above.

```sh
python -m pip install --no-deps opencv-python-headless==5.1.0.95
python run.py /path/to/model measured
python run.py /path/to/model measured/raw-controls --controls --mode raw
python run.py /path/to/model measured/assisted-controls --controls --mode assisted
python score.py measured
python render.py measured replay.mp4
```

`run.py` holds the question schedule fixed. One initial frame sequence warms
the graphs. Each measured session starts with empty caches. The ball is visible
at the first question, then covered at the two stops. The same source frames
are used at both rates, with nearest-frame sampling at 10 FPS. Both runs stop
before reveal. The trace stores the hash of the common source video up to that
point, per-frame sample indices, token IDs and delays. The control files under
`traces` are gzip-compressed maps of run name to trace.

- **Raw** feeds the model frames and questions only. No cup coordinates or
  tracker predictions enter the prompt or the image.
- **Assisted** seeds a template tracker from the model’s first response.
  The tracker finds the red cups from first-frame pixels and follows the
  nearest matching cup top. On the two question frames only, it puts a green
  dot over its estimate. The model reads the number underneath. The renderer
  holds the dot for 17 frames so the viewer can see it. This is a different
  task with a visual cue. The tracker has no access to the move list.
- **Timing** runs the model on every sampled frame, with unsolicited speech
  disabled by feeding silence back between questions. Only questions open a
  free greedy reply. Times start at the scheduled arrival of the question
  frame and end at the first silence after the answer. They include queueing
  and, where used, tracking. They exclude generating the test scene, network
  and display. The movie rounds up to the next display frame to show a reply.
  FPS labels are input rates. In the unassisted six-cup replay, 14 of the
  209 frames at 26 FPS finished later than one frame interval. No frames were
  dropped. The input rate alone does not guarantee a per-frame deadline.

## What held up

The featured trial starts at 3. The correct checkpoint and final slots are
4 and 6. At 26 FPS the model answered 3, 4, 6 in 83, 84, 86 ms through silence.
At 10 FPS it answered 3, 4, 2. The raw three-cup trial missed the final answer
at both rates. The six controls below repeat the six-cup motion once for each
possible starting slot, including a fresh run at 3. The answers are scored
against the simulator afterward. No single clip establishes general tracking
accuracy or a universal minimum sampling rate.

| Mode | Input | Opening | Checkpoint | Final |
|---|---:|---:|---:|---:|
| Raw | 10 FPS | 6/6 | 1/6 | 0/6 |
| Raw | 26 FPS | 6/6 | 2/6 | 3/6 |
| Assisted | 10 FPS | 6/6 | 1/6 | 1/6 |
| Assisted | 26 FPS | 6/6 | 6/6 | 5/6 |

In the assisted 26 FPS controls the tracker located all six final slots,
but the model misread the dot on the run that started at 1. The median time
through silence across all 18 prompted responses in each 26 FPS control set
was 83.09 ms raw and 84.32 ms assisted.
