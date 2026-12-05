# Realtime-Venus

Realtime-Venus is Ant Group's and Tsinghua University's full-duplex
model that hands off what takes long. It is
[MiniCPM-o](minicpm-o.md), trained further: it takes a call a second at
a time, hears it and sees what the camera shows, and speaks or listens
of its own accord. Asked for something it cannot answer at once, it says
a task (`<delegate>` ... `</delegate>`), which is never spoken, and goes
on talking. Whoever does the task tells it the result (`<backend>` ...
`</backend>`), and the model speaks of it when it will.

trio serves it as MiniCPM-o's call on `/v1/realtime`, the whole model,
with the task as OpenAI's Realtime API says a function call: the line
asks the client to call `delegate`, and the client gives the result
back as the function's output. Doing the task is the client's, as it is
in any Realtime session with tools: an agent, a search, a person; or the
server's, by the vendor's own harness, which the server runs when told
to ([below](#let-the-server-do-the-tasks)).

The repository holds two models, a folder each. Realtime-Venus-Omni
sees and hears; Realtime-Venus-Audio was trained for audio alone and
has MiniCPM-o's layout, eye included. Either is served by its folder.

## What you need

- **A GPU.** Every number below was measured on one H200 141 GB, the
  backbone in bf16
  ([bench/results/realtime-venus](https://github.com/justkyriecai/trio/tree/main/bench/results/realtime-venus)).
  What a call sets aside is MiniCPM-o's, about 1.7 GB on the backbone's
  8192 positions, and 4 MB more: the room the ear sets aside to read a
  result. Smaller cards were not measured.

  ([bench/results/realtime-venus](https://github.com/justkyriecai/trio/tree/main/bench/results/realtime-venus)).
  What a call sets aside is MiniCPM-o's, about 2.3 GB, and 4 MB more:
  the room the ear sets aside to read a result. A result the call is
  told is kept on top of its two minutes. Smaller cards were not measured.
- **The `minicpm-o` extra**, as for MiniCPM-o:

    ```bash
    pip install 'trio-engine[minicpm-o]'
    ```

## Serve it

```bash
trio serve inclusionAI/Realtime-Venus/Realtime-Venus-Omni
```

The last part of the name is the folder: only that model is downloaded,
with the `config.yaml` at the repository's root, which holds its
config. Serving the repository itself is refused with the two commands
that serve each of its models. `--sessions`, `--context` and
`--flow-steps` are [MiniCPM-o's](minicpm-o.md#serve-it).

## Use it

A call is [MiniCPM-o's](minicpm-o.md#use-it): PCM16 at 16 kHz in, at
24 kHz out, a tenth of a second a frame, a camera if you like, and
`examples/realtime.py` drives it as it is. What is added is a tool. The
line says it when it opens:

```json
{"type": "session.created", "session": {"tools": [{"type": "function", "name": "delegate", "parameters": {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}, "...": "..."}], "...": "..."}}
```

When the model hands a task off, the line asks for it, and the call goes
on meanwhile:

```json
{"type": "response.output_item.done", "item": {"type": "function_call", "name": "delegate", "call_id": "call_1_1", "arguments": "{\"task\": \"Look up the weather in Singapore\"}"}}
```

Give the result back whenever it is done, as the function's output:

```python
async def delegate(ws, item):
    task = json.loads(item["arguments"])["task"]
    result = await do(task)  # yours: an agent, a search, anything
    await ws.send(
        json.dumps(
            {
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": item["call_id"], "output": result},
            }
        )
    )
```

The model reads it as soon as it may be told one, as the vendor's demo
server lets one in: at once if it is listening and has answered every
second it heard, as a unit of text of its own between two seconds, and
otherwise when the turn it is saying is over, or its answer to the
result before. It speaks of it then or later, as it judges. No
`response.create` is needed (`session.capabilities` says
`auto_tool_reply_generation`). A result is at most 254 tokens: the
vendor's own harness keeps one to three sentences. One with nothing to
say, or longer, is refused with `invalid_event`, and the call goes on.
The markers that frame a task or a result are taken out of a result
before it is read, as the vendor's harness takes them out.

When it goes in, the line says so, and whatever the model says from
then on is its answer:

```json
{"type": "conversation.item.created", "item": {"type": "function_call_output", "call_id": "call_1_1"}}
```

What the model says of a task is not in the transcript and is not
spoken. A task is ended by `</delegate>`, or by the end of the model's
turn, which is how the checkpoint as often ends one; one with any other
mark of the model's in it, or with another task begun inside it, hands
nothing off. This is the vendor's harness, which the checkpoint was made
for.

## Let the server do the tasks

The vendor's harness ([Realtime-Venus-Harness](https://github.com/inclusionAI/Realtime-Venus/tree/main/harness))
is what its demo does tasks with: it routes each, runs it (by Codex,
unless configured otherwise), and makes of its result something the
model can say. Install it, give it a workspace in its `config.json`
(and Codex a login, or Gemini a key: its README says how), and the
server does every task the model hands off:

```bash
pip install 'Realtime-Venus-Harness @ git+https://github.com/inclusionAI/Realtime-Venus@e53ae8d5bde92b30364b26f2e4c13c9db7a8ffea#subdirectory=harness'
trio serve inclusionAI/Realtime-Venus/Realtime-Venus-Omni --delegate path/to/harness/config.json
```

The harness is the vendor's, as it is: its routing, its executor, its
budgets and when it judges a result stale. A call gives it what the
vendor's server gives it, the microphone and the camera as they come
(a task may need to hear or see) and what the model said, and each task
the model hands off. A result it has goes into the call as a client's
does, by the same rule, and the line says the same: the task asked
(`response.output_item.done`) and its result going in
(`conversation.item.created`). A client of such a server does not
answer a task.

## Ask what a call heard and saw

The checkpoint's `memory_adapter` keeps a call's past for forty minutes
and answers a question of it in words. A server told to keeps it too:

```bash
cesium serve inclusionAI/Realtime-Venus/Realtime-Venus-Omni --remember 2400
```

A question is a user's message on the line, as OpenAI's Realtime API
adds one:

```json
{"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "What was on the table a few minutes ago?"}]}}
```

The question recalls what the vendor's memory recalls, second for
second: the last four seconds with a frame and everything since, the 96
of the rest whose frames best match its words (ranked as the vendor
ranks them, for relevance and then for what each adds), and the audio
of the second before and after each. It is answered on a branch of the
call: a session of its own, its prompt the call's, then what was
recalled in the order it came, then the question. The branch hears what
the call hears, its ear begun as the call's is, until it has said all
of its turn (`response.output_audio.done`, then `response.done`). The
call goes on meanwhile and what it says is held back, as the vendor's
server pauses its live output during an answer. When the question goes
in the line says `conversation.item.created`. One question at a time;
`response.cancel` gives an answer up. A server without `--remember` is
asked nothing, and says so with `invalid_event`.

What differs from the vendor is where the past is kept. The vendor
keeps each second as the KV the backbone made of it, on the card: some
27 GB a call. cesium keeps what the backbone read of each second (its
frame's vectors, its audio's) and what it said, in the host's memory, a
twentieth of the bytes, and computes the KV of what a question recalls
when it is asked. So a recalled second's KV is made after the seconds
recalled before it, not after all that came before it in the call, and
an answer may differ from the vendor's for that; over the same
positions it is the vendor's loop's token for token. The vendor also
keeps only the seconds whose frame changed enough (`pcost`): their KV is
dear, and the vectors are not, so cesium keeps every second.

It is off unless said, as the vendor's demo leaves it. What it costs:
a call with the camera on keeps 608 KiB a second of the host's pinned
memory, 1.4 GB for forty minutes, and nothing on the card. A question
costs the card its branch: a prompt of the call's and some hundred
seconds recalled (about 8,000 positions, read between the other calls'
seconds) and the room the door books for a call, until the answer is
said.

## Request parameters

[MiniCPM-o's](minicpm-o.md#request-parameters): `voice`, one of the
checkpoint's `assets/*.wav`, and `instructions`, `Streaming Omni
Conversation.` unless said, the vendor's own.

## What was measured

Against the checkpoint's own duplex loop, greedy, in float32, over 110 s
of microphone told two results: the backbone is the vendor's token for
token, all 542 of its tokens (the task it hands off, the results it reads
and what it says of them) and all 11 of its turns. The speech decoder's
codes are the vendor's for 113, to a tie in the vendor's own loop (its
two likeliest codes 0.1752 and 0.1746), after which they are trio's
own. The vendor's loop takes 100 ms a second of call, one call at a time.

Through the server, with calls that come and go at random (Poisson
arrivals, 45 s at the median, 20 ms of microphone a packet), at 96
slots and the flow at five steps, each call's p99 latency of a second
averaged over the calls
([bench/results/realtime-venus](https://github.com/justkyriecai/trio/tree/main/bench/results/realtime-venus)):

| Calls on the line | 1 | 32 | 48 | 56 | 64 | 72 |
|---|---|---|---|---|---|---|
| Realtime-Venus | 143 ms | 274 ms | 338 ms | 374 ms | 398 ms | 421 ms |

Every call was let in and answered whole. 99 % of the calls keep their
p99 within 443 ms of the end of each second up to 36 calls, and within
643 ms up to 72, the most that was run. The model is MiniCPM-o's
backbone, ear and speech decoder, and is as fast: what SGLang-Omni does
with MiniCPM-o on the same card is on
[MiniCPM-o's page](minicpm-o.md#what-was-measured). Nothing else serves
this model more than one call a card.

## Limits

- **A result waits for the next second.** It is read after the audio of
  the second it comes in, as the model was trained to read one, so the
  model hears it within about a second of the client sending it. The
  vendor's demo reads it at once, as a unit of text of its own between
  two seconds; trio keeps every call on its clock.
- **The client does the task.** The vendor's harness (Realtime-Venus-Harness:
  routing, agents, tracking what was delivered) is not part of trio; a
  client that does no tasks gets a call that is MiniCPM-o's.

- **What the vendor's harness is told of a task is the task in words.**
  Its demo gives it the model's raw tokens, and it finds the task in
  them itself; here trio finds it (as the harness would) and gives it
  the task, dated when the task was complete rather than when it began.
  And what the model said is acknowledged as played when it has gone out
  of the server as sound; the demo's browser acknowledges it as it plays
  it, a moment later.
- **What was measured is Realtime-Venus-Omni, by voice.** The calls
  under load were asked tasks and told no results; Realtime-Venus-Audio
  and calls with the camera on were not measured. In bf16, the
  precision it is served in, its text parts from the vendor's float32 at
  the 42nd token of the call held to it, as a greedy decoder's does.
- **A call keeps its last 120 seconds** as the vendor's loop keeps
  them, token for token: the oldest unit goes, a second's or a result's,
  and every result it was told keeps the window a unit longer. What it
  let go is kept only with `--remember`
  ([above](#ask-what-a-call-heard-and-saw)), on the host and not as KV.
- What is said of MiniCPM-o's [limits](minicpm-o.md#limits) holds here:
  a long call forgets its beginning, and a voice is one of the
  checkpoint's.
