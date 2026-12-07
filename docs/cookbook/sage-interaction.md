# Sage-Interaction

Sage-Interaction is Shanghai AI Lab's and InternLM's 9B full-duplex model
that hands a task to a backend while the call goes on. It is
[MiniCPM-o 4.5](minicpm-o.md), trained further: it takes a call a second at
a time, hears it and sees what the camera shows, and speaks, listens, or
hands a task off of its own accord. The handoff is `<|delegate|>`, the
action of the unit, and the words of the task that follow it. They are
never spoken. Whoever does the task tells the result back, and the model
speaks of it when it will.

trio serves it as MiniCPM-o's call on `/v1/realtime`, the same session
[Realtime-Venus](realtime-venus.md) hands a task off on. The line asks the
client to call `delegate`, and the client gives the result back as the
function's output. What differs is the checkpoint's tokens, not the
session. Realtime-Venus says `<delegate>` ... `</delegate>` and reads a
result between `<backend>` and `</backend>`. Sage-Interaction's handoff
has no end token of its own: the unit's terminator closes it, and a
result is the tool turn the checkpoint was trained on
(`<|im_start|>tool`, the JSON, `<|im_end|>`), which is what its SFT calls
`tool_content_before` and what its demo feeds back.

Doing the task is the client's, or the server's, by an OpenAI-compatible
backend ([below](#let-the-server-do-the-tasks)). The camera is
MiniCPM-o's. FD-Bench and the official Time Speak scheduler are not part
of this serving.

## What you need

- **A GPU**, as for MiniCPM-o. Nothing here was measured on one: the
  weights are the same size as MiniCPM-o 4.5, and a call sets aside what
  MiniCPM-o does, plus the room the ear sets aside to read a result.
- **The `minicpm-o` extra**:

    ```bash
    pip install 'trio-engine[minicpm-o]'
    ```

The weights are
[internlm/Sage-Interaction](https://huggingface.co/internlm/Sage-Interaction)
(ModelScope: `Shanghai_AI_Laboratory/Sage-Interaction`).

## Serve it

```bash
trio serve internlm/Sage-Interaction
```

`--sessions`, `--context` and `--flow-steps` are
[MiniCPM-o's](minicpm-o.md#serve-it). `--remember` is
[Realtime-Venus's](realtime-venus.md#ask-what-a-call-heard-and-saw) memory,
and is refused: this checkpoint keeps none.

## Use it

A call is [MiniCPM-o's](minicpm-o.md#use-it): PCM16 at 16 kHz in, at
24 kHz out, a tenth of a second a frame, a camera if you like. The line
says the tool when it opens, the same tool Realtime-Venus's line says:

```json
{"type": "session.created", "session": {"tools": [{"type": "function", "name": "delegate", "parameters": {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}, "...": "..."}], "...": "..."}}
```

When the model hands a task off, the line asks for it, and the call goes
on meanwhile:

```json
{"type": "response.output_item.done", "item": {"type": "function_call", "name": "delegate", "call_id": "call_1_1", "arguments": "{\"task\": \"Look up the weather in Singapore\"}"}}
```

The task is the text between `<|delegate|>` and the unit's terminator. A
span that is exactly `{"query": "..."}`, which is the payload the
checkpoint was trained to say, is asked as that query. Any other text is
asked as itself. None of the span is in the transcript, and none of it is
spoken.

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

The model reads it as soon as it may be told one, by the same rule as
Realtime-Venus: at once if it is listening and has answered every second
it heard, as a unit of text of its own between two seconds, and otherwise
when the turn it is saying is over. What it reads is

```text
<|im_start|>tool
{"type":"delegate_result","task_id":"call_1_1","status":"ok","query":"Look up the weather in Singapore","content":"<the result>"}<|im_end|>
```

`task_id` is the function call's `call_id`. No `response.create` is
needed. A result with nothing to say, or a tool turn longer than 256
tokens, is refused with `invalid_event`, and the call goes on.

## Let the server do the tasks

`--delegate` is an OpenAI-compatible base URL, or a JSON file with
`backend_base_url` and `backend_model_name`. The server posts one chat
completion per task. The user message is
`{"type":"delegate","task_id","query"}`. A reply of `{"content":"..."}`
is that content, and any other text is itself. The result is told into
the open call as a client's would be, and the line says the same events.

```bash
trio serve internlm/Sage-Interaction --delegate https://api.example/v1
```

The model name for a bare URL is `TRIO_BACKEND_MODEL`, or `backend`. A
file may also set `backend_max_tokens` (256), `backend_timeout_seconds`
(60) and `max_pending_delegations` (4). One more task than that is told
back as a failure, and the call goes on. A key, if the backend wants one,
is `TRIO_BACKEND_API_KEY` in the environment, not in the file.

This is not the vendor's demo server. Its voice activity, echo
cancellation and reminder clock are not ported, and neither is the way
its decoder forces the characters `{"query":` after `<|delegate|>`. The
span is whatever the model says.

## Request parameters

[MiniCPM-o's](minicpm-o.md#request-parameters): `voice`, one of the
checkpoint's `assets/*.wav`, and `instructions`, `Streaming Omni
Conversation.` unless said.

## Limits

- **No GPU run is reported here.** Correctness on a CPU is the tiny
  checkpoint and a mock backend: the model is served as MiniCPM-o's call,
  `<|delegate|>` is not spoken, the client is asked `delegate` as
  Realtime-Venus's client is, and the mock's reply is read back into the
  open session as the tool turn.
- **FD-Bench and Time Speak are not served.** The paper's full-duplex
  scores and the official scheduler for reminders are deferred.
- **A call keeps its last 120 seconds**, as MiniCPM-o does. `--remember`
  is refused.
- What is said of MiniCPM-o's [limits](minicpm-o.md#limits) holds here.
