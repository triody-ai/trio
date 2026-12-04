# Realtime-Venus

Realtime-Venus is Ant Group's and Tsinghua University's full-duplex
model that hands off what takes long. It is
[MiniCPM-o](minicpm-o.md), trained further: it takes a call a second at
a time, hears it and sees what the camera shows, and speaks or listens
of its own accord. Asked for something it cannot answer at once, it says
a task (`<delegate>` ... `</delegate>`), which is never spoken, and goes
on talking. Whoever does the task tells it the result (`<backend>` ...
`</backend>`), and the model speaks of it when it will.

cesium serves it as MiniCPM-o's call on `/v1/realtime`, the whole model,
with the task as OpenAI's Realtime API says a function call: the line
asks the client to call `delegate`, and the client gives the result
back as the function's output. Doing the task is the client's, as it is
in any Realtime session with tools: an agent, a search, a person.

The repository holds two models, a folder each. Realtime-Venus-Omni
sees and hears; Realtime-Venus-Audio was trained for audio alone and
has MiniCPM-o's layout, eye included. Either is served by its folder.

## What you need

- **A GPU.** What a call sets aside is MiniCPM-o's, about 1.7 GB on the
  backbone's 8192 positions, and 4 MB more: the room a second has to
  carry a result in.
- **The `minicpm-o` extra**, as for MiniCPM-o:

    ```bash
    pip install 'cesium-engine[minicpm-o]'
    ```

## Serve it

```bash
cesium serve inclusionAI/Realtime-Venus/Realtime-Venus-Omni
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

The model reads it with the next second of the microphone, after that
second's audio, as it was trained to, and speaks of it then or later, as
it judges. No `response.create` is needed (`session.capabilities` says
`auto_tool_reply_generation`). A result is at most 254 tokens: the
vendor's own harness keeps one to three sentences. One with nothing to
say, or longer, is refused with `invalid_event`, and the call goes on.
The markers that frame a task or a result are taken out of a result
before it is read, as the vendor's harness takes them out.

What the model says of a task is not in the transcript and is not
spoken. A turn that ends inside a task hands nothing off.

## Request parameters

[MiniCPM-o's](minicpm-o.md#request-parameters): `voice`, one of the
checkpoint's `assets/*.wav`, and `instructions`, `Streaming Omni
Conversation.` unless said, the vendor's own.

## Limits

- **A result waits for the next second.** It is read after the audio of
  the second it comes in, as the model was trained to read one, so the
  model hears it within about a second of the client sending it. The
  vendor's demo reads it at once, as a unit of text of its own between
  two seconds; cesium keeps every call on its clock.
- **The client does the task.** The vendor's harness (Realtime-Venus-Harness:
  routing, agents, tracking what was delivered) is not part of cesium; a
  client that does no tasks gets a call that is MiniCPM-o's.
- The checkpoint's long-video memory (`memory_adapter`) is not served:
  a call is held in the backbone's 8192 positions, as MiniCPM-o's is.
- What is said of MiniCPM-o's [limits](minicpm-o.md#limits) holds here:
  a long call forgets its beginning, and a voice is one of the
  checkpoint's.
