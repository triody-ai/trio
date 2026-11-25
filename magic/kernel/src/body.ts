// The body: the Mac's microphone, screen, selection, speaker and island, as the shell gives them.
//
// Each part is a port.  Opening it asks the shell for a stream of that part and gives the kernel's end of it;
// closing that end tells the shell to stop.  Nothing here knows what a call is: it carries streams.

import type { Context } from 'cordis'
import { AUDIO_RATE, Stream, type Kind } from './stream.ts'
import { Call } from './call.ts'
import { now, sync } from './clock.ts'
import type { Activity } from './types.ts'
import type { Message, Wire } from './wire.ts'

export const name = 'body'

export function apply(ctx: Context, config: { wire: Wire }) {
  const { wire } = config
  const open = new Map<number, Stream>() // the streams the shell holds the other end of
  const ids = new WeakMap<Stream, number>()
  let next = 1

  /** A part of the body, in the forms it can be had in: the first, unless another of them is asked for. */
  function port(part: string, kinds: Kind[], rate: number | undefined, toShell: boolean) {
    return {
      open(as?: Kind): Stream {
        const kind = as && kinds.includes(as) ? as : kinds[0]
        const stream = new Stream(kind, rate)
        const id = next++
        open.set(id, stream)
        ids.set(stream, id)
        wire.send({ op: 'open', stream: id, port: part, kind })
        stream.subscribe({
          chunk: toShell ? (chunk) => wire.sendChunk(id, chunk) : undefined,
          truncate: toShell ? (at) => wire.send({ op: 'truncate', stream: id, at }) : undefined,
          // Closed here, the shell is told; closed by the shell, it knows.
          close: () => open.delete(id) && wire.send({ op: 'close', stream: id }),
        })
        return stream
      },
    }
  }

  wire.onchunk = (id, chunk) => {
    const stream = open.get(id)
    if (!stream) return // what the shell was still sending as the stream closed
    stream.append(stream.kind === 'text' ? { at: chunk.at, data: new TextDecoder().decode(chunk.data) } : chunk)
  }

  wire.onmessage = (message: Message) => {
    if (message.op === 'hello') {
      sync(message.now as number)
    } else if (message.op === 'close') {
      const stream = open.get(message.stream as number)
      open.delete(message.stream as number)
      stream?.close(message.reason as string | undefined)
      return
    } else if (message.op === 'key') {
      ctx.emit('hotkey/tap', message.key as string)
      return
    }
    ctx.emit('shell/message', message)
  }

  const island = {
    show(activity: Activity): () => void {
      const id = next++
      const tell = () =>
        wire.send({
          op: 'activity',
          id,
          state: activity.state,
          reason: activity.reason,
          label: activity.label,
          thinking: activity.thinking || undefined,
          hear: id_of(activity.hear?.find((stream) => stream.kind === 'audio' && !stream.closed)),
          sees: id_of(activity.hear?.find((stream) => (stream.kind === 'image' || stream.kind === 'video') && !stream.closed)),
          say: id_of(activity.say),
        })
      const stop = activity.watch(tell)
      tell()
      return () => {
        stop()
        if (activity.state !== 'ended') wire.send({ op: 'activity', id, state: 'ended' })
      }
    },
  }
  const id_of = (stream?: Stream) => (stream ? ids.get(stream) : undefined)

  ctx.provide('magic', { Stream, Call, now })
  ctx.provide('shell', { send: (message: Message) => wire.send(message) })
  ctx.provide('mic', port('mic', ['audio'], AUDIO_RATE, false))
  ctx.provide('screen', port('screen', ['image', 'video'], undefined, false))
  ctx.provide('selection', port('selection', ['text'], undefined, false))
  ctx.provide('speaker', port('speaker', ['audio'], AUDIO_RATE, true))
  ctx.provide('island', island)
}
