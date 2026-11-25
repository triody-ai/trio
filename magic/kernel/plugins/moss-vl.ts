// MOSS-VL-Realtime, MOSI's model that looks, as what the Mac can do: with a key, `vision` is provided.
//
// A session is a WebSocket to wss://api.mosi.cn/v1/realtime?model=moss-vl-realtime-1.0
// (https://platform.moss.cn/docs/reference/vl-realtime).  It takes pictures and questions, in one numbered
// line, and gives text.  A picture is announced in JSON, and sent as bare bytes when the server says it is
// ready for them; nothing else is sent until it has said it took them.  A question is text.  The model answers
// as pictures go on arriving, never on a question alone: so a picture is sent every second while a session
// is open, the last one again when the screen has not changed.
//
// It neither hears nor speaks: what is asked aloud is put into words by `transcribe`, and what it answers is
// said by `speak`, by whoever puts the three together.

import type { Context } from 'cordis'
import type { Stream } from '../src/types.ts'

export const name = 'moss-vl'
export const title = 'MOSS-VL'
export const description = 'A model by MOSI that watches a screen and answers questions about it, in text'
export const inject = ['magic']
export const provider = 'MOSI'
export const provides = ['vision']
export const icon = 'eye'
export const defaults = { instructions: '', server: 'https://api.mosi.cn' }
export const secrets = ['key']
export const account = 'mosi' // one key for everything of MOSI's
export const labels = { key: 'API key' }
export const advanced = ['instructions', 'server']

type Config = typeof defaults & { key: string }

const PROMPT = "You are watching the user's screen. Answer their questions about it briefly, as in conversation, in the language they ask in."
/** Seconds between pictures: the model answers as they arrive. */
const EVERY = 1

export function apply(ctx: Context, config: Config) {
  const base = config.server.replace(/\/+$/, '')
  const host = base.replace(/^\w+:\/\//, '')
  const headers = { Authorization: `Bearer ${config.key}` }

  if (!config.key) {
    const cannot = 'MOSS-VL needs your MOSI API key: add it in cesium-magic'
    return void ctx.emit('magic/status', name, { ok: false, says: 'Add your MOSI API key (platform.moss.cn)', cannot })
  }
  ctx.emit('magic/status', name, { ok: true, says: 'Ready · MOSS-VL-Realtime' })
  ctx.provide('vision', { watch })

  /** Watch: the pictures and the questions go up in the order they came, and what it says comes back. */
  function watch(sees: { frames: Stream; asks: Stream }): Stream {
    const says = new ctx.magic.Stream('text')
    const ws = new WebSocket(base.replace(/^http/, 'ws') + '/v1/realtime?model=moss-vl-realtime-1.0', { headers } as never)
    const say = (event: object) => ws.readyState === WebSocket.OPEN && ws.send(JSON.stringify(event))
    /** What is to go up, in order; one at a time is on its way, and the next waits for it to be taken. */
    const waiting: ({ picture: Uint8Array } | { question: string })[] = []
    let going: (typeof waiting)[number] | undefined
    let number = 0 // the next input's place in the line
    let began = 0
    let last: Uint8Array | undefined // the picture last seen, sent again while the screen keeps still
    let timer: NodeJS.Timeout | undefined
    let failed: string | undefined

    function next(): void {
      if (going || !waiting.length) return
      going = waiting.shift()!
      if ('question' in going) say({ type: 'input.prompt', seq_no: number, prompt: going.question, final: false })
      else say({ type: 'input.frame', seq_no: number, timestamp: (performance.now() - began) / 1000, mime_type: 'image/jpeg' })
    }
    /** A picture to go up.  One is enough to have waiting: a newer one takes the place of one not yet sent. */
    function picture(jpeg: Uint8Array): void {
      const stale = waiting.findIndex((input) => 'picture' in input)
      if (stale >= 0) waiting.splice(stale, 1)
      waiting.push({ picture: jpeg })
      next()
    }

    ws.onmessage = ({ data }) => {
      const event = JSON.parse(data as string)
      if (event.type === 'session.created') {
        say({ type: 'session.configure', system_prompt: config.instructions || PROMPT, prompt: '', max_new_tokens: 256 })
      } else if (event.type === 'session.ready') {
        began = performance.now()
        sees.frames.subscribe({ chunk: ({ data }) => picture((last = data as Uint8Array)), close: () => end() })
        sees.asks.subscribe({
          chunk: ({ data }) => {
            waiting.push({ question: data as string })
            next()
          },
        })
        timer = setInterval(() => last && !waiting.some((input) => 'picture' in input) && picture(last), EVERY * 1000)
      } else if (event.type === 'input.frame.ready') {
        if (going && 'picture' in going) ws.send(going.picture)
      } else if (event.type === 'input.frame.accepted' || event.type === 'input.prompt.accepted') {
        number += 1
        going = undefined
        next()
      } else if (event.type === 'input.frame.rejected') {
        going = undefined // its place in the line was not taken
        next()
      } else if (event.type === 'response.text.delta') {
        says.append({ at: ctx.magic.now(), data: event.delta })
      } else if (event.type === 'response.done') {
        says.append({ at: ctx.magic.now(), data: '\n' }) // the end of an answer
      } else if (event.type === 'error') {
        // What it has seen is all it can hold: the watching ends, and whoever watches may begin again.
        failed = `MOSS-VL: ${event.message ?? event.code}`
        if (event.code !== 'invalid_request') ws.close()
      }
    }

    const end = (reason?: string) => {
      failed ??= reason
      say({ type: 'session.abort' })
      ws.close()
    }
    ws.onerror = () => (failed ??= `No way to ${host}`)
    ws.onclose = () => {
      clearInterval(timer)
      says.close(failed)
    }
    // Whoever watches stops by closing what it is told: the session goes with it.
    says.subscribe({ close: () => ws.readyState <= WebSocket.OPEN && end() })
    return says
  }
}
