// MOSS-VL-Realtime, MOSI's model that looks, as what the Mac can do: with a key, `vision` is provided.
//
// A session is a WebSocket to wss://api.mosi.cn/v1/realtime?model=moss-vl-realtime-1.0
// (https://platform.moss.cn/docs/reference/vl-realtime).  It takes pictures and questions, in one numbered
// line, and gives text.  A picture is announced in JSON, and sent as bare bytes when the server says it is
// ready for them; nothing else is sent until it has said it took them.  A question is text.  The model answers
// as pictures go on arriving, never on a question alone.  One session at a time is all an account may have.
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
/** Seconds between pictures while an answer is owed: the model answers as they arrive. */
const EVERY = 1
/** Seconds between pictures of a screen that is changing, when nothing was asked. */
const IDLE = 3
/** Seconds an answer is waited for with a picture a second: a question that got none is not waited on for ever. */
const OWED = 20
/** Sessions begun one after another, with nothing to show for them, before the watching gives up. */
const AGAIN = 3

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

  /** Watch: the pictures and the questions go up in the order they came, and what it says comes back.
   *
   *  What the model has seen is all kept, and it can keep only so much: a picture a second of a screen would
   *  fill it in a minute or two.  So a picture goes up when the screen has changed, and not often; every second
   *  only while an answer is owed, since it answers as pictures arrive.  When it is full all the same, or its
   *  session is lost, another is begun where that one stopped, with the screen as it is now. */
  function watch(sees: { frames: Stream; asks: Stream }): Stream {
    const says = new ctx.magic.Stream('text')
    const questions: string[] = [] // asked, and not yet taken by a session
    let last: Uint8Array | undefined // the screen as it is now
    let over = false // whoever was watching has stopped
    let begun = 0 // sessions begun one after another without one of them getting anywhere
    let session: { ws: WebSocket; pump(): void } | undefined

    function open(): void {
      const ws = new WebSocket(base.replace(/^http/, 'ws') + '/v1/realtime?model=moss-vl-realtime-1.0', { headers } as never)
      const say = (event: object) => ws.readyState === WebSocket.OPEN && ws.send(JSON.stringify(event))
      const began = performance.now()
      let ready = false
      let going: { picture: Uint8Array } | { question: string } | undefined // what is on its way up
      let number = 0 // the next input's place in the line
      let shown: Uint8Array | undefined // the picture the model saw last
      let sent = -Infinity // when it was sent
      let owed = -Infinity // when the question still unanswered was asked
      let answered = false // whether its answer has begun
      let failed: string | undefined

      /** Send what is next, if anything is and nothing is on its way: a picture before any question, so that
       *  there is something to ask about; then questions; then the screen, as often as it is wanted. */
      function pump(): void {
        if (!ready || going || over) return
        const now = performance.now()
        const answering = now - owed < OWED * 1000
        const wanted = last && (!shown || (answering ? now - sent >= EVERY * 1000 : last !== shown && now - sent >= IDLE * 1000))
        if (questions.length && shown) {
          going = { question: questions[0] }
          say({ type: 'input.prompt', seq_no: number, prompt: questions[0], final: false })
        } else if (wanted) {
          going = { picture: last! }
          say({ type: 'input.frame', seq_no: number, timestamp: (now - began) / 1000, mime_type: 'image/jpeg' })
        }
      }

      ws.onmessage = ({ data }) => {
        const event = JSON.parse(data as string)
        if (event.type === 'session.created') {
          say({ type: 'session.configure', system_prompt: config.instructions || PROMPT, prompt: '', max_new_tokens: 256 })
        } else if (event.type === 'session.ready') {
          ready = true
          pump()
        } else if (event.type === 'input.frame.ready') {
          if (going && 'picture' in going) ws.send(going.picture)
        } else if (event.type === 'input.frame.accepted') {
          if (going && 'picture' in going) shown = going.picture
          sent = performance.now()
          begun = 0 // this one got somewhere
          number += 1
          going = undefined
          pump()
        } else if (event.type === 'input.prompt.accepted') {
          questions.shift()
          owed = performance.now()
          answered = false
          number += 1
          going = undefined
          pump()
        } else if (event.type === 'input.frame.rejected') {
          going = undefined // its place in the line was not taken
        } else if (event.type === 'response.text.delta') {
          if (owed > 0 && !answered) console.error(`moss-vl: began to answer in ${Math.round(performance.now() - owed)} ms`)
          answered = true
          says.append({ at: ctx.magic.now(), data: event.delta })
        } else if (event.type === 'response.done') {
          owed = -Infinity
          says.append({ at: ctx.magic.now(), data: '\n' }) // the end of an answer
        } else if (event.type === 'error') {
          failed = `MOSS-VL: ${event.message ?? 'it failed'} (${event.code ?? 'no code'})`
          console.error(`moss-vl: ${failed}`)
          // What was sent wrong is said and the session goes on; anything else, and this session is over.
          if (event.code === 'invalid_request') going = undefined
          else ws.close()
        }
      }
      ws.onerror = () => (failed ??= `No way to ${host}`)
      ws.onclose = () => {
        if (session?.ws !== ws) return
        session = undefined
        if (over) return
        // Full, timed out, or one too many at once because the last was still closing: another is begun, a
        // little later each time, and after a few with nothing to show for them the watching ends, saying why.
        if (++begun > AGAIN) return says.close(failed ?? `MOSS-VL at ${host} went away`)
        setTimeout(() => !over && open(), begun * 1000).unref()
      }
      session = { ws, pump }
    }

    sees.frames.subscribe({
      chunk: ({ data }) => {
        last = data as Uint8Array
        session?.pump()
      },
      close: (reason) => says.close(reason), // nothing to watch any more, and why
    })
    sees.asks.subscribe({
      chunk: ({ data }) => {
        questions.push(data as string)
        session?.pump()
      },
    })
    // The screen is looked at again on the clock: a picture that was wanted too soon is sent when it is time.
    const clock = setInterval(() => session?.pump(), 250)
    // Whoever watches stops by closing what it is told: the session goes with it.
    says.subscribe({
      close: () => {
        over = true
        clearInterval(clock)
        const ws = session?.ws
        if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'session.abort' }))
        ws?.close()
      },
    })
    open()
    return says
  }
}
