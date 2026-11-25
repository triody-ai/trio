// A cesium server, as what the Mac can do: while the server serves calls, `realtime` is provided.
//
// The server is one you run: beside the app (`cesium serve <model>`, then http://127.0.0.1:8000) or on a
// machine with a card.  It is asked every few seconds how it is and what it serves; a capability is here
// for as long as the server has it, and the features that need it start and stop by that alone.
//
// A call is the same events over either of the server's wires (lib/cesium-wires.ts), in the shape of the OpenAI
// Realtime protocol (python/cesium/calls.py): `session.update` says who is called, and the model's voice comes
// back as it speaks.  `wire` names one; left to itself (`auto`) a call goes over a WebSocket to a server beside
// the Mac or on its network, and over WebRTC to one across the internet, where a WebSocket is not on time.
// `ice` is what finds the way there: STUN servers, or a TURN relay as `cesium serve --ice-server` writes one.

import type { Context } from 'cordis'
import type { Call, Ports } from '../src/types.ts'
import { near, webrtc, websocket, type Line } from './lib/cesium-wires.ts'

export const name = 'cesium'
export const title = 'Cesium server'
export const description = 'A cesium server you run: what it serves is what the Mac can do'
export const inject = ['magic']
export const provider = 'Cesium'
export const provides = ['realtime']
export const icon = 'server.rack'
export const defaults = {
  server: 'http://127.0.0.1:8000',
  voice: '',
  instructions: '',
  wire: 'auto',
  ice: 'stun:stun.cloudflare.com:3478',
}
export const choices = { wire: ['auto', 'websocket', 'webrtc'] }
export const labels = { ice: 'ICE servers' }
export const advanced = ['instructions', 'wire', 'ice']
export const secrets = ['key']

type Config = typeof defaults & { key: string }

const RATE = 24000
/** How often the server is asked how it is, in milliseconds. */
const EVERY = 3000

export function apply(ctx: Context, config: Config) {
  const base = config.server.replace(/\/+$/, '')
  const host = base.replace(/^\w+:\/\//, '')
  let model = ''
  const headers: Record<string, string> = config.key ? { Authorization: `Bearer ${config.key}` } : {}
  let withdraw: (() => unknown) | undefined // takes `realtime` back, while it is provided
  let last = ''

  /** Ask the server how it is and what it serves; provide what it serves, and say what was found. */
  async function look(): Promise<void> {
    let status: Record<string, unknown>
    try {
      const signal = AbortSignal.timeout(2000)
      const ready = await (await fetch(base + '/ready', { signal })).json()
      const models = await fetch(base + '/v1/models', { headers, signal })
      if (models.status === 401) {
        const cannot = `The server at ${host} asks for its key`
        status = { state: 'unauthorized', ok: false, says: cannot, cannot }
      } else {
        const served = (await models.json()).data[0]
        model = String(served.id).split('/').pop()!
        const calls = `${ready.sessions} of ${ready.sessions + ready.room} calls`
        status = {
          state: ready.status, // ready, full, closing, broken
          ok: served.pipelines.includes('realtime'),
          says: `${ready.status === 'ready' ? 'Ready' : `The server is ${ready.status}`} · ${model} · ${calls}`,
          cannot: served.pipelines.includes('realtime') ? undefined : `${model} is not a model to talk to`,
          serves: served.pipelines,
          voices: served.voices,
        }
      }
    } catch {
      const cannot = `No cesium server at ${host}`
      status = { state: 'unreachable', ok: false, says: cannot, cannot }
    }
    const said = JSON.stringify(status)
    if (ctx.fiber.uid === null) return // turned off while it asked: there is nobody to tell, and nothing to give
    if (said !== last) ctx.emit('magic/status', name, status)
    last = said
    const serves = Array.isArray(status.serves) && status.serves.includes('realtime')
    if (serves && !withdraw) withdraw = ctx.provide('realtime', { call })
    else if (!serves && withdraw) {
      withdraw()
      withdraw = undefined
    }
  }

  function call(ports: Ports): Call {
    const call = new ctx.magic.Call(ports)
    call.label = `${model} · ${host}`
    carry(call)
    return call
  }

  /** The wire a call goes over: the one named, or the one that is on time for where the server is.  A server
   *  out on the internet is called over WebRTC, and over a WebSocket when no way is found for that. */
  async function wire(): Promise<Line> {
    const wanted = config.wire === 'auto' ? (near(base) ? 'websocket' : 'webrtc') : config.wire
    if (wanted === 'websocket') return websocket(base, headers)
    try {
      return await webrtc(base, headers, config.ice.split(',').map((url) => url.trim()).filter(Boolean))
    } catch (error) {
      if (config.wire === 'webrtc') throw error
      console.error(`cesium: no call over WebRTC to ${host} (${(error as Error).message}); over a WebSocket instead`)
      return websocket(base, headers)
    }
  }

  /** Carry one call on a wire of its own, from when it is asked for until either side hangs up. */
  function carry(call: Call): void {
    let line: Line | undefined
    const say = (event: object) => line?.say(event)
    const mic = call.hear.find((stream) => stream.kind === 'audio')
    const pictures = call.hear.filter((stream) => stream.kind === 'image')
    let refused: string | undefined // what the server said last was wrong
    let due = 0 // when the voice already given has all been heard
    let skip = 0 // bytes of microphone to let go, once: the server asked for its frames that much later
    let told = 0 // selections already said, in the instructions the call began with

    async function event(event: any): Promise<void> {
      if (event.type === 'session.created') {
        // Who is called, and what the call is about: what is selected is said before it begins.
        const about = (await call.about?.first(200))?.data
        if (about !== undefined) told = 1
        const instructions = [config.instructions, about && `The user has selected this text on their screen:\n${about}`]
        say({
          type: 'session.update',
          session: { voice: config.voice || undefined, instructions: instructions.filter(Boolean).join('\n\n') },
        })
      } else if (event.type === 'session.updated') {
        if (event.session.frame_early_ms) skip += 2 * Math.round((event.session.frame_early_ms * RATE) / 1000)
        if (event.session.voice && call.state === 'connecting') {
          call.live()
          listen()
        }
      } else if (event.type === 'input_audio_buffer.speech_started') {
        call.say.truncate(ctx.magic.now()) // a model that does not yield on its own says when it is spoken over
      } else if (event.type === 'error') {
        if (event.error.code === 'not_supported') {
          // It takes no pictures and no text in a call: it is given none, and the screen is let go of.
          for (const stream of [...pictures, call.about]) stream?.close('this model only listens')
        } else {
          refused = event.error.message ?? event.error.code
        }
      }
    }

    /** A piece of the model's voice: due when what came before it has been heard. */
    function voice(pcm: Uint8Array): void {
      const at = Math.max(ctx.magic.now(), due)
      due = at + pcm.byteLength / 2 / RATE
      call.say.append({ at, data: pcm })
    }

    /** From when the other side picks up: the microphone as it comes, a frame of the screen as it changes,
     *  the selection when it changes. */
    function listen(): void {
      const since = call.since!
      mic?.subscribe({
        chunk: ({ at, data }) => {
          if (at < since) return // heard before the call was picked up
          let pcm = data as Uint8Array
          // Over a WebSocket the server cuts its frames from the bytes as they come, and may ask for them
          // later; over WebRTC a packet says where its sound belongs, and there is nothing to shift.
          if (skip && line?.name === 'websocket') {
            const gone = Math.min(skip, pcm.byteLength)
            skip -= gone
            pcm = pcm.subarray(gone)
          }
          if (pcm.byteLength) line?.hear(pcm, at)
        },
        close: (reason) => call.end(reason ?? 'The microphone closed'),
      })
      const item = (content: object) =>
        say({ type: 'conversation.item.create', item: { type: 'message', role: 'user', content: [content] } })
      for (const stream of pictures) {
        stream.subscribe({
          chunk: ({ data }) =>
            item({ type: 'input_image', image_url: 'data:image/jpeg;base64,' + Buffer.from(data as Uint8Array).toString('base64') }),
        })
      }
      let seen = 0
      call.about?.subscribe({
        chunk: ({ data }) => seen++ >= told && item({ type: 'input_text', text: data }),
      })
    }

    wire().then(
      (up) => {
        if (call.state === 'ended') return up.close() // hung up while it rang
        line = up
        if (up.name === 'webrtc') call.label += ' · WebRTC'
        up.on({
          event,
          voice,
          close: (reason) =>
            call.end(refused ?? (reason && `No cesium server at ${host}`) ?? (call.state === 'connecting' ? 'The server did not pick up' : undefined)),
        })
      },
      () => call.end(`No cesium server at ${host}`),
    )
    void call.closed.then(() => {
      line?.close()
      if (call.since !== undefined) {
        ctx.emit('magic/usage', { capability: 'realtime', provider: name, seconds: ctx.magic.now() - call.since })
      }
    })
  }

  const timer = setInterval(look, EVERY)
  void look()
  ctx.effect(() => () => clearInterval(timer))
}
