// MOSS-Live, MOSI's full-duplex voice model, as what the Mac can do: with a key, `realtime` is provided.
//
// A call is a WebSocket to wss://api.mosi.cn/v1/realtime (https://platform.moss.cn/docs/reference/moss-live).
// Its words are JSON, `{action, ...}` up and `{action, data}` down; its sound is not: the microphone goes up as
// bare binary frames of PCM16 at 16 kHz, without pause, and the voice comes down as binary frames, each
// announced by a `response.audio.context`.  The model hears itself spoken over and says so
// (`response.audio.stop`): what was said and not yet heard is cut.
//
// It is billed by the minute a call is open.  It takes no pictures in a call, only a stream of video, which
// is not sent yet: the screen it is offered is let go of.

import type { Context } from 'cordis'
import type { Call, Ports } from '../src/types.ts'
import { Resampler } from './lib/sound.ts'

export const name = 'moss'
export const title = 'MOSS-Live'
export const description = 'A voice by MOSI that listens and answers at once. Billed by the minute, to your key'
export const inject = ['magic']
export const provider = 'MOSI'
export const provides = ['realtime']
export const icon = 'cloud'
export const defaults = { voice: '', instructions: '', server: 'https://api.mosi.cn' }
export const secrets = ['key']
export const account = 'mosi' // one key for everything of MOSI's
export const labels = { key: 'API key' }
export const advanced = ['instructions', 'server']

type Config = typeof defaults & { key: string }

/** What the Mac's streams carry, and what MOSS hears at. */
const RATE = 24000
const HEARS = 16000

export function apply(ctx: Context, config: Config) {
  const base = config.server.replace(/\/+$/, '')
  const host = base.replace(/^\w+:\/\//, '')
  const headers = { Authorization: `Bearer ${config.key}` }
  let withdraw: (() => unknown) | undefined

  /** Whether the key is one MOSI takes: asked once, with the lightest thing there is to ask. */
  async function look(): Promise<void> {
    let status: { ok: boolean; says: string; cannot?: string }
    if (!config.key) {
      status = { ok: false, says: 'Add your MOSI API key (platform.moss.cn)', cannot: 'MOSS needs your API key: add it in cesium-magic' }
    } else {
      try {
        const voices = await fetch(base + '/v1/audio/voices?limit=1', { headers, signal: AbortSignal.timeout(5000) })
        status = voices.ok
          ? { ok: true, says: 'Ready · MOSS-Live' }
          : { ok: false, says: `MOSI refused the key (${voices.status})`, cannot: 'MOSI refused the API key' }
      } catch {
        status = { ok: false, says: `No way to ${host}`, cannot: `No way to ${host}` }
      }
    }
    ctx.emit('magic/status', name, status)
    if (status.ok && !withdraw) withdraw = ctx.provide('realtime', { call })
    else if (!status.ok && withdraw) {
      withdraw()
      withdraw = undefined
    }
    if (!status.ok && config.key) setTimeout(() => void look(), 30000).unref()
  }

  function call(ports: Ports): Call {
    const call = new ctx.magic.Call(ports)
    call.label = `MOSS-Live · ${host}`
    carry(call)
    return call
  }

  function carry(call: Call): void {
    const ws = new WebSocket(base.replace(/^http/, 'ws') + '/v1/realtime?model=moss-live-1.0', { headers } as never)
    ws.binaryType = 'arraybuffer'
    const say = (action: string, more: object = {}) => ws.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ action, ...more }))
    const mic = call.hear.find((stream) => stream.kind === 'audio')
    const down = new Resampler(RATE, HEARS)
    let failed: string | undefined
    let due = 0 // when the voice already given has all been heard
    /** What is still to be settled before the microphone is opened, in the order it is asked. */
    const steps: (() => void)[] = []
    const next = () => (steps.shift() ?? listen)()

    ws.onopen = () => say('attach_session', { session_id: null })
    ws.onmessage = async ({ data }) => {
      if (typeof data !== 'string') {
        // A piece of the voice, PCM16 at the rate asked for: due when what came before it has been heard.
        const pcm = new Uint8Array(data as ArrayBuffer)
        const at = Math.max(ctx.magic.now(), due)
        due = at + pcm.byteLength / 2 / RATE
        return call.say.append({ at, data: pcm })
      }
      const event = JSON.parse(data)
      const wrong = event.data?.error
      if (event.action === 'session_attached') {
        // Who is called, and what the call is about: what is selected is said before it begins.
        const about = (await call.about?.first(200))?.data
        const instructions = [config.instructions, about && `The user has selected this text on their screen:\n${about}`]
          .filter(Boolean)
          .join('\n\n')
        if (config.voice) steps.push(() => say('change_voice', { voice_name: config.voice }))
        if (instructions) steps.push(() => say('session.update', { session: { instructions } }))
        // The voice at the Mac's own rate, and the server keeping its own count of what was played.
        steps.push(() => say('media.configure', { output_audio: { format: 'pcm16', sample_rate: RATE }, playback: 'server' }))
        next()
      } else if (event.action === 'voice_changed' || event.action === 'session.updated' || event.action === 'media.configured') {
        if (typeof wrong === 'string' && wrong) return end(`MOSS: ${wrong}`)
        next()
      } else if (event.action === 'response.audio.stop') {
        call.say.truncate(ctx.magic.now()) // it was spoken over
        due = 0
      } else if (event.action === 'error') {
        failed = `MOSS: ${wrong?.message ?? wrong?.code ?? 'it failed'}`
      } else if (event.action === 'session.closing') {
        failed ??= event.data?.reason && `MOSS: ${event.data.reason}`
      }
    }

    /** Everything is settled: the microphone is on, and goes up for as long as the call lasts. */
    function listen(): void {
      say('mic_state', { enabled: true })
      call.live()
      // It takes sound alone: the screen it was offered is let go of.
      for (const stream of call.hear) if (stream.kind === 'image') stream.close('this model only listens')
      const since = call.since!
      mic?.subscribe({
        chunk: ({ at, data }) => {
          if (at >= since && ws.readyState === WebSocket.OPEN) ws.send(down.take(data as Uint8Array))
        },
        close: (reason) => call.end(reason ?? 'The microphone closed'),
      })
    }

    const end = (reason?: string) => {
      failed ??= reason
      ws.close()
    }
    ws.onerror = () => (failed ??= `No way to ${host}`)
    ws.onclose = (close) =>
      call.end(failed ?? (call.state === 'connecting' ? `MOSS did not pick up${close.reason ? `: ${close.reason}` : ''}` : undefined))
    void call.closed.then(() => {
      ws.close()
      if (call.since !== undefined) {
        ctx.emit('magic/usage', { capability: 'realtime', provider: name, seconds: ctx.magic.now() - call.since })
      }
    })
  }

  void look()
}
