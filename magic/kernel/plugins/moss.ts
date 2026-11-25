// MOSS-Live, MOSI's full-duplex model, as what the Mac can do: with a key, `realtime` is provided, and `live`.
//
// A call is a WebSocket to wss://api.mosi.cn/v1/realtime (https://platform.moss.cn/docs/reference/moss-live).
// Its words are JSON, `{action, ...}` up and `{action, data}` down; its sound is not: the microphone goes up as
// bare binary frames of PCM16 at 16 kHz, without pause, and the voice comes down as binary frames, each
// announced by a `response.audio.context`.  The model hears itself spoken over and says so
// (`response.audio.stop`): what was said and not yet heard is cut.
//
// It sees as it hears, when it is shown something: a stream of video (H.264, a frame a binary frame) beside
// the sound.  For that the binary frames are tagged, each with a first byte that says what it is (`media.mode`):
// 0x00 sound, 0x06 the screen, and a frame of the screen then says when it was taken, counted in samples of
// the microphone, and whether it stands alone.  It takes no pictures, only video, so a screen is asked for as
// video.  It looks at the video about once a second, at a size it is told.
//
// It is billed by the minute a call is open.

import type { Context } from 'cordis'
import type { Call, Ports } from '../src/types.ts'
import { Resampler } from './lib/sound.ts'

export const name = 'moss'
export const title = 'MOSS-Live'
export const description = 'A voice by MOSI that listens and answers at once, and sees what it is shown. Billed by the minute, to your key'
export const inject = ['magic']
export const provider = 'MOSI'
export const provides = ['realtime', 'live']
export const icon = 'cloud'
export const defaults = { voice: '', instructions: '', server: 'https://api.mosi.cn' }
export const secrets = ['key']
export const account = 'mosi' // one key for everything of MOSI's
export const labels = { key: 'API key' }
export const advanced = ['instructions', 'server']

type Config = typeof defaults & { key: string; serves?: string[] }

/** What the Mac's streams carry, and what MOSS hears at. */
const RATE = 24000
const HEARS = 16000
/** The screen as it is sent: frames a second, the longest side MOSS takes, and how often one stands alone. */
const FILM = { codecs: ['h264'], fps: 2, max_long_side: 960, keyframe_interval_ms: 10000 }
const SCREEN = 0x06

/** Whether a frame of H.264 stands alone: it begins with what is needed to read it (a parameter set), or is
 *  itself a picture that needs no other.  Its units are looked for where they must be, at its beginning. */
export function alone(frame: Uint8Array): boolean {
  for (let i = 0; i + 3 < Math.min(frame.byteLength, 256); i++) {
    if (frame[i] !== 0 || frame[i + 1] !== 0 || frame[i + 2] !== 1) continue
    const unit = frame[i + 3] & 0x1f
    if (unit === 7 || unit === 5) return true
    if (unit === 1) return false
  }
  return false
}

export function apply(ctx: Context, config: Config) {
  const base = config.server.replace(/\/+$/, '')
  const host = base.replace(/^\w+:\/\//, '')
  const headers = { Authorization: `Bearer ${config.key}` }
  let withdraw: (() => unknown)[] | undefined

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
    if (ctx.fiber.uid === null) return // turned off while it asked: there is nobody to tell, and nothing to give
    ctx.emit('magic/status', name, status)
    // The abilities it was chosen for, of those it has: another model may be the one that only talks.
    if (status.ok && !withdraw) withdraw = (config.serves ?? provides).map((ability) => ctx.provide(ability, { call }))
    else if (!status.ok && withdraw) {
      for (const one of withdraw) one()
      withdraw = undefined
    }
    if (!status.ok && config.key) setTimeout(() => void look(), 30000).unref()
  }

  function call(ports: Ports): Call {
    const call = new ctx.magic.Call(ports, 'video')
    call.label = `MOSS-Live · ${host}`
    carry(call)
    return call
  }

  function carry(call: Call): void {
    const ws = new WebSocket(base.replace(/^http/, 'ws') + '/v1/realtime?model=moss-live-1.0', { headers } as never)
    ws.binaryType = 'arraybuffer'
    const say = (action: string, more: object = {}) => ws.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ action, ...more }))
    const mic = call.hear.find((stream) => stream.kind === 'audio')
    const film = call.hear.find((stream) => stream.kind === 'video')
    // Video cannot be read from its middle: until it can be sent, what is kept is the last frame that stands
    // alone and those after it.
    let reel: { at: number; data: Uint8Array }[] | undefined = []
    const show = (frame: { at: number; data: Uint8Array }) => {
      const head = Buffer.alloc(10)
      head[0] = SCREEN
      head.writeBigUInt64LE(BigInt(Math.max(0, Math.round((frame.at - call.since!) * HEARS))), 1)
      head[9] = alone(frame.data) ? 1 : 0
      if (ws.readyState === WebSocket.OPEN) ws.send(Buffer.concat([head, frame.data]))
    }
    film?.subscribe({
      chunk: ({ at, data }) => {
        const frame = { at, data: data as Uint8Array }
        if (!reel) return show(frame)
        if (alone(frame.data)) reel = []
        else if (!reel.length) return // nothing it could be read after
        reel.push(frame)
      },
      close: () => say('video.state', { source: 'screen', enabled: false }),
    })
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
        steps.push(() => {
          if (film) say('media.mode', { binary_protocol: 'tagged-v1' })
          say('media.configure', {
            output_audio: { format: 'pcm16', sample_rate: RATE },
            playback: 'server',
            // What it is sent, and what it looks at of it: all of it, not the half it would by itself.
            ...(film ? { video: { stream: FILM, max_long_side: FILM.max_long_side, jpeg_quality: 0.9 } } : {}),
          })
        })
        next()
      } else if (event.action === 'voice_changed' || event.action === 'session.updated' || event.action === 'media.configured') {
        if (typeof wrong === 'string' && wrong) return end(`MOSS: ${wrong}`)
        if (event.action === 'media.configured' && film) {
          const takes = event.data?.video?.stream
          if (!takes?.codec) film.close('MOSS-Live would not take the screen')
          else console.error(`moss: the screen as ${takes.codec}, ${takes.fps} frames a second, ${takes.max_long_side} at its longest`)
        }
        next()
      } else if (event.action === 'input.speech.stopped' || event.action === 'input.speech.started') {
        call.think(event.action === 'input.speech.stopped') // heard out, it owes an answer; spoken to again, not yet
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
      const since = call.since!
      if (film && !film.closed) {
        say('video.state', { source: 'screen', enabled: true })
        const kept = reel!
        reel = undefined
        kept.forEach(show)
      }
      const tag = film ? [Buffer.from([0x00])] : [] // tagged, sound says so too, whether or not the screen is still shown
      mic?.subscribe({
        chunk: ({ at, data }) => {
          if (at < since || ws.readyState !== WebSocket.OPEN) return
          const pcm = down.take(data as Uint8Array)
          ws.send(film ? Buffer.concat([...tag, pcm]) : pcm)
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
