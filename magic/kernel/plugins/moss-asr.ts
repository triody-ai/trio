// MOSI's transcription, as what the Mac can do: with a key, `transcribe` is provided.
//
// MOSI transcribes a file, not a stream (https://platform.moss.cn/docs/reference/transcriptions), so what is
// heard is cut into the things that were said: speech begins when the sound rises, and ends when it has been
// quiet for a moment; what lies between is sent as a WAV, and comes back as its words.  That costs the length
// of the pause and of the round trip before an answer can begin, which a model that hears as it goes would not.

import type { Context } from 'cordis'
import type { Stream } from '../src/types.ts'
import { loudness } from './lib/sound.ts'

export const name = 'moss-asr'
export const title = 'MOSS Transcribe'
export const description = 'Speech into words, by MOSI: each thing you say, when you have said it'
export const inject = ['magic']
export const provider = 'MOSI'
export const provides = ['transcribe']
export const icon = 'text.bubble'
export const defaults = { server: 'https://api.mosi.cn' }
export const secrets = ['key']
export const account = 'mosi'
export const labels = { key: 'API key' }
export const advanced = ['server']

type Config = typeof defaults & { key: string }

const RATE = 24000
/** How loud speech is, at the least: an RMS, of full scale. */
const SPEECH = 0.02
/** Seconds of quiet that end what is being said, and the shortest thing that counts as said. */
const PAUSE = 0.5
const LEAST = 0.3
/** Seconds kept from before the sound rose: a word's beginning is quieter than its middle. */
const BEFORE = 0.3

/** PCM16 mono as a WAV file. */
export function wav(pcm: Uint8Array, rate: number): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(new ArrayBuffer(44 + pcm.byteLength))
  const view = new DataView(out.buffer)
  const ascii = (at: number, text: string) => [...text].forEach((letter, i) => view.setUint8(at + i, letter.charCodeAt(0)))
  ascii(0, 'RIFF')
  view.setUint32(4, 36 + pcm.byteLength, true)
  ascii(8, 'WAVEfmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true) // PCM
  view.setUint16(22, 1, true) // one channel
  view.setUint32(24, rate, true)
  view.setUint32(28, rate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  ascii(36, 'data')
  view.setUint32(40, pcm.byteLength, true)
  out.set(pcm, 44)
  return out
}

export function apply(ctx: Context, config: Config) {
  const base = config.server.replace(/\/+$/, '')
  if (!config.key) {
    const cannot = 'MOSS Transcribe needs your MOSI API key: add it in cesium-magic'
    return void ctx.emit('magic/status', name, { ok: false, says: 'Add your MOSI API key (platform.moss.cn)', cannot })
  }
  ctx.emit('magic/status', name, { ok: true, says: 'Ready · moss-transcribe-diarize-pro' })
  ctx.provide('transcribe', { listen })

  function listen(sound: Stream): Stream {
    const said = new ctx.magic.Stream('text')
    let before: Uint8Array[] = [] // the quiet just heard, in case it was the beginning of a word
    let speech: Uint8Array[] | undefined // what is being said, while something is
    let began = 0
    let quiet = 0 // seconds of quiet since the last sound of it

    sound.subscribe({
      chunk: ({ at, data }) => {
        const pcm = data as Uint8Array
        const seconds = pcm.byteLength / 2 / RATE
        const loud = loudness(pcm) >= SPEECH
        if (!speech) {
          before.push(pcm)
          while (before.length * seconds > BEFORE) before.shift()
          if (!loud) return
          speech = before
          before = []
          began = at
          quiet = 0
          return said.append({ at, data: '' }) // someone has begun to speak
        }
        speech.push(pcm)
        quiet = loud ? 0 : quiet + seconds
        if (quiet < PAUSE) return
        const whole = speech
        speech = undefined
        const length = whole.reduce((bytes, piece) => bytes + piece.byteLength, 0)
        if (length / 2 / RATE - quiet >= LEAST) void words(whole, length, began)
      },
      close: () => said.close(),
    })

    async function words(pieces: Uint8Array[], length: number, at: number): Promise<void> {
      const pcm = new Uint8Array(length)
      pieces.reduce((offset, piece) => (pcm.set(piece, offset), offset + piece.byteLength), 0)
      const form = new FormData()
      form.set('model', 'moss-transcribe-diarize-pro')
      form.set('response_format', 'json')
      form.set('file', new Blob([wav(pcm, RATE)], { type: 'audio/wav' }), 'said.wav')
      const asked = performance.now()
      try {
        const response = await fetch(base + '/v1/audio/transcriptions', {
          method: 'POST',
          headers: { Authorization: `Bearer ${config.key}` },
          body: form,
          signal: AbortSignal.timeout(20000),
        })
        const answer = await response.json()
        if (!response.ok) throw new Error(answer?.error?.message ?? `MOSI answered ${response.status}`)
        const text = String(answer.text ?? '').trim()
        // How long the words took: it is what an answer waits for, after the pause that ended the question.
        console.error(`moss-asr: ${(length / 2 / RATE).toFixed(1)} s of sound, its words in ${Math.round(performance.now() - asked)} ms`)
        if (text) said.append({ at, data: text })
      } catch (error) {
        console.error(`moss-asr: ${(error as Error).message}`)
      }
    }
    return said
  }
}
