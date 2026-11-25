// MOSI's speech, as what the Mac can do: with a key, `speak` is provided.
//
// Words come a piece at a time, and are said a sentence at a time: a sentence is asked for as soon as it is
// whole (POST /v1/audio/speech, https://platform.moss.cn/docs/reference/speech), and its sound is passed on
// as it streams back, bare PCM whose rate the answer's headers say.  When what is being said is cut (its
// listener spoke over it), the sentence on its way is dropped, and those still waiting with it.

import type { Context } from 'cordis'
import type { Stream } from '../src/types.ts'
import { Resampler } from './lib/sound.ts'

export const name = 'moss-tts'
export const title = 'MOSS TTS'
export const description = 'Words into speech, by MOSI: a sentence at a time, as it is written'
export const inject = ['magic']
export const provider = 'MOSI'
export const provides = ['speak']
export const icon = 'speaker.wave.2'
export const defaults = { voice: '', model: 'moss-tts-2.0-flash-preview', server: 'https://api.mosi.cn' }
export const secrets = ['key']
export const account = 'mosi'
export const labels = { key: 'API key', voice: 'Voice ID' }
export const advanced = ['model', 'server']

type Config = typeof defaults & { key: string }

const RATE = 24000
/** Where a sentence ends, and the longest that is waited for one to. */
const END = /[。！？!?\n]|[.](?=\s|$)/
const LONGEST = 80

/** The rate of bare PCM, as an answer's headers say it: `audio/pcm;rate=24000`, or a header of its own. */
export function rate(headers: Headers): number {
  const said = /rate=(\d+)/.exec(headers.get('content-type') ?? '')?.[1] ?? headers.get('x-sample-rate') ?? headers.get('sample-rate')
  return Number(said) || RATE
}

export function apply(ctx: Context, config: Config) {
  const base = config.server.replace(/\/+$/, '')
  const headers = { Authorization: `Bearer ${config.key}`, 'Content-Type': 'application/json' }
  let voice = config.voice

  async function ready(): Promise<void> {
    if (!config.key) {
      const cannot = 'MOSS TTS needs your MOSI API key: add it in cesium-magic'
      return void ctx.emit('magic/status', name, { ok: false, says: 'Add your MOSI API key (platform.moss.cn)', cannot })
    }
    try {
      // It speaks in a voice it is told, and has none of its own: the first of the account's, unless one is named.
      if (!voice) {
        const voices = await (await fetch(base + '/v1/audio/voices?limit=20', { headers, signal: AbortSignal.timeout(8000) })).json()
        voice = voices?.data?.[0]?.id ?? ''
        if (!voice) throw new Error('the account has no voice to speak in')
      }
      ctx.emit('magic/status', name, { ok: true, says: `Ready · ${config.model}` })
      ctx.provide('speak', { say })
    } catch (error) {
      const why = `MOSS TTS: ${(error as Error).message}`
      ctx.emit('magic/status', name, { ok: false, says: why, cannot: why })
    }
  }

  function say(words: Stream, into: Stream): void {
    const waiting: string[] = []
    let pending = '' // words that are not yet a sentence
    let saying: AbortController | undefined
    let due = 0

    const sentence = (text: string) => {
      const clean = text.trim()
      if (!clean) return
      waiting.push(clean)
      if (!saying) void next()
    }

    async function next(): Promise<void> {
      const text = waiting.shift()
      if (!text || into.closed) return void (saying = undefined)
      const mine = (saying = new AbortController())
      try {
        const response = await fetch(base + '/v1/audio/speech', {
          method: 'POST',
          headers,
          signal: mine.signal,
          body: JSON.stringify({ model: config.model, input: text, voice_id: voice, stream: true, response_format: 'pcm', stream_format: 'audio' }),
        })
        if (!response.ok || !response.body) {
          const answer = await response.json().catch(() => ({}))
          throw new Error(answer?.error?.message ?? `MOSI answered ${response.status}`)
        }
        const gives = rate(response.headers)
        const down = gives === RATE ? undefined : new Resampler(gives, RATE)
        let odd: Uint8Array | undefined // half a sample, left over from the piece before
        for await (const piece of response.body as unknown as AsyncIterable<Uint8Array>) {
          if (mine.signal.aborted) return
          let pcm = odd ? Buffer.concat([odd, piece]) : piece
          odd = pcm.byteLength % 2 ? pcm.subarray(pcm.byteLength - 1) : undefined
          if (odd) pcm = pcm.subarray(0, pcm.byteLength - 1)
          if (!pcm.byteLength) continue
          const sound = down ? down.take(new Uint8Array(pcm)) : new Uint8Array(pcm)
          const at = Math.max(ctx.magic.now(), due)
          due = at + sound.byteLength / 2 / RATE
          into.append({ at, data: sound })
        }
      } catch (error) {
        if (!mine.signal.aborted) console.error(`moss-tts: ${(error as Error).message}`)
      }
      if (saying === mine) void next()
    }

    words.subscribe({
      chunk: ({ data }) => {
        pending += data as string
        for (;;) {
          const end = END.exec(pending)
          const cut = end ? end.index + end[0].length : pending.length > LONGEST ? pending.length : -1
          if (cut < 0) break
          sentence(pending.slice(0, cut))
          pending = pending.slice(cut)
        }
      },
      close: () => sentence(pending),
    })
    // Cut: its listener spoke over it.  What is on its way and what was waiting are no longer to be said.
    into.subscribe({
      truncate: () => {
        waiting.length = 0
        pending = ''
        due = 0
        saying?.abort()
        saying = undefined
      },
    })
  }

  void ready()
}
