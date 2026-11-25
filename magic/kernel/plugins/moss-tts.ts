// MOSI's speech, as what the Mac can do: with a key, `speak` is provided.
//
// Words come a piece at a time, and are said a sentence at a time: a sentence is asked for as soon as it is
// whole (POST /v1/audio/speech, https://platform.moss.cn/docs/reference/speech), and its sound is passed on
// as it streams back, bare PCM whose rate and channels the answer's headers say.  When what is being said is cut (its
// listener spoke over it), the sentence on its way is dropped, and those still waiting with it.

import type { Context } from 'cordis'
import type { Stream } from '../src/types.ts'
import { speak } from './lib/speech.ts'

export const name = 'moss-tts'
export const title = 'MOSS TTS'
export const description = 'Words into speech, by MOSI: a sentence at a time, as it is written'
export const inject = ['magic']
export const provider = 'MOSI'
export const provides = ['speak']
export const icon = 'speaker.wave.2'
export const defaults = { voice: '', model: 'moss-tts-2.0-flash-preview', server: 'https://api.mosi.cn' }
export const choices = { model: ['moss-tts-2.0-flash-preview', 'moss-tts-1.5-flash'] }
export const secrets = ['key']
export const account = 'mosi'
export const labels = { key: 'API key', voice: 'Voice ID' }
export const advanced = ['model', 'server']

type Config = typeof defaults & { key: string }

const RATE = 24000
/** What bare PCM is, as an answer's headers say it: MOSI's say `x-sample-rate: 48000` and `x-channels: 2`;
 *  others write `audio/pcm;rate=24000;channels=1`.  Sound that is taken for one channel when it is two plays
 *  at half its speed, an octave down. */
export function sound(headers: Headers): { rate: number; channels: number } {
  const type = headers.get('content-type') ?? ''
  return {
    rate: Number(headers.get('x-sample-rate') ?? /rate=(\d+)/.exec(type)?.[1]) || RATE,
    channels: Number(headers.get('x-channels') ?? /channels=(\d+)/.exec(type)?.[1]) || 1,
  }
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
      if (ctx.fiber.uid === null) return // turned off while it asked: there is nobody to tell, and nothing to give
      ctx.emit('magic/status', name, { ok: true, says: `Ready · ${config.model}` })
      ctx.provide('speak', { say })
    } catch (error) {
      const why = `MOSS TTS: ${(error as Error).message}`
      ctx.emit('magic/status', name, { ok: false, says: why, cannot: why })
    }
  }

  function say(words: Stream, into: Stream): void {
    speak(ctx, name, words, into, async (text, signal) => {
      const response = await fetch(base + '/v1/audio/speech', {
        method: 'POST',
        headers,
        signal,
        body: JSON.stringify({ model: config.model, input: text, voice_id: voice, stream: true, response_format: 'pcm', stream_format: 'audio' }),
      })
      if (!response.ok || !response.body) {
        const answer = await response.json().catch(() => ({}))
        throw new Error(answer?.error?.message ?? `MOSI answered ${response.status}`)
      }
      return { body: response.body as unknown as AsyncIterable<Uint8Array>, ...sound(response.headers) }
    })
  }

  void ready()
}
