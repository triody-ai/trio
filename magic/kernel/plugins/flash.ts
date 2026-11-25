// ElevenLabs' fast voice, as what the Mac can do: with a key, `speak` is provided.
//
// A sentence is asked for as soon as it is whole (POST /v1/text-to-speech/{voice}/stream,
// https://elevenlabs.io/docs/api-reference/text-to-speech/stream), and its sound is passed on as it streams
// back: bare PCM16, one channel, at the rate asked for.  Its first sound comes in about a tenth of a second.

import type { Context } from 'cordis'
import type { Stream } from '../src/types.ts'
import { speak } from './lib/speech.ts'

export const name = 'flash'
export const title = 'Flash'
export const description = 'Words into speech, by ElevenLabs: its first sound in about a tenth of a second'
export const inject = ['magic']
export const provider = 'ElevenLabs'
export const provides = ['speak']
export const icon = 'speaker.wave.2'
export const defaults = { voice: '', model: 'eleven_flash_v2_5', server: 'https://api.elevenlabs.io' }
export const choices = { model: ['eleven_flash_v2_5', 'eleven_multilingual_v2'] }
export const secrets = ['key']
export const account = 'elevenlabs'
export const labels = { key: 'API key', voice: 'Voice ID' }
export const advanced = ['model', 'server']

type Config = typeof defaults & { key: string }

export function apply(ctx: Context, config: Config) {
  const base = config.server.replace(/\/+$/, '')
  const headers = { 'xi-api-key': config.key, 'Content-Type': 'application/json' }
  let voice = config.voice

  async function ready(): Promise<void> {
    if (!config.key) {
      const cannot = 'Flash needs your ElevenLabs API key: add it in cesium-magic'
      return void ctx.emit('magic/status', name, { ok: false, says: 'Add your ElevenLabs API key (elevenlabs.io)', cannot })
    }
    try {
      // It speaks in a voice it is told: the first of the account's, unless one is named.
      if (!voice) {
        const response = await fetch(base + '/v2/voices?page_size=1', { headers, signal: AbortSignal.timeout(8000) })
        const voices = await response.json()
        if (!response.ok) throw new Error(voices?.detail?.message ?? `ElevenLabs answered ${response.status}`)
        voice = voices?.voices?.[0]?.voice_id ?? ''
        if (!voice) throw new Error('the account has no voice to speak in')
      }
      if (ctx.fiber.uid === null) return // turned off while it asked: there is nobody to tell, and nothing to give
      ctx.emit('magic/status', name, { ok: true, says: `Ready · ${config.model}` })
      ctx.provide('speak', { say })
    } catch (error) {
      const why = `Flash: ${(error as Error).message}`
      ctx.emit('magic/status', name, { ok: false, says: why, cannot: why })
    }
  }

  function say(words: Stream, into: Stream): void {
    speak(ctx, name, words, into, async (text, signal) => {
      const response = await fetch(`${base}/v1/text-to-speech/${voice}/stream?output_format=pcm_24000`, {
        method: 'POST',
        headers,
        signal,
        body: JSON.stringify({ text, model_id: config.model }),
      })
      if (!response.ok || !response.body) {
        const answer = await response.json().catch(() => ({}))
        throw new Error(answer?.detail?.message ?? `ElevenLabs answered ${response.status}`)
      }
      return { body: response.body as unknown as AsyncIterable<Uint8Array>, rate: 24000, channels: 1 }
    })
  }

  void ready()
}
