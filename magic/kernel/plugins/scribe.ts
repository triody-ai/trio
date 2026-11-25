// ElevenLabs' Scribe, as what the Mac can do: with a key, `transcribe` is provided.
//
// It hears as it goes (a WebSocket, https://elevenlabs.io/docs/api-reference/speech-to-text/v-1-speech-to-text-realtime):
// the microphone goes up as it comes, words come back while they are being said, and a thing that was said is
// whole when the speaker has been quiet for a moment, which Scribe itself decides.  So an answer waits for the
// pause and for little else.  A session does not last for ever (it has a time limit, and ends one that hears
// nothing for long); when one ends and the microphone is still open, another is begun.

import type { Context } from 'cordis'
import type { Stream } from '../src/types.ts'
import { loudness } from './lib/sound.ts'

export const name = 'scribe'
export const title = 'Scribe'
export const description = 'Speech into words, by ElevenLabs: as you speak, not after'
export const inject = ['magic']
export const provider = 'ElevenLabs'
export const provides = ['transcribe']
export const icon = 'text.bubble'
export const defaults = { language: '', pause: '0.4', model: 'scribe_v2_realtime', server: 'https://api.elevenlabs.io' }
export const choices = { model: ['scribe_v2_realtime', 'scribe_v3_live'] }
export const secrets = ['key']
export const account = 'elevenlabs'
export const labels = { key: 'API key', pause: 'Pause that ends a sentence (s)' }
export const advanced = ['language', 'pause', 'model', 'server']

type Config = typeof defaults & { key: string }

const RATE = 24000
/** How loud counts as speech, to say afterwards how long its words took. */
const SPEECH = 0.02
/** Sessions that may end one after another with nothing heard between them, before it is given up. */
const AGAIN = 3
/** What a session says when another would do no better. */
const FINAL = new Set(['auth_error', 'quota_exceeded', 'unaccepted_terms', 'invalid_request'])

export function apply(ctx: Context, config: Config) {
  const base = config.server.replace(/\/+$/, '')
  if (!config.key) {
    const cannot = 'Scribe needs your ElevenLabs API key: add it in cesium-magic'
    return void ctx.emit('magic/status', name, { ok: false, says: 'Add your ElevenLabs API key (elevenlabs.io)', cannot })
  }
  ctx.emit('magic/status', name, { ok: true, says: `Ready · ${config.model}` })
  ctx.provide('transcribe', { listen })

  function listen(sound: Stream): Stream {
    const said = new ctx.magic.Stream('text')
    const query = new URLSearchParams({
      model_id: config.model,
      audio_format: `pcm_${RATE}`,
      commit_strategy: 'vad',
      vad_silence_threshold_secs: config.pause,
      ...(config.language ? { language_code: config.language } : {}),
    })
    let ws: WebSocket | undefined
    let ended = 0 // sessions that ended since anything was heard
    let speaking = false // words of something not yet whole have come
    let loud = 0 // when the sound last given was speech

    const session = () => {
      const mine = (ws = new WebSocket(`${base.replace(/^http/, 'ws')}/v1/speech-to-text/realtime?${query}`, {
        headers: { 'xi-api-key': config.key },
      } as never))
      let why: string | undefined
      mine.onmessage = ({ data }) => {
        const event = JSON.parse(data as string)
        if (event.message_type === 'partial_transcript') {
          // The first words of something: someone has begun to speak.
          if (!speaking && String(event.text ?? '').trim()) {
            speaking = true
            said.append({ at: ctx.magic.now(), data: '' })
          }
        } else if (event.message_type?.startsWith('committed_transcript')) {
          speaking = false
          ended = 0
          const text = String(event.text ?? '').trim()
          if (!text) return
          // What an answer waits for, beyond the pause itself.
          console.error(`scribe: ${text.length} characters, whole ${Math.round(performance.now() - loud)} ms after the last of them`)
          said.append({ at: ctx.magic.now(), data: text })
        } else if (event.error) {
          console.error(`scribe: ${event.message_type}: ${event.error}`)
          if (FINAL.has(event.message_type)) why = `Scribe: ${event.error}`
        }
      }
      mine.onerror = () => {}
      mine.onclose = () => {
        if (said.closed) return
        if (why || ++ended > AGAIN) return said.close(why ?? `Scribe stopped listening (${base.replace(/^\w+:\/\//, '')})`)
        speaking = false
        setTimeout(() => said.closed || session(), 300 * ended)
      }
    }

    session()
    const stop = sound.subscribe({
      chunk: ({ data }) => {
        const pcm = data as Uint8Array
        if (loudness(pcm) >= SPEECH) loud = performance.now()
        if (ws?.readyState !== WebSocket.OPEN) return
        ws.send(JSON.stringify({ message_type: 'input_audio_chunk', audio_base_64: Buffer.from(pcm).toString('base64'), commit: false, sample_rate: RATE }))
      },
      close: () => said.close(),
    })
    said.subscribe({
      close: () => {
        stop()
        ws?.close()
      },
    })
    return said
  }
}
