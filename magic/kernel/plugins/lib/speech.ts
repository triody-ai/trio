// Saying words that come a piece at a time: a sentence is asked for as soon as it is whole, and its sound is
// passed on as it comes back.  Whoever has a voice says how one sentence is asked for; the rest is the same
// for all of them.

import type { Context } from 'cordis'
import type { Stream } from '../../src/types.ts'
import { Resampler } from './sound.ts'

const RATE = 24000
/** Where a sentence ends, and the longest that is waited for one to. */
const END = /[。！？!?\n]|[.](?=\s|$)/
const LONGEST = 80

/** The sound of one sentence: bare PCM16 as it streams back, at the rate and in the channels it says. */
export interface Sound {
  body: AsyncIterable<Uint8Array>
  rate: number
  channels: number
}

/** PCM16 of several channels, as one: each sample the mean of its channels'. */
export function mono(pcm: Uint8Array, channels: number): Uint8Array {
  if (channels === 1) return pcm
  const all = new Int16Array(pcm.buffer, pcm.byteOffset, pcm.byteLength >> 1)
  const one = new Int16Array(Math.floor(all.length / channels))
  for (let i = 0; i < one.length; i++) {
    let sum = 0
    for (let c = 0; c < channels; c++) sum += all[i * channels + c]
    one[i] = sum / channels
  }
  return new Uint8Array(one.buffer)
}

/** Say `words` into `into`, a sentence at a time, each asked for by `ask`.  When what is being said is cut
 *  (its listener spoke over it), the sentence on its way is dropped, and those still waiting with it. */
export function speak(
  ctx: Context,
  who: string,
  words: Stream,
  into: Stream,
  ask: (sentence: string, signal: AbortSignal) => Promise<Sound>,
): void {
  const waiting: string[] = []
  let pending = '' // words that are not yet a sentence
  let saying: AbortController | undefined
  let due = 0 // when the sound already given has all been heard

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
    const asked = performance.now()
    try {
      const gives = await ask(text, mine.signal)
      // How long its first sound took: it is what an answer waits for, after the words of it are there.
      console.error(`${who}: ${text.length} characters, their sound began in ${Math.round(performance.now() - asked)} ms`)
      const down = gives.rate === RATE ? undefined : new Resampler(gives.rate, RATE)
      const frame = 2 * gives.channels // bytes to a moment of sound: a sample of each channel
      let rest: Uint8Array | undefined // part of one, left over from the piece before
      for await (const piece of gives.body) {
        if (mine.signal.aborted) return
        const bytes = rest ? Buffer.concat([rest, piece]) : piece
        const whole = bytes.byteLength - (bytes.byteLength % frame)
        rest = whole < bytes.byteLength ? bytes.subarray(whole) : undefined
        if (!whole) continue
        const one = mono(new Uint8Array(bytes.subarray(0, whole)), gives.channels)
        const heard = down ? down.take(one) : one
        const at = Math.max(ctx.magic.now(), due)
        due = at + heard.byteLength / 2 / RATE
        into.append({ at, data: heard })
      }
    } catch (error) {
      if (!mine.signal.aborted) console.error(`${who}: ${(error as Error).message}`)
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
