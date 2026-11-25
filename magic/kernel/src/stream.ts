// A stream: what every service of cesium-magic passes to every other.
//
// It is the engine's stream said again for a desktop: elements in order, written at one end, read at any
// number of others, each element with the time it belongs to on the one clock the app keeps (the shell's).
// A microphone, a screen, the text under a selection and the voice that answers are all this, so that
// anything can be given to anything.

export type Kind = 'audio' | 'image' | 'video' | 'text'

/** One element.  `at` is seconds on the app's clock: when it was heard or seen, or when it is due. */
export interface Chunk {
  at: number
  data: Uint8Array | string
}

/** What a reader is told: an element, that the tail was cut, that nothing more comes. */
export interface Reader {
  chunk?(chunk: Chunk): void
  truncate?(at: number): void
  close?(reason?: string): void
}

/** The formats, one a kind: PCM16 mono at `rate` hertz; a JPEG a frame; H.264 as its byte stream (Annex B), a
 *  frame an element, one that stands alone (a keyframe) carrying what is needed to read it; UTF-8. */
export const AUDIO_RATE = 24000

export class Stream {
  readonly kind: Kind
  /** Elements a second, where they come evenly: samples of audio, frames of a screen. */
  readonly rate?: number
  closed = false
  /** Why it closed, when it was not simply over. */
  reason?: string
  /** Seconds kept behind the newest element for a reader that comes late.  Text is kept whole: a selection
   *  is one element, and whoever asks after it was made is still owed it. */
  private readonly lookback: number
  private kept: Chunk[] = []
  private readers = new Set<Reader>()

  constructor(kind: Kind, rate?: number, lookback = kind === 'text' ? Infinity : 0.5) {
    this.kind = kind
    this.rate = rate
    this.lookback = lookback
  }

  append(chunk: Chunk): void {
    if (this.closed) return
    this.kept.push(chunk)
    const oldest = chunk.at - this.lookback
    let drop = 0
    while (drop < this.kept.length - 1 && this.kept[drop].at < oldest) drop++
    if (drop) this.kept.splice(0, drop)
    for (const reader of [...this.readers]) reader.chunk?.(chunk)
  }

  /** Cut what belongs to `at` and after: what was said and not yet heard, when its speaker is spoken over. */
  truncate(at: number): void {
    if (this.closed) return
    this.kept = this.kept.filter((chunk) => chunk.at < at)
    for (const reader of [...this.readers]) reader.truncate?.(at)
  }

  close(reason?: string): void {
    if (this.closed) return
    this.closed = true
    this.reason = reason
    const readers = [...this.readers]
    this.readers.clear()
    for (const reader of readers) reader.close?.(reason)
  }

  /** Read from what is kept onwards.  Returns how to stop. */
  subscribe(reader: Reader): () => void {
    for (const chunk of this.kept) reader.chunk?.(chunk)
    if (this.closed) {
      reader.close?.(this.reason)
      return () => {}
    }
    this.readers.add(reader)
    return () => void this.readers.delete(reader)
  }

  /** The elements as they come, ending when the stream closes.  A cut tail is not seen from here: a reader
   *  that must know of it subscribes. */
  read(): AsyncIterable<Chunk> {
    const stream = this
    return {
      [Symbol.asyncIterator]() {
        const queue: Chunk[] = []
        let over = false
        let wake: (() => void) | undefined
        const stop = stream.subscribe({
          chunk: (chunk) => (queue.push(chunk), wake?.()),
          close: () => ((over = true), wake?.()),
        })
        return {
          async next(): Promise<IteratorResult<Chunk>> {
            while (!queue.length && !over) await new Promise<void>((resolve) => (wake = resolve))
            wake = undefined
            if (queue.length) return { value: queue.shift()!, done: false }
            return { value: undefined, done: true }
          },
          async return(): Promise<IteratorResult<Chunk>> {
            stop()
            return { value: undefined, done: true }
          },
        }
      },
    }
  }

  /** The first element, or undefined when the stream closes (or `ms` pass) without one. */
  first(ms: number): Promise<Chunk | undefined> {
    return new Promise((resolve) => {
      let stop = () => {}
      const done = (chunk?: Chunk) => (clearTimeout(timer), stop(), resolve(chunk))
      const timer = setTimeout(done, ms)
      stop = this.subscribe({ chunk: done, close: () => done() })
    })
  }
}

/** Seconds of sound in a chunk of a stream of audio. */
export function seconds(stream: Stream, chunk: Chunk): number {
  return (chunk.data as Uint8Array).byteLength / 2 / (stream.rate ?? AUDIO_RATE)
}
