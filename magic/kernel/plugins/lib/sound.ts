// Sound between rates: a model that hears at another rate than the Mac's microphone gives is given it at its own.

/** PCM16 mono from one rate to another, a piece at a time: each output sample is read between the two input
 *  samples it falls between, and the place it has reached is kept from one piece to the next, so that the
 *  pieces join without a click.  What comes out is one sample of the input late, which is what joining costs. */
export class Resampler {
  private readonly step: number
  private at = 0 // where the next output sample falls, in input samples, counted from the piece's first
  private last = 0 // the sample before the piece's first

  constructor(from: number, to: number) {
    this.step = from / to
  }

  take(pcm: Uint8Array): Uint8Array {
    const input = new Int16Array(pcm.buffer, pcm.byteOffset, pcm.byteLength >> 1)
    const out = new Int16Array(Math.ceil((input.length - this.at) / this.step))
    let n = 0
    for (; this.at < input.length; this.at += this.step) {
      const i = Math.floor(this.at)
      const before = i === 0 ? this.last : input[i - 1]
      out[n++] = before + (input[i] - before) * (this.at - i)
    }
    this.at -= input.length
    if (input.length) this.last = input[input.length - 1]
    return new Uint8Array(out.buffer, 0, n * 2)
  }
}

/** How loud PCM16 is: the root of its mean square, 1 being as loud as it can be. */
export function loudness(pcm: Uint8Array): number {
  const samples = new Int16Array(pcm.buffer, pcm.byteOffset, pcm.byteLength >> 1)
  let sum = 0
  for (const sample of samples) sum += sample * sample
  return Math.sqrt(sum / Math.max(1, samples.length)) / 32768
}
