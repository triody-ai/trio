import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Decoder, encodeChunk, encodeMessage } from '../src/wire.ts'
import { Stream, seconds } from '../src/stream.ts'

const pcm = (n: number) => new Uint8Array(n)

test('a reader is given the elements in order, and told when nothing more comes', async () => {
  const stream = new Stream('audio', 24000)
  const got: number[] = []
  const reading = (async () => {
    for await (const chunk of stream.read()) got.push(chunk.at)
  })()
  stream.append({ at: 1, data: pcm(2) })
  stream.append({ at: 2, data: pcm(2) })
  stream.close()
  await reading
  assert.deepEqual(got, [1, 2])
})

test('a value given once is a stream of one element: whoever asks later is still given it', async () => {
  const selection = new Stream('text')
  selection.append({ at: 5, data: 'the selected words' })
  selection.close()
  assert.equal((await selection.first(50))?.data, 'the selected words')
  const got: string[] = []
  for await (const chunk of selection.read()) got.push(chunk.data as string)
  assert.deepEqual(got, ['the selected words'])
})

test('sound is kept only a moment behind its newest element', () => {
  const mic = new Stream('audio', 24000)
  for (let at = 0; at < 3; at += 0.25) mic.append({ at, data: pcm(2) })
  const late: number[] = []
  mic.subscribe({ chunk: (chunk) => late.push(chunk.at) })
  assert.deepEqual(late, [2.25, 2.5, 2.75]) // half a second, and no more
})

test('a cut tail is gone for a reader that comes later, and said to one that is reading', () => {
  const voice = new Stream('audio', 24000, Infinity)
  const cuts: number[] = []
  voice.subscribe({ truncate: (at) => cuts.push(at) })
  for (const at of [1, 2, 3]) voice.append({ at, data: pcm(2) })
  voice.truncate(2)
  const kept: number[] = []
  voice.subscribe({ chunk: (chunk) => kept.push(chunk.at) })
  assert.deepEqual(cuts, [2])
  assert.deepEqual(kept, [1])
})

test('a stream closes once, with its reason, and takes nothing after', () => {
  const mic = new Stream('audio', 24000)
  const reasons: (string | undefined)[] = []
  mic.subscribe({ close: (reason) => reasons.push(reason) })
  mic.close('the microphone is not allowed')
  mic.close('again')
  mic.append({ at: 1, data: pcm(2) })
  assert.deepEqual(reasons, ['the microphone is not allowed'])
  assert.equal(mic.reason, 'the microphone is not allowed')
  assert.equal(seconds(mic, { at: 0, data: pcm(48000) }), 1)
})

test('first gives up when nothing comes', async () => {
  assert.equal(await new Stream('text').first(10), undefined)
})

test('frames survive being cut anywhere', () => {
  const bytes = [
    encodeMessage({ op: 'open', stream: 7, port: 'mic' }),
    encodeChunk(7, { at: 12.5, data: new Uint8Array([1, 2, 3, 4]) }),
    encodeChunk(8, { at: 13, data: 'words' }),
  ]
  const whole = new Uint8Array(bytes.reduce((n, b) => n + b.byteLength, 0))
  bytes.reduce((at, b) => (whole.set(b, at), at + b.byteLength), 0)
  for (const cut of [1, 3, 5, 17, whole.byteLength - 1]) {
    const decoder = new Decoder()
    const frames = [...decoder.push(whole.slice(0, cut)), ...decoder.push(whole.slice(cut))]
    assert.deepEqual(frames[0], { message: { op: 'open', stream: 7, port: 'mic' } })
    assert.deepEqual(frames[1], { stream: 7, chunk: { at: 12.5, data: new Uint8Array([1, 2, 3, 4]) } })
    assert.equal(new TextDecoder().decode((frames[2] as any).chunk.data), 'words')
    assert.equal(frames.length, 3)
  }
})
