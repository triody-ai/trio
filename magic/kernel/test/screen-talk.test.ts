// Screen & Talk on three models in a row (the cascade), end to end on the kernel's side: a question asked aloud
// about the screen, and its answer said.  The three models are MOSI's, against a server that speaks as MOSI's references write them (this file's reading
// of those references, not MOSI's own); and then what hears and what speaks are ElevenLabs', which hear as they
// go, against a server that speaks as its references do.

import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as cascade from '../plugins/cascade.ts'
import * as look from '../plugins/screen-talk.ts'
import * as scribe from '../plugins/scribe.ts'
import * as flash from '../plugins/flash.ts'
import * as asr from '../plugins/moss-asr.ts'
import * as tts from '../plugins/moss-tts.ts'
import * as vl from '../plugins/moss-vl.ts'
import { elevenlabs, mosi, shelled, until } from './support.ts'

const loud = (n: number) => {
  const pcm = new Uint8Array(960)
  for (let i = 0; i < 480; i++) new DataView(pcm.buffer).setInt16(2 * i, 9000 * Math.sin((n * 480 + i) * 0.115), true)
  return pcm
}
const quiet = () => new Uint8Array(960)

async function lookingAt() {
  const { fake, close } = await mosi()
  const side = await shelled()
  side.shell.send({ op: 'hello', now: 100 })
  const config = { key: 'sk-moss', server: fake.url }
  const models = [
    side.ctx.use(vl, { ...vl.defaults, ...config }),
    side.ctx.use(asr, { ...asr.defaults, ...config }),
    side.ctx.use(tts, { ...tts.defaults, ...config }),
    side.ctx.use(cascade),
  ]
  const feature = side.ctx.use(look, look.defaults)
  await until(() => feature.state === 2) // all three abilities are there
  const done = async () => {
    await feature.dispose()
    for (const model of models) await model.dispose()
    await close()
  }
  return { fake, ...side, done }
}

test('a question asked aloud about the screen is put into words, asked of what watches, and answered aloud', async () => {
  const { fake, shell, messages, chunks, opened, done } = await lookingAt()
  shell.send({ op: 'key', key: 'fn+s' })
  const [mic, screen, speaker] = [await opened('mic'), await opened('screen'), await opened('speaker')]
  const live = await until(() => messages.find((m) => m.op === 'activity' && m.state === 'live'))
  assert.deepEqual([live.hear, live.sees, live.say], [mic, screen, speaker]) // the island says it hears, and sees

  // The screen, as the shell gives it: it is announced, then sent as its bytes when the server is ready for them.
  shell.sendChunk(screen, { at: 100, data: new Uint8Array([0xff, 0xd8, 1, 2, 3]) })
  await until(() => fake.pictures.length === 1)
  assert.deepEqual([...fake.pictures[0]], [0xff, 0xd8, 1, 2, 3])
  assert.equal(fake.said[0].type, 'session.configure')
  assert.deepEqual({ ...fake.said[1], timestamp: 0 }, { type: 'input.frame', seq_no: 0, timestamp: 0, mime_type: 'image/jpeg' })

  // Half a second of speech, then quiet: when it has been quiet long enough, what was said is put into words.
  let at = 200
  for (let n = 0; n < 25; n++) shell.sendChunk(mic, { at: (at += 0.02), data: loud(n) })
  for (let n = 0; n < 40; n++) shell.sendChunk(mic, { at: (at += 0.02), data: quiet() })
  await until(() => fake.heard.length === 1)
  assert.equal(fake.heard[0].model, 'moss-transcribe-diarize-pro')
  assert.equal(fake.heard[0].wav.readUInt32LE(24), 24000) // a WAV at the microphone's rate
  const seconds = fake.heard[0].wav.readUInt32LE(40) / 2 / 24000
  assert.ok(seconds > 0.9 && seconds < 1.4, `the speech, the pause that ended it, and a little before: ${seconds} s`)

  // The words are asked, after the picture, in one numbered line; and the answer is said a sentence at a time.
  const asked = await until(() => fake.said.find((event) => event.type === 'input.prompt'))
  assert.deepEqual(asked, { type: 'input.prompt', seq_no: 1, prompt: '这是什么？', final: false })
  await until(() => fake.spoken.length === 2)
  assert.deepEqual(fake.spoken.map((ask) => ask.input), ['这是一张图表。', '它在上升'])
  assert.deepEqual(
    { ...fake.spoken[0], input: '' },
    { model: 'moss-tts-2.0-flash-preview', input: '', voice_id: 'voice-1', stream: true, response_format: 'pcm', stream_format: 'audio' },
  )
  const voice = () => chunks.filter((chunk) => chunk.stream === speaker).reduce((bytes, chunk) => bytes + chunk.data.byteLength, 0)
  await until(() => voice() === 2 * 9600) // two sentences of a fifth of a second each, every sample of them

  // Spoken over: what is being said stops.
  shell.sendChunk(mic, { at: (at += 0.02), data: loud(0) })
  await until(() => messages.some((m) => m.op === 'truncate' && m.stream === speaker))

  shell.send({ op: 'key', key: 'fn+s' })
  await until(() => messages.findLast((m) => m.op === 'activity')?.state === 'ended')
  await until(() => fake.sockets[0].readyState === fake.sockets[0].CLOSED) // what watched stops watching
  await done()
})

test('a voice in two channels at another rate is brought to the speaker\'s, and a session that fills is begun again', async () => {
  const { fake, shell, messages, chunks, opened, done } = await lookingAt()
  ;[fake.rate, fake.channels] = [48000, 2] // as MOSI's own speech is: taken for one channel, it is a monster's
  shell.send({ op: 'key', key: 'fn+s' })
  const [mic, screen, speaker] = [await opened('mic'), await opened('screen'), await opened('speaker')]
  await until(() => messages.find((m) => m.op === 'activity' && m.state === 'live'))
  shell.sendChunk(screen, { at: 100, data: new Uint8Array([0xff, 0xd8, 7]) })
  await until(() => fake.pictures.length === 1)
  // A screen that keeps still is not shown again and again: what the model has seen is all kept, and it can
  // keep only so much.
  await new Promise((resolve) => setTimeout(resolve, 1300))
  assert.equal(fake.pictures.length, 1)

  // When it has seen all it can hold, its session ends; another is begun with the screen as it is, and what
  // is asked after that is asked of the new one.
  fake.exhaust()
  await until(() => fake.sockets.length === 2 && fake.pictures.length === 2, 6000)
  assert.deepEqual([...fake.pictures[1]], [0xff, 0xd8, 7])
  assert.equal(messages.findLast((m) => m.op === 'activity')!.state, 'live') // and whoever is looking never knew

  let at = 200
  for (let n = 0; n < 25; n++) shell.sendChunk(mic, { at: (at += 0.02), data: loud(n) })
  for (let n = 0; n < 40; n++) shell.sendChunk(mic, { at: (at += 0.02), data: quiet() })
  await until(() => fake.spoken.length === 2)
  const voice = () => chunks.filter((chunk) => chunk.stream === speaker).reduce((bytes, chunk) => bytes + chunk.data.byteLength, 0)
  await until(() => voice() >= 2 * 9600 - 8) // a fifth of a second each, in two channels at 48 kHz, is a fifth of a second
  await new Promise((resolve) => setTimeout(resolve, 100))
  assert.ok(voice() <= 2 * 9600, `and no longer: ${voice()} bytes`)
  await done()
})

test('a screen that may not be seen ends the looking, and says why', async () => {
  const { shell, messages, opened, done } = await lookingAt()
  shell.send({ op: 'key', key: 'fn+s' })
  const screen = await opened('screen')
  shell.send({ op: 'close', stream: screen, reason: 'Allow screen recording to let it see your screen' })
  await until(() => messages.findLast((m) => m.op === 'activity')?.state === 'ended')
  assert.equal(messages.findLast((m) => m.op === 'activity')!.reason, 'Allow screen recording to let it see your screen')
  await done()
})

test('heard as it is said and spoken by another, the same question is answered, and hearing begins again when its session ends', async () => {
  const [watching, voices, side] = [await mosi(), await elevenlabs(), await shelled()]
  const { shell, messages, chunks, opened, ctx } = side
  shell.send({ op: 'hello', now: 100 })
  const mine = { key: 'xi-test', server: voices.fake.url }
  const models = [
    ctx.use(vl, { ...vl.defaults, key: 'sk-moss', server: watching.fake.url }),
    ctx.use(scribe, { ...scribe.defaults, ...mine }),
    ctx.use(flash, { ...flash.defaults, ...mine }),
    ctx.use(cascade),
  ]
  const feature = ctx.use(look, look.defaults)
  await until(() => feature.state === 2)
  shell.send({ op: 'key', key: 'fn+s' })
  const [mic, screen, speaker] = [await opened('mic'), await opened('screen'), await opened('speaker')]
  shell.sendChunk(screen, { at: 100, data: new Uint8Array([0xff, 0xd8, 1]) })
  await until(() => voices.fake.listening.length === 1)
  assert.deepEqual(Object.fromEntries(voices.fake.listening[0]), {
    model_id: 'scribe_v2_realtime', audio_format: 'pcm_24000', commit_strategy: 'vad', vad_silence_threshold_secs: '0.4',
  })

  // The microphone goes up as it comes; the words come back when it has been quiet for as long as was asked.
  let at = 200
  const speak = () => {
    for (let n = 0; n < 25; n++) shell.sendChunk(mic, { at: (at += 0.02), data: loud(n) })
    for (let n = 0; n < 25; n++) shell.sendChunk(mic, { at: (at += 0.02), data: quiet() })
  }
  speak()
  const asked = await until(() => watching.fake.said.find((event) => event.type === 'input.prompt'))
  assert.equal(asked.prompt, '这是什么？')
  await until(() => voices.fake.spoken.length === 2)
  assert.deepEqual(voices.fake.spoken[0], {
    path: '/v1/text-to-speech/voice-9/stream?output_format=pcm_24000',
    body: { text: '这是一张图表。', model_id: 'eleven_flash_v2_5' },
  })
  const voice = () => chunks.filter((chunk) => chunk.stream === speaker).reduce((bytes, chunk) => bytes + chunk.data.byteLength, 0)
  await until(() => voice() === 2 * 9600)

  // Spoken over: the first words of what is being said are enough to stop what was being said back.
  shell.sendChunk(mic, { at: (at += 0.02), data: loud(0) })
  await until(() => messages.some((m) => m.op === 'truncate' && m.stream === speaker))
  for (let n = 0; n < 25; n++) shell.sendChunk(mic, { at: (at += 0.02), data: quiet() })
  await until(() => watching.fake.said.filter((event) => event.type === 'input.prompt').length === 2)

  // A session that hears ends itself after a while.  Another is begun, and what is said next is heard.
  voices.fake.end('session_time_limit_exceeded', 'the session has lasted as long as one may')
  await until(() => voices.fake.listening.length === 2)
  await until(() => voices.fake.sockets[1].readyState === 1)
  await new Promise((resolve) => setTimeout(resolve, 50))
  speak()
  await until(() => watching.fake.said.filter((event) => event.type === 'input.prompt').length === 3)
  assert.equal(messages.findLast((m) => m.op === 'activity')!.state, 'live')

  // One that says the key is no good is not begun again: the looking ends, and says why.
  voices.fake.end('auth_error', 'this key may not use speech to text')
  await until(() => messages.findLast((m) => m.op === 'activity')?.state === 'ended')
  assert.equal(messages.findLast((m) => m.op === 'activity')!.reason, 'Scribe: this key may not use speech to text')
  await feature.dispose()
  for (const model of models) await model.dispose()
  await watching.close()
  await voices.close()
})
