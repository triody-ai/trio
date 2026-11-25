// Screen & Talk, end to end on the kernel's side: a question asked aloud about the screen, and its answer said.  The
// three models are MOSI's, against a server that speaks as MOSI's references write them (this file's reading
// of those references, not MOSI's own).

import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { test } from 'node:test'
import { WebSocketServer, type WebSocket } from 'ws'
import * as look from '../plugins/screen-talk.ts'
import * as asr from '../plugins/moss-asr.ts'
import * as tts from '../plugins/moss-tts.ts'
import * as vl from '../plugins/moss-vl.ts'
import { shelled, until } from './support.ts'

async function mosi() {
  const fake = {
    url: '',
    heard: [] as { model: string; wav: Buffer }[], // what was sent to be put into words
    spoken: [] as any[], // what was asked to be said
    said: [] as any[], // what the watching session was told, in JSON
    pictures: [] as Buffer[],
    sockets: [] as WebSocket[],
    words: '这是什么？',
    rate: 24000,
  }
  const http = createServer(async (request, response) => {
    const pieces: Buffer[] = []
    for await (const piece of request) pieces.push(piece as Buffer)
    const body = Buffer.concat(pieces)
    if (request.headers.authorization !== 'Bearer sk-moss') return void response.writeHead(401).end('{}')
    if (request.url === '/v1/audio/voices?limit=20') {
      response.writeHead(200, { 'content-type': 'application/json' })
      return void response.end(JSON.stringify({ object: 'list', data: [{ id: 'voice-1', name: 'Alice' }] }))
    }
    if (request.url === '/v1/audio/transcriptions') {
      const text = body.toString('latin1')
      const at = body.indexOf('RIFF')
      fake.heard.push({ model: /name="model"\r\n\r\n([^\r]+)/.exec(text)![1], wav: body.subarray(at) })
      response.writeHead(200, { 'content-type': 'application/json' })
      return void response.end(JSON.stringify({ text: fake.words, usage: { type: 'duration', seconds: 1 } }))
    }
    if (request.url === '/v1/audio/speech') {
      fake.spoken.push(JSON.parse(body.toString()))
      response.writeHead(200, { 'content-type': `audio/pcm;rate=${fake.rate}` })
      response.write(Buffer.alloc(fake.rate / 5, 2)) // a tenth of a second, in two pieces, the first an odd length
      response.write(Buffer.alloc(1, 2))
      return void response.end(Buffer.alloc(fake.rate / 5 - 1, 2))
    }
    response.writeHead(404).end('{}')
  })
  const sessions = new WebSocketServer({ noServer: true })
  http.on('upgrade', (request, socket, head) => {
    if (request.headers.authorization !== 'Bearer sk-moss' || !request.url!.includes('model=moss-vl-realtime-1.0')) return socket.destroy()
    sessions.handleUpgrade(request, socket, head, (ws) => {
      fake.sockets.push(ws)
      const say = (event: object) => ws.send(JSON.stringify(event))
      let frame: number | undefined
      say({ type: 'session.created', configure_timeout_s: 180 })
      ws.on('message', (data, binary) => {
        if (binary) {
          fake.pictures.push(data as Buffer)
          return say({ type: 'input.frame.accepted', seq_no: frame })
        }
        const event = JSON.parse(String(data))
        fake.said.push(event)
        if (event.type === 'session.configure') {
          say({ type: 'session.configured', max_frame_bytes: 8388608 })
          say({ type: 'session.ready' })
        } else if (event.type === 'input.frame') {
          frame = event.seq_no
          say({ type: 'input.frame.ready', seq_no: event.seq_no })
        } else if (event.type === 'input.prompt') {
          say({ type: 'input.prompt.accepted', seq_no: event.seq_no })
          say({ type: 'response.text.delta', delta: '这是一张', turn_id: 1 })
          say({ type: 'response.text.delta', delta: '图表。它', turn_id: 1 })
          say({ type: 'response.text.delta', delta: '在上升', turn_id: 1 })
          say({ type: 'response.done', turn_id: 1, finish_reason: 'stop' })
        }
      })
    })
  })
  await new Promise<void>((resolve) => http.listen(0, '127.0.0.1', resolve))
  fake.url = `http://127.0.0.1:${(http.address() as { port: number }).port}`
  const close = () =>
    new Promise<void>((resolve) => {
      for (const ws of fake.sockets) ws.terminate()
      http.close(() => resolve())
      http.closeAllConnections()
    })
  return { fake, close }
}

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
  assert.ok(seconds > 1.1 && seconds < 1.6, `the speech, the pause that ended it, and a little before: ${seconds} s`)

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

test('a voice at another rate is brought to the speaker\'s, and a screen that keeps still is shown again', async () => {
  const { fake, shell, messages, chunks, opened, done } = await lookingAt()
  fake.rate = 48000
  shell.send({ op: 'key', key: 'fn+s' })
  const [mic, screen, speaker] = [await opened('mic'), await opened('screen'), await opened('speaker')]
  await until(() => messages.find((m) => m.op === 'activity' && m.state === 'live'))
  shell.sendChunk(screen, { at: 100, data: new Uint8Array([0xff, 0xd8, 7]) })
  // It answers as pictures arrive, so a picture arrives every second, the same one when nothing has changed.
  await until(() => fake.pictures.length === 2, 4000)
  assert.deepEqual([...fake.pictures[1]], [0xff, 0xd8, 7])

  let at = 200
  for (let n = 0; n < 25; n++) shell.sendChunk(mic, { at: (at += 0.02), data: loud(n) })
  for (let n = 0; n < 40; n++) shell.sendChunk(mic, { at: (at += 0.02), data: quiet() })
  await until(() => fake.spoken.length === 2)
  const voice = () => chunks.filter((chunk) => chunk.stream === speaker).reduce((bytes, chunk) => bytes + chunk.data.byteLength, 0)
  await until(() => voice() >= 2 * 9600 - 8) // a fifth of a second each at 48 kHz is a fifth of a second at 24
  assert.ok(voice() <= 2 * 9600)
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
