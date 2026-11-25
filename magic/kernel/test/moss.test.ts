// The MOSS-Live provider against a server that speaks the protocol as MOSI's reference writes it
// (https://platform.moss.cn/docs/reference/moss-live): what a call sends and in what order, the sound each way,
// and what being spoken over does.  The server is this file's reading of that reference, not MOSI's own.

import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { test } from 'node:test'
import { WebSocketServer, type WebSocket } from 'ws'
import * as moss from '../plugins/moss.ts'
import { Resampler } from '../plugins/lib/sound.ts'
import * as look from '../plugins/screen-talk.ts'
import * as talk from '../plugins/talk.ts'
import { shelled, until } from './support.ts'

async function mosi(key = 'sk-moss') {
  const fake = {
    said: [] as any[],
    heard: [] as Buffer[],
    sockets: [] as WebSocket[],
    refuse: '',
    url: '',
    /** Whether it takes video; and, when it is to wait before saying what it set up, how it is let go on. */
    film: true,
    hold: false,
    release: () => {},
  }
  const http = createServer((request, response) => {
    const ok = request.headers.authorization === `Bearer ${key}`
    response.writeHead(ok ? 200 : 401, { 'content-type': 'application/json' })
    response.end(JSON.stringify(ok ? { data: [] } : { error: {} }))
  })
  const calls = new WebSocketServer({ noServer: true })
  http.on('upgrade', (request, socket, head) => {
    if (request.headers.authorization !== `Bearer ${key}` || !request.url!.includes('model=moss-live-1.0')) return socket.destroy()
    calls.handleUpgrade(request, socket, head, (ws) => {
      fake.sockets.push(ws)
      const say = (action: string, data: object = {}) => ws.send(JSON.stringify({ action, data }))
      ws.on('message', (data, binary) => {
        if (binary) return void fake.heard.push(data as Buffer)
        const event = JSON.parse(String(data))
        fake.said.push(event)
        if (event.action === 'attach_session') say('session_attached', { session_id: 's1', memory_scope: 'session' })
        if (event.action === 'change_voice') say('voice_changed', {})
        if (event.action === 'session.update') say('session.updated', { error: '', tools: [] })
        if (event.action === 'media.configure') {
          const video = event.video && fake.film ? { video: { stream: { codec: event.video.stream.codecs[0], fps: event.video.stream.fps } } } : {}
          const reply = () => say('media.configured', { error: fake.refuse, playback: event.playback, ...video })
          if (fake.hold) fake.release = reply
          else reply()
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

async function calling(config: Record<string, unknown> = {}) {
  const { fake, close } = await mosi()
  const side = await shelled()
  side.shell.send({ op: 'hello', now: 100 })
  const provider = side.ctx.use(moss, { ...moss.defaults, key: 'sk-moss', server: fake.url, ...config })
  const feature = side.ctx.use(talk, talk.defaults)
  await until(() => feature.state === 2)
  const done = async () => {
    await feature.dispose()
    await provider.dispose()
    await close()
  }
  return { fake, ...side, done }
}

test('a call to MOSS-Live: attached, configured, the microphone at 16 kHz up and the voice at 24 kHz down', async () => {
  const { fake, shell, messages, chunks, opened, done } = await calling({ voice: 'v-1', instructions: 'Be brief.' })
  shell.send({ op: 'key', key: 'fn+t' })
  const [mic, speaker] = [await opened('mic'), await opened('speaker')]
  shell.sendChunk(await opened('selection'), { at: 100, data: '量子纠缠' })
  const live = await until(() => messages.find((m) => m.op === 'activity' && m.state === 'live'))
  assert.match(live.label as string, /^MOSS-Live · /)
  // Said in the order the reference gives, each after the answer to the one before, and the microphone last.
  await until(() => fake.said.length === 5) // the last of them is still on its way when the call says it is live
  assert.deepEqual(fake.said.map((event) => event.action), ['attach_session', 'change_voice', 'session.update', 'media.configure', 'mic_state'])
  assert.deepEqual(fake.said[1], { action: 'change_voice', voice_name: 'v-1' })
  assert.equal(fake.said[2].session.instructions, 'Be brief.\n\nThe user has selected this text on their screen:\n量子纠缠')
  assert.deepEqual(fake.said[3], { action: 'media.configure', output_audio: { format: 'pcm16', sample_rate: 24000 }, playback: 'server' })
  assert.deepEqual(fake.said[4], { action: 'mic_state', enabled: true })
  for (let n = 0; n < 5; n++) shell.sendChunk(mic, { at: 200 + n * 0.02, data: new Uint8Array(960).fill(n + 1) })
  await until(() => fake.heard.length === 5)
  assert.ok(fake.heard.every((frame) => frame.byteLength === 640)) // 20 ms at 24 kHz is 20 ms at 16 kHz

  // It has heard a question out: until its answer begins, the call says it is thinking, and the island shows it.
  const ws = fake.sockets[0]
  ws.send(JSON.stringify({ action: 'input.speech.stopped', data: {} }))
  await until(() => messages.findLast((m) => m.op === 'activity')?.thinking === true)
  ws.send(JSON.stringify({ action: 'response.audio.context', data: { chunk_id: 'c1', run_id: 'r1', turn_id: 't1' } }))
  ws.send(new Uint8Array(1920).fill(3))
  const voice = await until(() => chunks.find((chunk) => chunk.stream === speaker))
  assert.deepEqual(voice.data, new Uint8Array(1920).fill(3))
  assert.equal(messages.findLast((m) => m.op === 'activity')!.thinking, undefined)

  ws.send(JSON.stringify({ action: 'response.audio.stop', data: { run_id: 'r1', turn_id: 't1', reason: 'barge_in' } }))
  await until(() => messages.some((m) => m.op === 'truncate' && m.stream === speaker)) // spoken over: the rest is cut

  shell.send({ op: 'key', key: 'fn+t' })
  await until(() => messages.findLast((m) => m.op === 'activity')?.state === 'ended')
  await until(() => ws.readyState === ws.CLOSED) // hanging up is closing the socket
  await done()
})

/** A frame of H.264 as the shell gives it: one that stands alone begins with a parameter set, one that does
 *  not is a slice. */
const frame = (alone: boolean, n: number) => new Uint8Array([0, 0, 0, 1, alone ? 0x67 : 0x41, n])

test('MOSS-Live sees as it hears: the screen is asked for as video and sent beside the sound, each frame saying what it is', async () => {
  const { fake, ctx, shell, messages, opened, done } = await calling()
  const feature = ctx.use(look, look.defaults)
  await until(() => feature.state === 2) // the same model, chosen for seeing as well
  fake.hold = true
  shell.send({ op: 'key', key: 'fn+s' })
  const [mic, screen] = [await opened('mic'), await opened('screen')]
  assert.equal(messages.find((m) => m.op === 'open' && m.stream === screen)!.kind, 'video')
  await until(() => fake.said.some((event) => event.action === 'media.configure'))
  assert.deepEqual(fake.said.map((event) => event.action), ['attach_session', 'media.mode', 'media.configure'])
  assert.deepEqual(fake.said[1], { action: 'media.mode', binary_protocol: 'tagged-v1' })
  assert.deepEqual(fake.said[2].video, {
    stream: { codecs: ['h264'], fps: 2, max_long_side: 960, keyframe_interval_ms: 10000 },
    max_long_side: 960,
    jpeg_quality: 0.9,
  })

  // Video cannot be read from its middle.  Of what was taken before it could be sent, the last frame that
  // stands alone is sent, and those after it.
  const frames = [frame(false, 1), frame(true, 2), frame(false, 3), frame(true, 4), frame(false, 5)]
  frames.forEach((data, n) => shell.sendChunk(screen, { at: 90 + n / 2, data })) // before the call was live: at its beginning
  await new Promise((resolve) => setTimeout(resolve, 50))
  assert.equal(fake.heard.length, 0)
  fake.release()
  const live = await until(() => messages.find((m) => m.op === 'activity' && m.state === 'live'))
  assert.equal(live.sees, screen) // the island says it sees
  await until(() => fake.heard.length === 2)
  assert.deepEqual(fake.said.slice(3), [{ action: 'mic_state', enabled: true }, { action: 'video.state', source: 'screen', enabled: true }])
  // A frame: 0x06 for the screen, when it was taken in samples of the microphone, whether it stands alone, and itself.
  assert.deepEqual([...fake.heard[0]], [0x06, 0, 0, 0, 0, 0, 0, 0, 0, 1, ...frame(true, 4)])
  assert.deepEqual([...fake.heard[1]], [0x06, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...frame(false, 5)])

  // Then as they come: a frame taken two seconds into the call says so, in samples at 16 kHz; and sound says
  // it is sound.
  shell.sendChunk(screen, { at: 1e6, data: frame(false, 6) })
  shell.sendChunk(mic, { at: 1e6, data: new Uint8Array(960).fill(1) })
  await until(() => fake.heard.length === 4)
  assert.equal(fake.heard[2][0], 0x06)
  assert.ok(fake.heard[2].readBigUInt64LE(1) > 16000n * 1000n)
  assert.deepEqual([fake.heard[3][0], fake.heard[3].byteLength], [0x00, 641])

  shell.send({ op: 'key', key: 'fn+s' })
  await until(() => messages.findLast((m) => m.op === 'activity')?.state === 'ended')
  await feature.dispose()
  await done()
})

test('when MOSS-Live will not take video, looking ends and says why; talking to it is sound alone, as it was', async () => {
  const { fake, ctx, shell, messages, opened, done } = await calling()
  const feature = ctx.use(look, look.defaults)
  await until(() => feature.state === 2)
  fake.film = false
  shell.send({ op: 'key', key: 'fn+s' })
  await until(() => messages.findLast((m) => m.op === 'activity')?.state === 'ended')
  assert.equal(messages.findLast((m) => m.op === 'activity')!.reason, 'MOSS-Live would not take the screen')

  const before = fake.said.length
  shell.send({ op: 'key', key: 'fn+t' })
  const mic = await until(() => messages.findLast((m) => m.op === 'open' && m.port === 'mic')?.stream as number)
  await until(() => messages.findLast((m) => m.op === 'activity')?.state === 'live')
  assert.ok(!fake.said.slice(before).some((event) => event.action === 'media.mode'))
  const heard = fake.heard.length
  shell.sendChunk(mic, { at: 1e6, data: new Uint8Array(960).fill(1) })
  await until(() => fake.heard.length === heard + 1)
  assert.equal(fake.heard.at(-1)!.byteLength, 640) // bare
  shell.send({ op: 'key', key: 'fn+t' })
  await until(() => messages.findLast((m) => m.op === 'activity')?.state === 'ended')
  await feature.dispose()
  await done()
})

test('what MOSS will not set up ends the call, and says why', async () => {
  const { fake, shell, messages, done } = await calling()
  fake.refuse = 'unsupported sample_rate'
  shell.send({ op: 'key', key: 'fn+t' })
  await until(() => messages.findLast((m) => m.op === 'activity')?.state === 'ended')
  assert.equal(messages.findLast((m) => m.op === 'activity')!.reason, 'MOSS: unsupported sample_rate')
  assert.deepEqual(fake.said.map((event) => event.action), ['attach_session', 'media.configure']) // no voice, no instructions: not asked
  await done()
})

test('without a key there is nothing to call, and a key MOSI refuses is said to be refused', async () => {
  const { fake, close } = await mosi()
  const { ctx } = await shelled()
  const said: any[] = []
  ctx.on('magic/status', (source, value) => void (source === 'moss' && said.push(value)))
  const none = ctx.use(moss, { ...moss.defaults, key: '', server: fake.url })
  await until(() => said.length === 1)
  assert.equal(said[0].ok, false)
  assert.match(said[0].says, /Add your MOSI API key/)
  assert.equal(ctx.get('realtime'), undefined)
  await none.dispose()
  const wrong = ctx.use(moss, { ...moss.defaults, key: 'sk-wrong', server: fake.url })
  await until(() => said.length === 2)
  assert.deepEqual([said[1].ok, said[1].says], [false, 'MOSI refused the key (401)'])
  await wrong.dispose()
  await close()
})

test('sound goes from one rate to another a piece at a time, and stays the sound it was', () => {
  const tone = (n: number, rate: number, hz: number, late = 0) => {
    const pcm = new Int16Array(n)
    for (let i = 0; i < n; i++) pcm[i] = 8000 * Math.sin(2 * Math.PI * hz * (i / rate - late))
    return pcm
  }
  const down = new Resampler(24000, 16000)
  const whole = tone(24000, 24000, 440) // a second of 440 Hz
  const out: number[] = []
  for (let at = 0; at < whole.length; at += 480) out.push(...new Int16Array(down.take(new Uint8Array(whole.buffer, at * 2, 960)).slice().buffer))
  assert.equal(out.length, 16000)
  // It reads between a sample and the one before it, so what comes out is one sample of the input late.
  const wanted = tone(16000, 16000, 440, 1 / 24000)
  const worst = Math.max(...out.slice(1).map((sample, i) => Math.abs(sample - wanted[i + 1])))
  assert.ok(worst < 40, `the same tone at the new rate, to within the line between two samples: ${worst}`)
})
