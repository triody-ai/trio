// A call, end to end on the kernel's side: a shell that is not there taps a key and speaks, a server that
// does no math says back what it hears, and what each side was sent is what a real one would be.

import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as cesium from '../plugins/cesium.ts'
import * as talk from '../plugins/talk.ts'
import { looking, server, shelled, until } from './support.ts'

const frame = (fill: number) => new Uint8Array(960).fill(fill) // 20 ms of sound
const ended = (messages: any[]) => messages.findLast((m) => m.op === 'activity')?.state === 'ended'

async function talking(config: Record<string, unknown> = {}) {
  const fake = await server()
  const side = await shelled()
  side.shell.send({ op: 'hello', now: 100 })
  const provider = side.ctx.use(cesium, { ...cesium.defaults, key: '', server: fake.url, ...config })
  const feature = side.ctx.use(talk, talk.defaults)
  await until(() => feature.state === 2) // the server serves calls, so the feature is on
  const done = async () => {
    await feature.dispose()
    await provider.dispose()
    await fake.close()
  }
  return { fake, feature, ...side, done }
}

test('a tap opens a call: the microphone goes up, the voice comes down, the island shows it', async () => {
  const { fake, shell, messages, chunks, opened, done } = await talking()
  shell.send({ op: 'key', key: 'fn+t' })
  const [mic, speaker] = [await opened('mic'), await opened('speaker')]
  await until(() => messages.some((m) => m.op === 'activity' && m.state === 'live'))
  assert.deepEqual(
    messages.filter((m) => m.op === 'activity').map((m) => m.state),
    ['connecting', 'live'],
  )
  const live = messages.findLast((m) => m.op === 'activity')!
  assert.deepEqual([live.hear, live.say, live.sees], [mic, speaker, undefined])
  assert.ok(!messages.some((m) => m.op === 'open' && m.port === 'screen')) // talking is talking: the screen is not opened

  shell.sendChunk(mic, { at: 101, data: frame(7) })
  const said = await until(() => chunks.find((chunk) => chunk.stream === speaker))
  assert.deepEqual(said.data, frame(7)) // the server says what it hears
  assert.ok(said.at >= 100) // due on the shell's clock, not the kernel's

  shell.send({ op: 'key', key: 'fn+t' }) // and a second tap hangs up
  await until(() => ended(messages))
  await new Promise((resolve) => setTimeout(resolve, 30))
  assert.equal(messages.filter((m) => m.op === 'activity' && m.state === 'ended').length, 1) // said once
  for (const stream of [mic, speaker]) assert.ok(messages.some((m) => m.op === 'close' && m.stream === stream))
  assert.ok(messages.some((m) => m.op === 'truncate' && m.stream === speaker)) // what was unheard is cut
  await until(() => fake.heard.some((event) => event.type === 'input_audio_buffer.commit'))
  await done()
})

test('what is selected is said before the call begins, and Escape ends it', async () => {
  const { fake, shell, messages, opened, done } = await talking({ instructions: 'Be brief.', voice: 'NATM1' })
  shell.send({ op: 'key', key: 'fn+t' })
  shell.sendChunk(await opened('selection'), { at: 100, data: 'E = mc²' })
  const update = await until(() => fake.heard.find((event) => event.type === 'session.update'))
  assert.equal(update.session.voice, 'NATM1')
  assert.equal(update.session.instructions, 'Be brief.\n\nThe user has selected this text on their screen:\nE = mc²')
  await until(() => messages.some((m) => m.op === 'activity' && m.state === 'live'))
  shell.send({ op: 'key', key: 'escape' })
  await until(() => ended(messages))
  await done()
})

test('a model that only listens is shown no screen: the island stops saying it sees', async () => {
  const { ctx, shell, messages, opened, done } = await talking()
  const feature = ctx.use(looking)
  await until(() => feature.state === 2)
  shell.send({ op: 'key', key: 'right-command' })
  const screen = await opened('screen')
  assert.ok(messages.findLast((m) => m.op === 'activity')!.sees !== undefined) // offered, to begin with
  await until(() => messages.some((m) => m.op === 'activity' && m.state === 'live'))
  shell.sendChunk(screen, { at: 101, data: new Uint8Array([0xff, 0xd8]) })
  await until(() => messages.some((m) => m.op === 'close' && m.stream === screen))
  assert.equal(messages.findLast((m) => m.op === 'activity')!.sees, undefined)
  assert.equal(messages.findLast((m) => m.op === 'activity')!.state, 'live') // and the call goes on
  await feature.dispose()
  await done()
})

test('a call the server refuses ends with what the server said', async () => {
  const { fake, shell, messages, done } = await talking()
  fake.refuse = 'sessions'
  shell.send({ op: 'key', key: 'fn+t' })
  await until(() => ended(messages))
  assert.equal(messages.findLast((m) => m.op === 'activity')!.reason, 'refused: sessions')
  await done()
})

test('a microphone that may not be opened ends the call, and says why', async () => {
  const { shell, messages, opened, done } = await talking()
  shell.send({ op: 'key', key: 'fn+t' })
  const mic = await opened('mic')
  await until(() => messages.some((m) => m.op === 'activity' && m.state === 'live'))
  shell.send({ op: 'close', stream: mic, reason: 'Allow the microphone in System Settings' })
  await until(() => ended(messages))
  assert.equal(messages.findLast((m) => m.op === 'activity')!.reason, 'Allow the microphone in System Settings')
  assert.ok(!messages.some((m) => m.op === 'close' && m.stream === mic)) // the shell closed it: it is not told back
  await done()
})

test('the server asks for its frames later, and that much of the microphone is let go once', async () => {
  const { fake, shell, messages, opened, done } = await talking()
  shell.send({ op: 'key', key: 'fn+t' })
  const mic = await opened('mic')
  await until(() => messages.some((m) => m.op === 'activity' && m.state === 'live'))
  fake.sockets[0].send(JSON.stringify({ type: 'session.updated', session: { id: '1', frame_early_ms: 10 } }))
  await new Promise((resolve) => setTimeout(resolve, 20))
  shell.sendChunk(mic, { at: 101, data: frame(1) })
  shell.sendChunk(mic, { at: 101.02, data: frame(2) })
  const appended = await until(() => {
    const all = fake.heard.filter((event) => event.type === 'input_audio_buffer.append')
    return all.length === 2 && all
  })
  assert.deepEqual(appended.map((event: any) => Buffer.from(event.audio, 'base64').byteLength), [480, 960])
  await done()
})

test('a server that stops serving calls takes the feature down with it, and back', async () => {
  const { fake, feature, done } = await talking()
  fake.serves = []
  await until(() => feature.state !== 2, 8000)
  fake.serves = ['realtime']
  await until(() => feature.state === 2, 8000)
  await done()
})

test('a server with a key is asked with it', async () => {
  const fake = await server()
  fake.key = 'sk-test'
  const side = await shelled()
  const statuses: any[] = []
  side.ctx.on('magic/status', (source, value) => void (source === 'cesium' && statuses.push(value)))
  const without = side.ctx.use(cesium, { ...cesium.defaults, key: '', server: fake.url })
  await until(() => statuses.at(-1)?.state === 'unauthorized')
  await without.dispose()
  const keyed = side.ctx.use(cesium, { ...cesium.defaults, key: 'sk-test', server: fake.url })
  await until(() => statuses.at(-1)?.state === 'ready')
  assert.deepEqual(statuses.at(-1).serves, ['realtime'])
  const feature = side.ctx.use(talk, talk.defaults)
  await until(() => feature.state === 2)
  side.shell.send({ op: 'key', key: 'fn+t' })
  await until(() => side.messages.some((m) => m.op === 'activity' && m.state === 'live')) // the socket was let in
  await feature.dispose()
  await keyed.dispose()
  await fake.close()
})

// The same call over the server's other wire: its events on a data channel, its sound as Opus over UDP.

const tone = (n: number) => {
  const pcm = new Uint8Array(960)
  for (let i = 0; i < 480; i++) new DataView(pcm.buffer).setInt16(2 * i, 8000 * Math.sin((n * 480 + i) * 0.115), true)
  return pcm // 20 ms of 440 Hz
}

test('a call over WebRTC: the same events, and the sound as Opus each way', async () => {
  const { fake, shell, messages, chunks, opened, done } = await talking({ wire: 'webrtc', ice: '' })
  shell.send({ op: 'key', key: 'fn+t' })
  const [mic, speaker] = [await opened('mic'), await opened('speaker')]
  const live = await until(() => messages.find((m) => m.op === 'activity' && m.state === 'live'))
  assert.match(live.label as string, / · WebRTC$/) // the island says which wire it is on
  assert.equal(fake.sockets.length, 0) // and no WebSocket was opened for it

  for (let n = 0; n < 25; n++) {
    shell.sendChunk(mic, { at: 200 + n * 0.02, data: tone(n) }) // heard after the call was picked up
    await new Promise((resolve) => setTimeout(resolve, 20))
  }
  // Half a second went up in packets of 20 ms, and comes back the same length: a codec keeps time, not bytes.
  const voice = () => chunks.filter((chunk) => chunk.stream === speaker)
  await until(() => voice().length === 25)
  assert.ok(voice().every((chunk) => chunk.data.byteLength === 960))
  const loud = voice().slice(5).map((chunk) => Math.max(...new Int16Array(chunk.data.buffer)))
  assert.ok(loud.every((peak) => peak > 4000 && peak < 12000), `the tone came back as itself: ${loud}`)

  shell.send({ op: 'key', key: 'fn+t' })
  await until(() => ended(messages))
  await until(() => fake.peers[0].connectionState === 'closed') // the server knows at once: its channel closed
  await done()
})

test('left to itself, a call to a server out on the internet goes over WebRTC, and over a WebSocket when it cannot', async () => {
  const fake = await server()
  const { ctx, shell, messages } = await shelled()
  shell.send({ op: 'hello', now: 100 })
  const far = fake.url.replace('127.0.0.1', '0.0.0.0') // the same server, by an address that is not beside the Mac
  let provider = ctx.use(cesium, { ...cesium.defaults, key: '', server: far, ice: '' })
  let feature = ctx.use(talk, talk.defaults)
  await until(() => feature.state === 2)
  shell.send({ op: 'key', key: 'fn+t' })
  const live = await until(() => messages.find((m) => m.op === 'activity' && m.state === 'live'))
  assert.match(live.label as string, / · WebRTC$/)
  shell.send({ op: 'key', key: 'escape' })
  await until(() => ended(messages))
  await feature.dispose()
  await provider.dispose()

  fake.rtc = false // a server with no such route
  messages.length = 0
  provider = ctx.use(cesium, { ...cesium.defaults, key: '', server: far, ice: '' })
  feature = ctx.use(talk, talk.defaults)
  await until(() => feature.state === 2)
  shell.send({ op: 'key', key: 'fn+t' })
  const again = await until(() => messages.find((m) => m.op === 'activity' && m.state === 'live'))
  assert.doesNotMatch(again.label as string, /WebRTC/)
  assert.equal(fake.sockets.length, 1)
  await feature.dispose()
  await provider.dispose()
  await fake.close()
})

test('a server beside the Mac is near, and one with a name out in the world is not', async () => {
  const { near, iceServer } = await import('../plugins/lib/cesium-wires.ts')
  for (const url of ['http://127.0.0.1:8000', 'http://localhost:8000', 'http://192.168.1.20:8000', 'http://10.0.0.5', 'http://studio.local:8000', 'http://gpu:8000']) {
    assert.ok(near(url), url)
  }
  for (const url of ['https://calls.example.com', 'http://203.0.113.7:8000', 'http://172.32.0.1:8000']) {
    assert.ok(!near(url), url)
  }
  assert.deepEqual(iceServer('stun:stun.cloudflare.com:3478'), { urls: 'stun:stun.cloudflare.com:3478' })
  assert.deepEqual(iceServer('turn:me:p%40ss@relay.example.com:3478?transport=tcp'), {
    urls: 'turn:relay.example.com:3478?transport=tcp',
    username: 'me',
    credential: 'p@ss',
  })
})
