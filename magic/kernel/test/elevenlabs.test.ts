// The ElevenLabs provider against a server that speaks as ElevenLabs' reference writes it
// (https://elevenlabs.io/docs/eleven-agents/api-reference): the agent it makes, the address it asks for, what a
// call sends and hears.  The server is this file's reading of that reference, not ElevenLabs' own.

import assert from 'node:assert/strict'
import { mkdtemp, readFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { WebSocketServer, type WebSocket } from 'ws'
import * as elevenlabs from '../plugins/elevenlabs.ts'
import * as talk from '../plugins/talk.ts'
import { shelled, until } from './support.ts'

async function eleven(key = 'xi-test') {
  const fake = { asked: [] as { method: string; path: string; body?: any }[], said: [] as any[], sockets: [] as WebSocket[], url: '', sounds: 'pcm_24000' }
  const http = createServer(async (request, response) => {
    let text = ''
    for await (const piece of request) text += piece
    const json = (status: number, value: unknown) => {
      response.writeHead(status, { 'content-type': 'application/json' })
      response.end(JSON.stringify(value))
    }
    if (request.headers['xi-api-key'] !== key) return json(401, { detail: { status: 'invalid_api_key', message: 'Invalid API key' } })
    const path = request.url!
    fake.asked.push({ method: request.method!, path, body: text ? JSON.parse(text) : undefined })
    if (path === '/v1/convai/agents/create') return json(200, { agent_id: 'agent_abc123' })
    if (path.startsWith('/v1/convai/conversation/get-signed-url')) {
      return json(200, { signed_url: `${fake.url.replace('http', 'ws')}/v1/convai/conversation?agent_id=agent_abc123&conversation_signature=sig` })
    }
    json(200, { agent_id: 'agent_abc123' })
  })
  const calls = new WebSocketServer({ noServer: true })
  http.on('upgrade', (request, socket, head) => {
    if (!request.url!.includes('conversation_signature=sig')) return socket.destroy()
    calls.handleUpgrade(request, socket, head, (ws) => {
      fake.sockets.push(ws)
      ws.on('message', (data) => {
        const event = JSON.parse(String(data))
        fake.said.push(event)
        if (event.type === 'conversation_initiation_client_data') {
          ws.send(JSON.stringify({
            type: 'conversation_initiation_metadata',
            conversation_initiation_metadata_event: { conversation_id: 'c1', agent_output_audio_format: fake.sounds, user_input_audio_format: fake.sounds },
          }))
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

async function home() {
  process.env.MAGIC_HOME = await mkdtemp(join(tmpdir(), 'magic-'))
  return process.env.MAGIC_HOME
}

test('with a key an agent is made once, kept, and told again only when what it is told changes', async () => {
  const dir = await home()
  const { fake, close } = await eleven()
  const { ctx } = await shelled()
  const said: any[] = []
  ctx.on('magic/status', (source, value) => void (source === 'elevenlabs' && said.push(value)))
  const config = { ...elevenlabs.defaults, key: 'xi-test', server: fake.url }

  let provider = ctx.use(elevenlabs, config)
  await until(() => said.at(-1)?.ok)
  assert.deepEqual(fake.asked.map((ask) => `${ask.method} ${ask.path}`), ['POST /v1/convai/agents/create'])
  const made = fake.asked[0].body.conversation_config
  assert.deepEqual([made.asr.user_input_audio_format, made.tts.agent_output_audio_format], ['pcm_24000', 'pcm_24000'])
  assert.deepEqual([made.agent.language, made.tts.model_id], ['en', undefined])
  assert.equal(JSON.parse(await readFile(join(dir, 'elevenlabs.json'), 'utf8')).agent, 'agent_abc123')
  assert.equal(said.at(-1).says, 'Ready · en · agent abc123')
  await provider.dispose()

  provider = ctx.use(elevenlabs, config) // again, the same: nothing is made, nothing told
  await until(() => said.length === 2)
  assert.equal(fake.asked.length, 1)
  await provider.dispose()

  provider = ctx.use(elevenlabs, { ...config, language: 'zh' }) // another language: the same agent, told so
  await until(() => said.length === 3)
  assert.deepEqual(`${fake.asked[1].method} ${fake.asked[1].path}`, 'PATCH /v1/convai/agents/agent_abc123')
  assert.deepEqual([fake.asked[1].body.conversation_config.agent.language, fake.asked[1].body.conversation_config.tts.model_id], ['zh', 'eleven_flash_v2_5'])
  await provider.dispose()
  await close()
})

test('a call to an agent: a signed address, sound in JSON each way, cut when it is spoken over', async () => {
  await home()
  const { fake, close } = await eleven()
  const { ctx, shell, messages, chunks, opened } = await shelled()
  shell.send({ op: 'hello', now: 100 })
  const provider = ctx.use(elevenlabs, { ...elevenlabs.defaults, key: 'xi-test', server: fake.url })
  const feature = ctx.use(talk, talk.defaults)
  await until(() => feature.state === 2)

  shell.send({ op: 'key', key: 'fn+t' })
  const [mic, speaker] = [await opened('mic'), await opened('speaker')]
  shell.sendChunk(await opened('selection'), { at: 100, data: 'the selected words' })
  await until(() => messages.find((m) => m.op === 'activity' && m.state === 'live'))
  assert.ok(fake.asked.some((ask) => ask.path === '/v1/convai/conversation/get-signed-url?agent_id=agent_abc123'))
  await until(() => fake.said.length === 2)
  assert.deepEqual(fake.said[1], { type: 'contextual_update', text: 'The user has selected this text on their screen:\nthe selected words' })

  shell.sendChunk(mic, { at: 200, data: new Uint8Array(960).fill(5) })
  await until(() => fake.said.length === 3)
  assert.deepEqual(Buffer.from(fake.said[2].user_audio_chunk, 'base64'), Buffer.alloc(960, 5))

  const ws = fake.sockets[0]
  ws.send(JSON.stringify({ type: 'audio', audio_event: { audio_base_64: Buffer.alloc(1920, 3).toString('base64'), event_id: 1 } }))
  const voice = await until(() => chunks.find((chunk) => chunk.stream === speaker))
  assert.deepEqual(voice.data, new Uint8Array(1920).fill(3))
  ws.send(JSON.stringify({ type: 'interruption', interruption_event: { event_id: 1 } }))
  await until(() => messages.some((m) => m.op === 'truncate' && m.stream === speaker))
  ws.send(JSON.stringify({ type: 'ping', ping_event: { event_id: 7, ping_ms: 50 } }))
  await until(() => fake.said.some((event) => event.type === 'pong' && event.event_id === 7))

  shell.send({ op: 'key', key: 'fn+t' })
  await until(() => messages.findLast((m) => m.op === 'activity')?.state === 'ended')
  await until(() => ws.readyState === ws.CLOSED)
  await feature.dispose()
  await provider.dispose()
  await close()
})

test('an agent of your own that hears at another rate is given the microphone at that rate', async () => {
  await home()
  const { fake, close } = await eleven()
  fake.sounds = 'pcm_16000'
  const { ctx, shell, messages, chunks, opened } = await shelled()
  shell.send({ op: 'hello', now: 100 })
  const provider = ctx.use(elevenlabs, { ...elevenlabs.defaults, key: 'xi-test', server: fake.url, agent: 'agent_mine' })
  const feature = ctx.use(talk, talk.defaults)
  await until(() => feature.state === 2)
  assert.deepEqual(fake.asked.map((ask) => `${ask.method} ${ask.path}`), ['GET /v1/convai/agents/agent_mine']) // asked after, not made
  shell.send({ op: 'key', key: 'fn+t' })
  const [mic, speaker] = [await opened('mic'), await opened('speaker')]
  await until(() => messages.find((m) => m.op === 'activity' && m.state === 'live'))
  shell.sendChunk(mic, { at: 200, data: new Uint8Array(960) })
  const up = await until(() => fake.said.find((event) => event.user_audio_chunk))
  assert.equal(Buffer.from(up.user_audio_chunk, 'base64').byteLength, 640) // 20 ms at 16 kHz
  fake.sockets[0].send(JSON.stringify({ type: 'audio', audio_event: { audio_base_64: Buffer.alloc(640).toString('base64'), event_id: 1 } }))
  const voice = await until(() => chunks.find((chunk) => chunk.stream === speaker))
  assert.equal(voice.data.byteLength, 960) // and its voice comes back at the Mac's
  await feature.dispose()
  await provider.dispose()
  await close()
})

test('a key ElevenLabs refuses is said in its own words, and no key at all is asked for', async () => {
  await home()
  const { fake, close } = await eleven()
  const { ctx } = await shelled()
  const said: any[] = []
  ctx.on('magic/status', (source, value) => void (source === 'elevenlabs' && said.push(value)))
  const none = ctx.use(elevenlabs, { ...elevenlabs.defaults, key: '', server: fake.url })
  await until(() => said.length === 1)
  assert.match(said[0].says, /Add your ElevenLabs API key/)
  await none.dispose()
  const wrong = ctx.use(elevenlabs, { ...elevenlabs.defaults, key: 'xi-wrong', server: fake.url })
  await until(() => said.length === 2)
  assert.deepEqual([said[1].ok, said[1].says], [false, 'ElevenLabs: Invalid API key'])
  assert.equal(ctx.get('realtime'), undefined)
  await wrong.dispose()
  await close()
})
