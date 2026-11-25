// What the kernel's tests share: a shell that is not there, and a server that does no math.

import { Context } from 'cordis'
import { createServer, type Server } from 'node:http'
import { PassThrough } from 'node:stream'
import { MediaStreamTrack, RTCPeerConnection, RTCRtpCodecParameters } from 'werift'
import { WebSocketServer, type WebSocket } from 'ws'
import * as body from '../src/body.ts'
import { Wire, type Message } from '../src/wire.ts'

/** Until `what` holds, looked at every few milliseconds; fails the test when it never does. */
export async function until<T>(what: () => T | undefined | false, ms = 5000): Promise<T> {
  const end = Date.now() + ms
  for (;;) {
    const value = what()
    if (value) return value
    if (Date.now() > end) throw new Error('never: ' + what)
    await new Promise((resolve) => setTimeout(resolve, 5))
  }
}

/** A kernel's context with a body, and the shell's end of its wire: what it was sent, and a way to answer. */
export async function shelled() {
  const up = new PassThrough()
  const down = new PassThrough()
  const shell = new Wire(up, down)
  const messages: Message[] = []
  const chunks: { stream: number; at: number; data: Uint8Array }[] = []
  shell.onmessage = (message) => messages.push(message)
  shell.onchunk = (stream, chunk) => chunks.push({ stream, ...chunk })
  const ctx = new Context()
  await ctx.use(body, { wire: new Wire(down, up) })
  /** The stream the kernel opened on a part of the body, once it has. */
  const opened = (port: string) =>
    until(() => messages.find((message) => message.op === 'open' && message.port === port)?.stream as number)
  return { ctx, shell, messages, chunks, opened }
}

/** A feature that shows the model the screen as well, as one that looks will: Talk is sound alone.  It opens
 *  its call on right Command. */
export const looking = {
  name: 'looking',
  inject: ['mic', 'screen', 'speaker', 'island', 'realtime'],
  apply(ctx: Context) {
    let call: { close(): void } | undefined
    ctx.on('hotkey/tap', (key) => {
      if (key !== 'right-command') return
      const mine = ctx.realtime.call({ hear: [ctx.mic, ctx.screen], say: ctx.speaker })
      ctx.island.show((call = mine))
    })
    ctx.effect(() => () => call?.close()) // turned off in the middle of a call: the call ends with it
  },
}

export interface FakeServer {
  url: string
  /** The calls' sockets, as they came. */
  sockets: WebSocket[]
  /** Every event a call sent. */
  heard: any[]
  /** What the server says it serves; change it and the next look finds it. */
  serves: string[]
  key?: string
  /** Refuse the next call at the door with this code. */
  refuse?: string
  /** Milliseconds it waits before saying back what it heard.  At once is right for a test, and no use to a
   *  person, whose own voice covers it. */
  delay: number
  /** Whether it takes calls over WebRTC too (/v1/realtime/calls), and the calls it has that way. */
  rtc: boolean
  peers: RTCPeerConnection[]
  close(): Promise<void>
}

/** What the server says to an event of a call's, whichever wire it came by. */
function answer(fake: FakeServer, event: any, say: (event: object) => void, hangUp: () => void): void {
  fake.heard.push(event)
  if (event.type === 'session.update') {
    if (fake.refuse) {
      say({ type: 'error', error: { code: fake.refuse, message: `refused: ${fake.refuse}`, retryable: true } })
      return hangUp()
    }
    say({ type: 'session.updated', session: { id: '1', voice: event.session.voice ?? 'NATF2' } })
  } else if (event.type === 'conversation.item.create') {
    say({ type: 'error', error: { code: 'not_supported', message: 'not an event this model takes' } })
  }
}

/** A call over WebRTC, as rtc.py takes one: the offer answered, the events on the caller's data channel, and
 *  the sound it sends said back to it. */
async function peer(fake: FakeServer, offer: string): Promise<string> {
  const opus = new RTCRtpCodecParameters({ mimeType: 'audio/opus', clockRate: 48000, channels: 2 })
  const pc = new RTCPeerConnection({ codecs: { audio: [opus], video: [] } })
  fake.peers.push(pc)
  const voice = new MediaStreamTrack({ kind: 'audio' })
  pc.onTrack.subscribe((track) => track.onReceiveRtp.subscribe((packet) => voice.writeRtp(packet)))
  pc.onDataChannel.subscribe((channel) => {
    const say = (event: object) => channel.send(JSON.stringify(event))
    channel.stateChanged.subscribe((state) => {
      if (state === 'open') say({ type: 'session.created', session: { model: 'tiny', voices: ['NATF2'], capabilities: {} } })
      if (state === 'closed') void pc.close() // the caller hung up
    })
    channel.onMessage.subscribe((data) => answer(fake, JSON.parse(String(data)), say, () => void pc.close()))
  })
  await pc.setRemoteDescription({ type: 'offer', sdp: offer })
  const [audio] = pc.getTransceivers()
  audio.sender.replaceTrack(voice)
  audio.setDirection('sendrecv') // it hears, and it speaks
  await pc.setLocalDescription(await pc.createAnswer())
  await new Promise((resolve) => setTimeout(resolve, 200)) // its candidates are in the answer: it does not trickle
  return pc.localDescription!.sdp
}

/** A cesium server as a client sees one: /ready, /v1/models, and calls that are picked up and said back, over a
 *  WebSocket (/v1/realtime) and over WebRTC (/v1/realtime/calls). */
export async function server(port = 0): Promise<FakeServer> {
  const fake = { sockets: [], heard: [], serves: ['realtime'], rtc: true, peers: [], delay: 0 } as unknown as FakeServer
  const http: Server = createServer(async (request, response) => {
    const json = (status: number, value: unknown) => {
      response.writeHead(status, { 'content-type': 'application/json' })
      response.end(JSON.stringify(value))
    }
    if (request.url === '/ready') return json(200, { status: 'ready', sessions: 0, room: 4 })
    if (fake.key && request.headers.authorization !== `Bearer ${fake.key}`) return json(401, { error: {} })
    if (request.url === '/v1/models') {
      return json(200, { data: [{ id: 'tiny', pipelines: fake.serves, inputs: [], voices: ['NATF2'] }] })
    }
    if (request.url === '/v1/realtime/calls' && request.method === 'POST' && fake.rtc) {
      let offer = ''
      for await (const piece of request) offer += piece
      response.writeHead(201, { 'content-type': 'application/sdp' })
      return response.end(await peer(fake, offer))
    }
    json(404, {})
  })
  const calls = new WebSocketServer({ noServer: true })
  http.on('upgrade', (request, socket, head) => {
    if (fake.key && request.headers.authorization !== `Bearer ${fake.key}`) return socket.destroy()
    calls.handleUpgrade(request, socket, head, (ws) => {
      fake.sockets.push(ws)
      const say = (event: object) => ws.send(JSON.stringify(event))
      say({ type: 'session.created', session: { model: 'tiny', voices: ['NATF2'], capabilities: {} } })
      ws.on('message', (data) => {
        const event = JSON.parse(String(data))
        if (event.type === 'input_audio_buffer.append') {
          fake.heard.push(event)
          const back = () => ws.readyState === ws.OPEN && say({ type: 'response.output_audio.delta', delta: event.audio })
          return fake.delay ? void setTimeout(back, fake.delay) : back() // it says what it hears
        }
        answer(fake, event, say, () => ws.close(1013))
      })
    })
  })
  await new Promise<void>((resolve) => http.listen(port, '127.0.0.1', resolve))
  fake.url = `http://127.0.0.1:${(http.address() as { port: number }).port}`
  fake.close = () =>
    new Promise((resolve) => {
      for (const ws of fake.sockets) ws.terminate()
      for (const pc of fake.peers) void pc.close()
      http.close(() => resolve())
      http.closeAllConnections()
    })
  return fake
}

/** MOSI as its three references write it: a session that watches (MOSS-VL-Realtime, a WebSocket), speech into
 *  words and words into speech (HTTP).  What it was sent is kept; what it hears is always the same words. */
export async function mosi(port = 0) {
  const fake = {
    url: '',
    heard: [] as { model: string; wav: Buffer }[], // what was sent to be put into words
    spoken: [] as any[], // what was asked to be said
    said: [] as any[], // what the watching session was told, in JSON
    pictures: [] as Buffer[],
    sockets: [] as WebSocket[],
    /** End the session that is open, as MOSI does when it has seen all it can hold. */
    exhaust: () => {},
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
      fake.exhaust = () => {
        say({ type: 'error', code: 'context_exhausted', message: 'the session has seen all it can hold' })
        ws.close()
      }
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
  await new Promise<void>((resolve) => http.listen(port, '127.0.0.1', resolve))
  fake.url = `http://127.0.0.1:${(http.address() as { port: number }).port}`
  const close = () =>
    new Promise<void>((resolve) => {
      for (const ws of fake.sockets) ws.terminate()
      http.close(() => resolve())
      http.closeAllConnections()
    })
  return { fake, close }
}

