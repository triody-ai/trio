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
    channels: 1,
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
      // A fifth of a second, as MOSI sends it: its rate and its channels in headers of their own, and the bytes
      // cut where the network cuts them, not where a sample ends.
      const bytes = (fake.rate / 5) * 2 * fake.channels
      response.writeHead(200, { 'content-type': 'audio/pcm', 'x-sample-rate': String(fake.rate), 'x-channels': String(fake.channels), 'x-bit-depth': '16' })
      response.write(Buffer.alloc(bytes / 2 - 1, 2))
      response.write(Buffer.alloc(3, 2))
      return void response.end(Buffer.alloc(bytes / 2 - 2, 2))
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


/** MOSS-Live as its reference writes it (https://platform.moss.cn/docs/reference/moss-live): a call's words in
 *  JSON, its sound and its video in binary frames.  What it was told and sent is kept.  With `answers` it says
 *  something back once it has heard a second of sound, which a call that waits for an answer needs. */
export async function mossLive(key = 'sk-moss', port = 0) {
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
    answers: false,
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
        if (binary) {
          fake.heard.push(data as Buffer)
          // A second of sound heard (tagged or bare, a frame is 20 ms): half a second of a quiet tone back.
          const sound = fake.heard.filter((frame) => frame[0] !== 0x06).length
          if (fake.answers && sound === 50) {
            const tone = Buffer.alloc(24000)
            for (let i = 0; i < 12000; i++) tone.writeInt16LE(Math.round(400 * Math.sin(i * 0.115)), 2 * i)
            say('response.audio.context', { chunk_id: 'c1', run_id: 'r1', turn_id: 't1' })
            ws.send(tone)
          }
          return
        }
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

/** ElevenLabs as its references write its hearing and its speaking: Scribe, a WebSocket that hears as it goes
 *  and says a thing is whole when it has been quiet for as long as it was told, and speech that streams back
 *  as bare PCM.  What it hears is always the same words. */
export async function elevenlabs(key = 'xi-test') {
  const fake = {
    url: '',
    listening: [] as URLSearchParams[], // what each session that hears was opened with
    spoken: [] as { path: string; body: any }[],
    sockets: [] as WebSocket[],
    words: '这是什么？',
    /** What a session says before it ends itself, when it is to. */
    end: (_type: string, _error: string) => {},
  }
  const http = createServer(async (request, response) => {
    let text = ''
    for await (const piece of request) text += piece
    if (request.headers['xi-api-key'] !== key) return void response.writeHead(401).end(JSON.stringify({ detail: { message: 'Invalid API key' } }))
    if (request.url === '/v2/voices?page_size=1') {
      response.writeHead(200, { 'content-type': 'application/json' })
      return void response.end(JSON.stringify({ voices: [{ voice_id: 'voice-9', name: 'Rachel' }], has_more: true, total_count: 20 }))
    }
    if (request.url!.startsWith('/v1/text-to-speech/')) {
      fake.spoken.push({ path: request.url!, body: JSON.parse(text) })
      // A fifth of a second at the rate asked for, one channel, cut where the network cuts it.
      response.writeHead(200, { 'content-type': 'application/octet-stream' })
      response.write(Buffer.alloc(4799, 2))
      return void response.end(Buffer.alloc(4801, 2))
    }
    response.writeHead(404).end('{}')
  })
  const sessions = new WebSocketServer({ noServer: true })
  http.on('upgrade', (request, socket, head) => {
    const url = new URL(request.url!, 'http://fake')
    if (request.headers['xi-api-key'] !== key || url.pathname !== '/v1/speech-to-text/realtime') return socket.destroy()
    sessions.handleUpgrade(request, socket, head, (ws) => {
      fake.sockets.push(ws)
      fake.listening.push(url.searchParams)
      const say = (event: object) => ws.send(JSON.stringify(event))
      const pause = Number(url.searchParams.get('vad_silence_threshold_secs'))
      let speaking = false
      let quiet = 0 // seconds of quiet since the last sound of what is being said
      say({ message_type: 'session_started', session_id: 's1', config: {} })
      fake.end = (message_type, error) => {
        say({ message_type, error })
        ws.close()
      }
      ws.on('message', (data) => {
        const event = JSON.parse(String(data))
        const pcm = Buffer.from(event.audio_base_64, 'base64')
        const loud = pcm.some((byte, i) => i % 2 === 1 && byte > 8 && byte < 248)
        if (loud) {
          if (!speaking) say({ message_type: 'partial_transcript', text: fake.words.slice(0, 2) })
          speaking = true
          quiet = 0
        } else if (speaking && (quiet += pcm.byteLength / 2 / event.sample_rate) >= pause) {
          speaking = false
          say({ message_type: 'committed_transcript', text: fake.words })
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
