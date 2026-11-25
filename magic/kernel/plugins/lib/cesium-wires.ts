// The wires a call to a cesium server goes over.  A call is the same events whichever it is on
// (cesium.ts); a wire is how they travel, and how the sound does.
//
//   websocket   /v1/realtime: the events are its messages, and the sound is events too, PCM16 in base64.
//               It is TCP: right beside the server, and late all at once across the internet, where one
//               lost packet holds back every packet after it.
//   webrtc      /v1/realtime/calls: the events are a data channel's, and the sound is an Opus track each way,
//               over UDP, where a lost packet is lost and nothing waits for it.
//
// The server's side is python/cesium/calls.py and rtc.py.

/** What a wire brings: the server's events, the model's voice (PCM16 mono at 24 kHz), and its own end, with
 *  why when it was not hung up. */
export interface Brings {
  event(event: any): void
  voice(pcm: Uint8Array): void
  close(reason?: string): void
}

/** One call's wire. */
export interface Line {
  name: 'websocket' | 'webrtc'
  /** An event, to the server. */
  say(event: object): void
  /** A piece of the microphone, PCM16 mono at 24 kHz, heard at `at` on the app's clock. */
  hear(pcm: Uint8Array, at: number): void
  close(): void
  /** Take what the wire brings from now on, and what it brought before anyone took it. */
  on(brings: Brings): void
}

/** What came before it was taken is kept, in order: a server speaks as soon as its wire is up. */
function inbox(): { bring: <K extends keyof Brings>(kind: K, ...value: Parameters<Brings[K]>) => void; on: Line['on'] } {
  let brings: Brings | undefined
  const kept: [keyof Brings, unknown[]][] = []
  return {
    bring: (kind, ...value) => (brings ? (brings[kind] as (...value: unknown[]) => void)(...value) : void kept.push([kind, value])),
    on: (taker) => {
      brings = taker
      for (const [kind, value] of kept.splice(0)) (taker[kind] as (...value: unknown[]) => void)(...value)
    },
  }
}

const RATE = 24000
/** Opus's clock in RTP, whatever was sampled. */
const OPUS_RATE = 48000

export function websocket(base: string, headers: Record<string, string>): Line {
  const ws = new WebSocket(base.replace(/^http/, 'ws') + '/v1/realtime', { headers } as never)
  let failed: string | undefined
  const { bring, on } = inbox()
  const line: Line = {
    name: 'websocket',
    say: (event) => ws.readyState === WebSocket.OPEN && ws.send(JSON.stringify(event)),
    hear: (pcm) => line.say({ type: 'input_audio_buffer.append', audio: Buffer.from(pcm).toString('base64') }),
    close: () => {
      line.say({ type: 'input_audio_buffer.commit' })
      ws.close()
    },
    on,
  }
  ws.onmessage = ({ data }) => {
    const event = JSON.parse(data as string)
    if (event.type === 'response.output_audio.delta') bring('voice', Buffer.from(event.delta, 'base64'))
    else bring('event', event)
  }
  ws.onerror = () => (failed = 'no way to the server')
  ws.onclose = () => bring('close', failed)
  return line
}

/** An ICE server as `cesium serve --ice-server` writes one: `stun:HOST[:PORT]`, or a relay with its
 *  credentials in the URL, `turn:USER:PASS@HOST[:PORT][?transport=tcp]`. */
export function iceServer(url: string): { urls: string; username?: string; credential?: string } {
  const [scheme, rest] = [url.slice(0, url.indexOf(':')), url.slice(url.indexOf(':') + 1)]
  const at = rest.lastIndexOf('@')
  if (at < 0) return { urls: url }
  const [username, credential = ''] = rest.slice(0, at).split(':').map(decodeURIComponent)
  return { urls: `${scheme}:${rest.slice(at + 1)}`, username, credential }
}

/** Settles when the call is connected and its channel open; fails when there is no way to the server that
 *  way (it has no such route, or no path for UDP was found in `within` seconds). */
export async function webrtc(base: string, headers: Record<string, string>, ice: string[], within = 8): Promise<Line> {
  // Asked for when a call first goes this way: a server beside the Mac never needs them.
  const { RTCPeerConnection, MediaStreamTrack, RTCRtpCodecParameters, RtpPacket, RtpHeader } = await import('werift')
  const Opus = (await import('opusscript')).default

  const pc = new RTCPeerConnection({
    iceServers: ice.map(iceServer),
    codecs: { audio: [new RTCRtpCodecParameters({ mimeType: 'audio/opus', clockRate: OPUS_RATE, channels: 2 })], video: [] },
  })
  const track = new MediaStreamTrack({ kind: 'audio' })
  pc.addTransceiver(track, { direction: 'sendrecv' })
  const channel = pc.createDataChannel('oai-events')
  const encoder = new Opus(RATE, 1, Opus.Application.VOIP)
  const decoder = new Opus(RATE, 1, Opus.Application.VOIP)
  let open = true
  let began: number | undefined // when the first piece of the microphone was heard
  let sequence = Math.floor(Math.random() * 0xffff)
  let heard: number | undefined // the sequence number of the last packet of voice
  const { bring, on } = inbox()

  const line: Line = {
    name: 'webrtc',
    say: (event) => channel.readyState === 'open' && channel.send(JSON.stringify(event)),
    hear: (pcm, at) => {
      if (!open) return // hung up: what the microphone still gives goes nowhere
      // A packet's timestamp is where its sound belongs, so what was never heard here is a hole there,
      // and the call is not moved by it.
      began ??= at
      const header = new RtpHeader({
        payloadType: 96, // the sender writes the one that was agreed on
        sequenceNumber: (sequence = (sequence + 1) & 0xffff),
        timestamp: Math.round((at - began) * OPUS_RATE) >>> 0,
        marker: false,
      })
      track.writeRtp(new RtpPacket(header, encoder.encode(Buffer.from(pcm), pcm.byteLength / 2)))
    },
    close: () => {
      if (!open) return
      open = false
      encoder.delete()
      decoder.delete()
      // Hanging up is said, as it is over a WebSocket, and the channel given a moment to carry it: a server
      // told so lets go of the call at once.  One whose caller only goes quiet waits half a minute to be
      // sure, with the call's place held all the while.
      line.say({ type: 'input_audio_buffer.commit' })
      setTimeout(() => {
        channel.close()
        void pc.close()
      }, 250)
    },
    on,
  }

  pc.onTrack.subscribe((voice) => {
    voice.onReceiveRtp.subscribe((packet) => {
      if (!open) return
      const number = packet.header.sequenceNumber
      if (heard !== undefined) {
        // A packet lost is silence in its place; one that comes after its turn had its place taken.
        const ahead = (number - heard) & 0xffff
        if (ahead === 0 || ahead > 0x8000) return
        if (ahead > 1 && ahead <= 10) bring('voice', new Uint8Array((ahead - 1) * 2 * (RATE / 50)))
      }
      heard = number
      bring('voice', decoder.decode(packet.payload))
    })
  })
  channel.onMessage.subscribe((data) => typeof data === 'string' && bring('event', JSON.parse(data)))
  pc.connectionStateChange.subscribe((state) => {
    if (!open || (state !== 'failed' && state !== 'closed' && state !== 'disconnected')) return
    const reason = state === 'closed' ? undefined : 'The connection to the server was lost'
    line.close()
    bring('close', reason)
  })

  try {
    // The offer goes up whole, every candidate in it, as the server's answer comes down.
    await pc.setLocalDescription(await pc.createOffer())
    if (pc.iceGatheringState !== 'complete') {
      await Promise.race([
        new Promise<void>((resolve) => pc.iceGatheringStateChange.subscribe((state) => state === 'complete' && resolve())),
        new Promise((resolve) => setTimeout(resolve, 2000)),
      ])
    }
    const answer = await fetch(base + '/v1/realtime/calls', {
      method: 'POST',
      headers: { ...headers, 'Content-Type': 'application/sdp' },
      body: pc.localDescription!.sdp,
      signal: AbortSignal.timeout(within * 1000),
    })
    if (answer.status !== 201) throw new Error(`the server answered ${answer.status}`)
    await pc.setRemoteDescription({ type: 'answer', sdp: await answer.text() })
    if (channel.readyState !== 'open') {
      await new Promise<void>((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('no path for UDP was found')), within * 1000)
        channel.stateChanged.subscribe((state) => {
          if (state !== 'open') return
          clearTimeout(timer)
          resolve()
        })
      })
    }
  } catch (error) {
    line.close()
    throw error
  }
  return line
}

/** Whether a server is beside the Mac or on its own network: where a WebSocket is on time. */
export function near(url: string): boolean {
  const host = new URL(url).hostname.replace(/^\[|\]$/g, '')
  return (
    host === 'localhost' || host === '::1' || host.endsWith('.local') || !host.includes('.') ||
    /^(127\.|10\.|192\.168\.|169\.254\.|172\.(1[6-9]|2\d|3[01])\.)/.test(host)
  )
}
