// ElevenLabs Agents, as what the Mac can do: with a key, `realtime` is provided.
//
// An agent is ElevenLabs' own row of three models: one that hears, a language model, one that speaks.  It is
// theirs to run and has to exist in the account before it can be called, so the first time there is a key an
// agent named cesium-magic is made there, and its id kept beside the config; `agent` names one of your own
// instead.  When what the agent is told changes (the language, the voice, the instructions), it is told again.
//
// A call is a WebSocket (https://elevenlabs.io/docs/eleven-agents/api-reference/eleven-agents/websocket),
// opened by a signed address the key asks for.  Its sound is base64 in JSON, both ways, at the rates the agent
// was made with; it says when it is spoken over (`interruption`), and what was said and not yet heard is cut.
// It pings, and is answered.

import type { Context } from 'cordis'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import type { Call, Ports } from '../src/types.ts'
import { Resampler } from './lib/sound.ts'

export const name = 'elevenlabs'
export const title = 'Agents'
export const description = 'A voice agent by ElevenLabs: it hears, thinks and speaks, in many languages. Billed to your key'
export const inject = ['magic']
export const provider = 'ElevenLabs'
export const provides = ['realtime']
export const icon = 'cloud'
export const defaults = { language: 'en', voice: '', instructions: '', agent: '', server: 'https://api.elevenlabs.io' }
export const secrets = ['key']
export const account = 'elevenlabs' // one key for everything of ElevenLabs'
export const labels = { key: 'API key', agent: 'Agent ID', voice: 'Voice ID' }
export const advanced = ['instructions', 'agent', 'server']

type Config = typeof defaults & { key: string }

const RATE = 24000
const PROMPT = "You are a voice assistant on the user's Mac. Answer briefly, as in conversation."

/** What an agent is made with, and told again with when it changes. */
function made(config: Config): object {
  return {
    name: 'cesium-magic',
    conversation_config: {
      agent: { first_message: '', language: config.language, prompt: { prompt: config.instructions || PROMPT } },
      // Sound at the Mac's own rate, both ways.
      asr: { user_input_audio_format: `pcm_${RATE}` },
      tts: {
        agent_output_audio_format: `pcm_${RATE}`,
        // English agents speak with the model they come with; any other language needs one that has it.
        ...(config.language === 'en' ? {} : { model_id: 'eleven_flash_v2_5' }),
        ...(config.voice ? { voice_id: config.voice } : {}),
      },
      conversation: { client_events: ['conversation_initiation_metadata', 'audio', 'interruption', 'ping', 'agent_response'] },
    },
  }
}

export function apply(ctx: Context, config: Config) {
  const base = config.server.replace(/\/+$/, '')
  const host = base.replace(/^\w+:\/\//, '')
  const headers = { 'xi-api-key': config.key, 'Content-Type': 'application/json' }
  /** The agent made here, and what it was made with: kept from one run to the next. */
  const kept = join(process.env.MAGIC_HOME!, 'elevenlabs.json')
  let agent = config.agent
  let withdraw: (() => unknown) | undefined

  async function asked(path: string, method: string, body?: object): Promise<any> {
    const response = await fetch(base + path, { method, headers, body: body && JSON.stringify(body), signal: AbortSignal.timeout(15000) })
    if (response.ok) return response.json()
    const said = await response.json().catch(() => ({}))
    throw new Error(said?.detail?.message ?? said?.detail ?? `ElevenLabs answered ${response.status}`)
  }

  /** Have an agent to call: the one named, or the one made here, made now if it was not, told again if what
   *  it is told has changed. */
  async function ready(): Promise<void> {
    let status: { ok: boolean; says: string; cannot?: string }
    if (!config.key) {
      status = { ok: false, says: 'Add your ElevenLabs API key (elevenlabs.io)', cannot: 'ElevenLabs needs your API key: add it in cesium-magic' }
    } else {
      try {
        if (!agent) {
          const telling = JSON.stringify(made(config))
          const was = await readFile(kept, 'utf8').then(JSON.parse, () => ({}))
          if (!was.agent) agent = (await asked('/v1/convai/agents/create', 'POST', made(config))).agent_id
          else if (was.telling !== telling) await asked(`/v1/convai/agents/${(agent = was.agent)}`, 'PATCH', made(config))
          else agent = was.agent
          await writeFile(kept, JSON.stringify({ agent, telling }))
        } else {
          await asked(`/v1/convai/agents/${agent}`, 'GET')
        }
        status = { ok: true, says: `Ready · ${config.language} · agent ${agent.slice(-6)}` }
      } catch (error) {
        const why = String((error as Error).message)
        status = { ok: false, says: `ElevenLabs: ${why}`, cannot: `ElevenLabs: ${why}` }
      }
    }
    if (ctx.fiber.uid === null) return // turned off while it asked: there is nobody to tell, and nothing to give
    ctx.emit('magic/status', name, status)
    if (status.ok && !withdraw) withdraw = ctx.provide('realtime', { call })
  }

  function call(ports: Ports): Call {
    const call = new ctx.magic.Call(ports)
    call.label = `ElevenLabs · ${config.language}`
    carry(call).catch((error) => call.end(`ElevenLabs: ${(error as Error).message}`))
    return call
  }

  async function carry(call: Call): Promise<void> {
    // A private agent is called at an address signed for the purpose, good for a quarter of an hour.
    const { signed_url } = await asked(`/v1/convai/conversation/get-signed-url?agent_id=${agent}`, 'GET')
    if (call.state === 'ended') return
    const ws = new WebSocket(signed_url)
    const say = (event: object) => ws.readyState === WebSocket.OPEN && ws.send(JSON.stringify(event))
    const mic = call.hear.find((stream) => stream.kind === 'audio')
    let failed: string | undefined
    let due = 0 // when the voice already given has all been heard
    let up: Resampler | undefined // the microphone to the rate the agent hears at, when it is not the Mac's
    let down: Resampler | undefined // and its voice back

    ws.onmessage = async ({ data }) => {
      const event = JSON.parse(data as string)
      if (event.type === 'conversation_initiation_metadata') {
        // The rates are the agent's to say: one made here is at the Mac's, one of the owner's may not be.
        const formats = event.conversation_initiation_metadata_event
        const [hears, speaks] = [formats.user_input_audio_format, formats.agent_output_audio_format].map((format: string) =>
          Number(/^pcm_(\d+)$/.exec(format ?? '')?.[1]),
        )
        if (!hears || !speaks) return end(`ElevenLabs: an agent whose sound is ${formats.agent_output_audio_format} cannot be heard here`)
        if (hears !== RATE) up = new Resampler(RATE, hears)
        if (speaks !== RATE) down = new Resampler(speaks, RATE)
        // What the call is about: what is selected is said before a word is.
        const about = (await call.about?.first(200))?.data
        if (about) say({ type: 'contextual_update', text: `The user has selected this text on their screen:\n${about}` })
        call.live()
        for (const stream of call.hear) if (stream.kind === 'image') stream.close('this model only listens')
        const since = call.since!
        mic?.subscribe({
          chunk: ({ at, data }) => {
            if (at < since) return
            const pcm = up ? up.take(data as Uint8Array) : (data as Uint8Array)
            say({ user_audio_chunk: Buffer.from(pcm).toString('base64') })
          },
          close: (reason) => call.end(reason ?? 'The microphone closed'),
        })
      } else if (event.type === 'audio') {
        const heard = Buffer.from(event.audio_event.audio_base_64, 'base64')
        const pcm = down ? down.take(heard) : heard
        const at = Math.max(ctx.magic.now(), due)
        due = at + pcm.byteLength / 2 / RATE
        call.say.append({ at, data: pcm })
      } else if (event.type === 'interruption') {
        call.say.truncate(ctx.magic.now()) // it was spoken over
        due = 0
      } else if (event.type === 'ping') {
        say({ type: 'pong', event_id: event.ping_event.event_id })
      } else if (event.type === 'client_error') {
        failed = `ElevenLabs: ${event.error_event?.message ?? 'it failed'}`
      }
    }

    const end = (reason?: string) => {
      failed ??= reason
      ws.close()
    }
    ws.onopen = () => say({ type: 'conversation_initiation_client_data' })
    ws.onerror = () => (failed ??= `No way to ${host}`)
    ws.onclose = (close) =>
      call.end(failed ?? (call.state === 'connecting' ? `ElevenLabs did not pick up${close.reason ? `: ${close.reason}` : ''}` : undefined))
    void call.closed.then(() => {
      ws.close()
      if (call.since !== undefined) {
        ctx.emit('magic/usage', { capability: 'realtime', provider: name, seconds: ctx.magic.now() - call.since })
      }
    })
  }

  void ready()
}
