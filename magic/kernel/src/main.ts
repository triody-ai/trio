// The kernel of cesium-magic: a Cordis context, the body the shell gives it, and the plugins its config names.
//
// The shell starts it and talks to it over its stdin and stdout (wire.ts); what it logs goes to stderr.
//   MAGIC_HOME   where the config, the plugins folder and the usage are kept

import { Context } from 'cordis'
import { homedir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import * as body from './body.ts'
import { Loader } from './loader.ts'
import { Wire } from './wire.ts'

// stdout is the wire: nothing else may write there.
console.log = console.info = console.debug = (...args: unknown[]) => console.error(...args)

const home = process.env.MAGIC_HOME ?? join(homedir(), 'Library', 'Application Support', 'cesium-magic')
process.env.MAGIC_HOME = home
const builtin = fileURLToPath(new URL('../plugins', import.meta.url))

const wire = new Wire(process.stdin, process.stdout)
const ctx = new Context()
await ctx.use(body, { wire })

const loader = new Loader(ctx, home, builtin)
const status: Record<string, unknown> = {} // by plugin name

// What Settings shows, said whenever it changes and not more than every 50 ms.
let telling: NodeJS.Timeout | undefined
function tell(): void {
  telling ??= setTimeout(() => {
    telling = undefined
    wire.send({ op: 'state', plugins: loader.rows(), status })
  }, 50)
}
loader.onchange = tell
ctx.on('magic/status', (source, value) => {
  status[source] = value
  tell()
})

// A key tapped for a feature that is waiting gets an answer all the same: the island says what is missing.
ctx.on('hotkey/tap', (key) => {
  const waiting = loader.rows().find((row) => row.state === 'waiting' && row.config.key === key)
  if (!waiting) return
  const cannot = Object.values(status).find((value) => (value as { cannot?: string })?.cannot) as { cannot: string } | undefined
  wire.send({ op: 'activity', id: 0, state: 'ended', reason: cannot?.cannot ?? `Nothing provides ${waiting.waiting[0]}` })
})

let started = false
ctx.on('shell/message', async (message) => {
  if (message.op === 'hello') {
    loader.secrets = (message.secrets as Record<string, string>) ?? {}
    if (!started) {
      started = true
      await loader.start()
    }
    tell()
  } else if (message.op === 'configure') {
    await loader.configure(message.id as string, message.config as Record<string, unknown>)
  } else if (message.op === 'enable') {
    await loader.enable(message.id as string, message.on as boolean)
  } else if (message.op === 'choose') {
    await loader.choose(message.capability as string, message.id as string)
  } else if (message.op === 'secret') {
    await loader.secret(message.name as string, message.value as string)
  }
})

// The shell is gone: so is the kernel.
wire.onclose = () => process.exit(0)
process.on('uncaughtException', (error) => console.error('kernel:', error))
process.on('unhandledRejection', (error) => console.error('kernel:', error))
wire.send({ op: 'ready' })
