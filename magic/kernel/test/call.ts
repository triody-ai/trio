// One call to a server somebody runs, by the plugins that ship, with a shell that is not there:
// `node test/call.ts <url> [seconds] [selection] [wire]` prints what happened as JSON.  tests/programs/test_magic.py runs it
// against a server as `cesium serve` makes one.

import * as cesium from '../plugins/cesium.ts'
import * as talk from '../plugins/talk.ts'
import { shelled, until } from './support.ts'

const [url, seconds = '1', selected, wire = 'auto'] = process.argv.slice(2)
const { ctx, shell, messages, chunks, opened } = await shelled()
shell.send({ op: 'hello', now: 0 })
const status: Record<string, unknown>[] = []
ctx.on('magic/status', (source, value) => void (source === 'cesium' && status.push(value)))
ctx.use(cesium, { ...cesium.defaults, key: '', server: url, wire, ice: '' }) // beside the server: no relay to ask
const feature = ctx.use(talk, talk.defaults)
await until(() => feature.state === 2, 10000) // the server serves calls

const activity = () => messages.filter((message) => message.op === 'activity')
shell.send({ op: 'key', key: 'fn+t' })
const [mic, speaker] = [await opened('mic'), await opened('speaker')]
const selection = await opened('selection')
if (selected) shell.sendChunk(selection, { at: 0, data: selected })
else shell.send({ op: 'close', stream: selection }) // nothing is selected
await until(() => activity().some((message) => message.state !== 'connecting'), 20000)

// The microphone as the shell gives it: 20 ms of quiet every 20 ms.
const began = performance.now()
for (let sent = 0; activity().at(-1)!.state === 'live' && sent < Number(seconds) * 50; sent++) {
  shell.sendChunk(mic, { at: sent * 0.02, data: new Uint8Array(960) })
  await new Promise((resolve) => setTimeout(resolve, began + (sent + 1) * 20 - performance.now()))
}
shell.send({ op: 'key', key: 'fn+t' })
await until(() => activity().at(-1)!.state === 'ended', 10000)

const voice = chunks.filter((chunk) => chunk.stream === speaker)
console.log(
  JSON.stringify({
    states: activity().map((message) => message.state),
    reason: activity().at(-1)!.reason,
    label: activity().find((message) => message.state === 'live')?.label,
    status: status.at(-1),
    heard_ms: voice.reduce((bytes, chunk) => bytes + chunk.data.byteLength, 0) / 48,
    in_order: voice.every((chunk, i) => i === 0 || chunk.at >= voice[i - 1].at),
    screen_opened: messages.some((message) => message.op === 'open' && message.port === 'screen'),
  }),
)
// A kernel goes on after a call; this one does not, and leaves the hang-up the moment it needs to be carried.
await new Promise((resolve) => setTimeout(resolve, 600))
process.exit(0)
