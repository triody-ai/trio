// The tests' MOSS-Live, by itself: `node test/serve-moss.ts [port]` prints where it listens, and then, a line
// a call, what it was sent.  `cesium-magic --calltest <that> screen-talk` shows it the Mac's own screen, and
// nothing of the screen leaves the Mac.  Its key is sk-moss.

import { mossLive } from './support.ts'

const { fake } = await mossLive('sk-moss', Number(process.argv[2] ?? 0))
fake.answers = true
console.log(fake.url)

let told = 0
setInterval(() => {
  const ended = fake.sockets.filter((ws) => ws.readyState === ws.CLOSED).length
  if (ended <= told) return
  told = ended
  const frames = fake.heard.filter((frame) => frame[0] === 0x06)
  const sound = fake.heard.filter((frame) => frame[0] !== 0x06)
  const at = frames.map((frame) => Number(frame.readBigUInt64LE(1)))
  console.log(
    [
      `asked: ${fake.said.map((event) => event.action).join(' ')}`,
      `screen: ${frames.length} frames, ${frames.reduce((bytes, frame) => bytes + frame.byteLength, 0)} bytes`,
      `stand alone: ${frames.map((frame) => frame[9]).join('')}`,
      `first unit of the first: ${frames[0] ? frames[0][14] & 0x1f : 'none'} (7 is a parameter set)`,
      `taken at (s): ${at.map((samples) => (samples / 16000).toFixed(1)).join(' ')}`,
      `sound: ${sound.length} frames, ${sound.every((frame) => frame[0] === 0x00 && frame.byteLength === 641) ? 'each tagged, 20 ms' : 'NOT as tagged 20 ms frames'}`,
    ].join('\n'),
  )
  fake.heard.length = fake.said.length = 0
}, 200)
