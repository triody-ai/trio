// The tests' MOSI, by itself: `node test/serve-mosi.ts [port]` prints where it listens;
// `cesium-magic --selftest <that> screen-talk` looks at a screen through it.  Its key is sk-moss.

import { mosi } from './support.ts'

console.log((await mosi(Number(process.argv[2] ?? 0))).fake.url)
