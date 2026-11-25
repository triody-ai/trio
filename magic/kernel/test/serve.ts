// The tests' server, by itself: a stand-in for `cesium serve` that picks up and says back what it hears.
// `node test/serve.ts [port] [delay]` prints where it listens; `cesium-magic --selftest <that>` calls it.  With
// a delay in milliseconds it says things back that much later, which is how a person hears that it does.

import { server } from './support.ts'

const fake = await server(Number(process.argv[2] ?? 0))
fake.delay = Number(process.argv[3] ?? 0)
console.log(fake.url)
