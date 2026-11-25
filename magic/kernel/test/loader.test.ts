// The loader, on a home of its own: what config.json names runs, a file saved runs again, and a file that
// only appeared does not run until it is turned on.

import assert from 'node:assert/strict'
import { mkdtemp, readFile, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { Loader } from '../src/loader.ts'
import { shelled, until } from './support.ts'

const builtin = fileURLToPath(new URL('../plugins', import.meta.url))
const plugin = (says: string) => `
export const name = 'hello'
export const defaults = { greeting: 'hi' }
export const secrets = ['key']
export function apply(ctx, config) { ctx.emit('magic/status', 'hello', '${says} ' + config.greeting + ' ' + config.key) }
`

async function home() {
  const dir = await mkdtemp(join(tmpdir(), 'magic-'))
  process.env.MAGIC_HOME = dir
  const { ctx } = await shelled()
  const said: unknown[] = []
  ctx.on('magic/status', (source, value) => void (source === 'hello' && said.push(value)))
  const loader = new Loader(ctx, dir, builtin)
  const row = (id: string) => loader.rows().find((row) => row.id === id)
  return { dir, ctx, loader, said, row }
}

test('a first run writes the config it runs: a server, the feature, the usage', async () => {
  const { dir, loader, row } = await home()
  await loader.start()
  const config = JSON.parse(await readFile(join(dir, 'config.json'), 'utf8'))
  // What a first run has on, and after it whatever else ships with the app, off: a model nobody has connected.
  assert.deepEqual(config.plugins.filter((entry: any) => !entry.disabled).map((entry: any) => entry.id), ['cesium', 'talk', 'usage'])
  const off = config.plugins.filter((entry: any) => entry.disabled).map((entry: any) => entry.id)
  assert.deepEqual(off.sort(), ['cascade', 'elevenlabs', 'flash', 'moss', 'moss-asr', 'moss-tts', 'moss-vl', 'screen-talk', 'scribe'])
  assert.equal(row('cesium')!.state, 'on')
  assert.deepEqual(row('cesium')!.fields, ['server', 'voice', 'instructions', 'wire', 'ice'])
  assert.equal(row('cesium')!.config.server, 'http://127.0.0.1:8000')
  assert.deepEqual(row('cesium')!.choices, { wire: ['auto', 'websocket', 'webrtc'] })
  assert.deepEqual(row('cesium')!.secrets, { key: '' })
  // Nobody serves calls here, so the feature waits, and says for what.
  assert.equal(row('talk')!.state, 'waiting')
  assert.deepEqual(row('talk')!.waiting, ['realtime'])
  // A model is what provides, a feature is what needs, and a feature says which model it has each need from.
  assert.deepEqual([row('cesium')!.kind, row('talk')!.kind, row('usage')!.kind], ['model', 'feature', 'other'])
  assert.deepEqual(row('cesium')!.provides, ['realtime'])
  assert.deepEqual(row('talk')!.needs, [{ capability: 'realtime', from: 'cesium', could: ['cesium', 'elevenlabs', 'moss'] }])

  // A capability has one provider: the model chosen for it is turned on, and the one that had it, off.
  await loader.choose('realtime', 'moss')
  assert.deepEqual([row('cesium')!.state, row('moss')!.state], ['off', 'on'])
  assert.equal(row('talk')!.needs[0].from, 'moss')
  const saved = JSON.parse(await readFile(join(dir, 'config.json'), 'utf8')).plugins
  assert.deepEqual(saved.filter((entry: any) => !entry.disabled).map((entry: any) => entry.id), ['talk', 'usage', 'moss'])

  // A feature turned on is given what it needs: an ability nobody gives yet gets a model that could, one that
  // needs nothing but a key already kept before any other.  MOSS-Live talks already; now it is what sees too.
  loader.secrets['mosi.key'] = 'sk-moss'
  await loader.enable('screen-talk', true)
  assert.deepEqual(row('screen-talk')!.needs, [{ capability: 'live', from: 'moss', could: ['cascade', 'moss'] }])
  assert.deepEqual([row('moss')!.provider, row('moss-vl')!.provider, row('cesium')!.provider], ['MOSI', 'MOSI', 'Cesium'])

  // A model with two abilities is chosen for each by itself: talking can go to another model, and the one
  // that sees goes on seeing, told that seeing is all it is for now.
  await loader.choose('realtime', 'cesium')
  assert.deepEqual([row('talk')!.needs[0].from, row('screen-talk')!.needs[0].from], ['cesium', 'moss'])
  assert.deepEqual([row('cesium')!.state, row('moss')!.state], ['on', 'on'])
  const serves = async () => JSON.parse(await readFile(join(dir, 'config.json'), 'utf8')).plugins.find((entry: any) => entry.id === 'moss').serves
  assert.deepEqual(await serves(), ['live'])
  await loader.choose('realtime', 'moss')
  assert.equal(await serves(), undefined) // both again, which is all it has
  assert.equal(row('cesium')!.state, 'off')

  // A model may be a row of others.  Chosen, it is given what it needs in its turn; let go of, so are they.
  await loader.choose('live', 'cascade')
  assert.deepEqual(row('cascade')!.needs.map((need) => [need.capability, need.from]), [['transcribe', 'moss-asr'], ['vision', 'moss-vl'], ['speak', 'moss-tts']])
  assert.deepEqual([row('screen-talk')!.needs[0].from, row('talk')!.needs[0].from], ['cascade', 'moss'])
  await loader.choose('live', 'moss')
  assert.deepEqual(['cascade', 'moss-asr', 'moss-vl', 'moss-tts'].map((id) => row(id)!.state), ['off', 'off', 'off', 'off'])

  // Nobody turns a model on or off by hand.  What no feature has from it any more, it stops giving.
  await loader.enable('screen-talk', false)
  assert.deepEqual(await serves(), ['realtime'])
  assert.equal(row('moss')!.state, 'on') // talk still has its voice from it
  await loader.stop()
})

test('a file that appears is listed off, runs when turned on, and again when saved', async () => {
  const { dir, loader, said, row } = await home()
  await loader.start()
  const file = join(dir, 'plugins', 'hello.ts')
  await writeFile(file, plugin('one'))
  await until(() => row('hello'))
  assert.equal(row('hello')!.state, 'off')
  assert.deepEqual(said, []) // it appeared; it did not run

  await loader.enable('hello', true)
  await until(() => said.length === 1)
  assert.equal(said[0], 'one hi ')
  assert.equal(row('hello')!.state, 'on')

  await writeFile(file, plugin('two')) // saved again: by its owner, or by whoever wrote it for them
  await until(() => said.at(-1) === 'two hi ')

  await loader.configure('hello', { greeting: 'hey' })
  assert.equal(said.at(-1), 'two hey ')
  await loader.secret('hello.key', 'sk-1')
  assert.equal(said.at(-1), 'two hey sk-1')
  assert.deepEqual(row('hello')!.secrets, { key: 'sk-1' }) // its last four, which here is all of it
  assert.ok(!(await readFile(join(dir, 'config.json'), 'utf8')).includes('sk-1')) // a secret is never written here

  // The models of one company share a key: a plugin that names an account has the secrets kept under it.
  await writeFile(join(dir, 'plugins', 'twin.ts'), plugin('twin').replace("name = 'hello'", "name = 'twin'\nexport const account = 'hello'"))
  await until(() => row('twin'))
  await loader.enable('twin', true)
  await until(() => row('twin')!.state === 'on')
  assert.deepEqual([row('twin')!.account, row('twin')!.secrets], ['hello', { key: 'sk-1' }]) // given the key it was never told
  // And a key kept under a plugin's own name, from before it had an account to share, goes on working.
  loader.secrets['twin.key'] = 'sk-old'
  delete loader.secrets['hello.key']
  assert.deepEqual(row('twin')!.secrets, { key: '-old' })
  loader.secrets['hello.key'] = 'sk-1'

  await loader.enable('hello', false)
  assert.equal(row('hello')!.state, 'off')
  const count = said.length
  await loader.enable('hello', true)
  assert.equal(said.length, count + 1)
  await loader.stop()
})

test('a file that cannot be read as a plugin says so, and what ran before it goes on', async () => {
  const { dir, loader, row } = await home()
  await loader.start()
  const file = join(dir, 'plugins', 'broken.ts')
  await writeFile(file, 'export const name = "broken"\nexport function apply( {')
  await until(() => row('broken'))
  await loader.enable('broken', true)
  assert.equal(row('broken')!.state, 'failed')
  assert.ok(row('broken')!.error)
  assert.equal(row('cesium')!.state, 'on')

  await writeFile(file, 'export function apply(ctx) { throw new Error("it threw") }')
  await until(() => row('broken')!.error?.includes('it threw'))
  assert.equal(row('broken')!.state, 'failed')
  await loader.stop()
})

test('changes asked for all at once are made one at a time, and all of them are made', async () => {
  const { dir, loader, row } = await home()
  await loader.start()
  // As a window throws them: models pointed elsewhere, a key, a feature turned on and its model chosen, in one breath.
  await Promise.all([
    loader.configure('moss-asr', { server: 'http://a' }),
    loader.configure('moss-vl', { server: 'http://b' }),
    loader.configure('moss-tts', { server: 'http://c' }),
    loader.secret('mosi.key', 'sk-moss'),
    loader.enable('screen-talk', true),
    loader.choose('live', 'cascade'),
  ])
  const saved = JSON.parse(await readFile(join(dir, 'config.json'), 'utf8')).plugins
  const of = (id: string) => saved.find((entry: any) => entry.id === id)
  assert.deepEqual(['moss-asr', 'moss-vl', 'moss-tts'].map((id) => of(id).config.server), ['http://a', 'http://b', 'http://c'])
  assert.deepEqual(['moss-asr', 'moss-vl', 'moss-tts', 'cascade', 'screen-talk'].map((id) => !of(id).disabled), [true, true, true, true, true])
  assert.deepEqual(row('cascade')!.needs.map((need) => need.from), ['moss-asr', 'moss-vl', 'moss-tts'])
  assert.equal(of('moss').disabled, true) // chosen when the feature came on, and let go of when another was
  await loader.stop()
})
