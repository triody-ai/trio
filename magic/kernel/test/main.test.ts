// The kernel as the shell starts it: a process, spoken to over its stdin and stdout.

import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdtemp } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { Wire, type Message } from '../src/wire.ts'
import { server, until } from './support.ts'

test('started by a shell, it says it is ready, runs its plugins, and carries a call', async () => {
  const fake = await server()
  const home = await mkdtemp(join(tmpdir(), 'magic-'))
  const kernel = spawn(process.execPath, [fileURLToPath(new URL('../src/main.ts', import.meta.url))], {
    env: { ...process.env, MAGIC_HOME: home },
    stdio: ['pipe', 'pipe', 'inherit'],
  })
  const shell = new Wire(kernel.stdout, kernel.stdin)
  const messages: Message[] = []
  shell.onmessage = (message) => messages.push(message)
  const state = () => messages.findLast((message) => message.op === 'state') as any
  const row = (id: string) => state()?.plugins.find((row: any) => row.id === id)

  await until(() => messages.some((message) => message.op === 'ready'), 10000)
  shell.send({ op: 'hello', now: 50, secrets: {} })
  // No server at the default address: the provider says so, and the feature waits.
  await until(() => state()?.status.cesium?.state === 'unreachable' && row('talk')?.state === 'waiting')
  // A tap now is answered: the island is told what is missing.
  shell.send({ op: 'key', key: 'fn+t' })
  const missing = await until(() => messages.find((message) => message.op === 'activity'))
  assert.deepEqual([missing.state, missing.reason], ['ended', 'No cesium server at 127.0.0.1:8000'])
  messages.length = 0

  shell.send({ op: 'configure', id: 'cesium', config: { server: fake.url } })
  await until(() => row('talk')?.state === 'on', 8000)
  assert.equal(state().status.cesium.says, 'Ready · tiny · 0 of 4 calls')

  shell.send({ op: 'key', key: 'fn+t' })
  const live = await until(() => messages.find((message) => message.op === 'activity' && message.state === 'live'))
  assert.equal(live.label, `tiny · ${fake.url.slice(7)}`)
  shell.send({ op: 'key', key: 'escape' })
  await until(() => messages.findLast((message) => message.op === 'activity')?.state === 'ended')
  await until(() => state().status.usage?.total.realtime?.uses === 1)

  kernel.stdin.end() // the shell is gone
  const code = await new Promise((resolve) => kernel.on('exit', resolve))
  assert.equal(code, 0)
  await fake.close()
})
