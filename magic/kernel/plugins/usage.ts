// What was used: every use of a capability, counted by day, kept in usage.json and shown in Settings.

import type { Context } from 'cordis'
import { readFile, rename, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

export const name = 'usage'
export const description = 'Counts what each capability was used for, by day'
export const icon = 'chart.bar'

interface Count {
  uses: number
  seconds: number
}

export async function apply(ctx: Context) {
  const path = join(process.env.MAGIC_HOME!, 'usage.json')
  /** day → capability → count; a day is the Mac's own date. */
  let days: Record<string, Record<string, Count>> = {}
  try {
    days = JSON.parse(await readFile(path, 'utf8'))
  } catch {
    // none yet
  }
  const today = () => new Date().toLocaleDateString('sv')
  const tell = () => {
    const total: Record<string, Count> = {}
    for (const day of Object.values(days)) {
      for (const [capability, count] of Object.entries(day)) {
        const sum = (total[capability] ??= { uses: 0, seconds: 0 })
        sum.uses += count.uses
        sum.seconds += count.seconds
      }
    }
    const line = (count?: Count) => {
      const minutes = Math.round((count?.seconds ?? 0) / 60)
      return `${count?.uses ?? 0} calls, ${minutes} min`
    }
    const says = `Today ${line(days[today()]?.realtime)} · all time ${line(total.realtime)}`
    const now = days[today()]?.realtime
    const brief = `${now?.uses ?? 0} calls · ${Math.round((now?.seconds ?? 0) / 60)} min today`
    ctx.emit('magic/status', name, { says, brief, today: days[today()] ?? {}, total })
  }

  ctx.on('magic/usage', async (usage) => {
    const count = ((days[today()] ??= {})[usage.capability] ??= { uses: 0, seconds: 0 })
    count.uses += 1
    count.seconds += usage.seconds
    tell()
    await writeFile(path + '.tmp', JSON.stringify(days, null, 2) + '\n')
    await rename(path + '.tmp', path)
  })
  tell()
}
