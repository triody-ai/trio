// What runs: the plugins `config.json` names, loaded, watched, and loaded again when their file changes.
//
// A row of the config is a plugin and what it is told: `{ id, use, config, disabled }`.  `use` is the name of
// one that ships with the app (magic/kernel/plugins) or a path to a file.  A file found in the plugins folder
// that no row names is listed, off: code that can hear the microphone runs when its owner turns it on, and
// not because a file appeared.

import type { Context, Fiber } from 'cordis'
import { watch, type FSWatcher } from 'node:fs'
import { mkdir, readdir, readFile, rename, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { basename, isAbsolute, join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

export interface Entry {
  id: string
  use: string
  config?: Record<string, unknown>
  disabled?: boolean
}

/** What the shell gives every plugin: asked for like a capability, and not one a model provides. */
const BODY = new Set(['magic', 'shell', 'mic', 'screen', 'selection', 'speaker', 'island'])

/** A plugin as the app's window shows it. */
export interface Row {
  id: string
  name: string
  /** What it is called where it is shown, when that is not its name with a capital. */
  title?: string
  description: string
  /** An SF Symbol's name, if it has one. */
  icon?: string
  builtin: boolean
  /** A model is a plugin that provides capabilities; a feature is one that needs some; the rest are neither. */
  kind: 'model' | 'feature' | 'other'
  /** The capabilities it provides when it is on. */
  provides: string[]
  /** The capabilities it needs, and for each the model it has it from (or none), and the models that could
   *  give it. */
  needs: { capability: string; from?: string; could: string[] }[]
  /** 'on', 'off', 'waiting' for a service nobody provides yet, or 'failed'. */
  state: 'on' | 'off' | 'waiting' | 'failed'
  waiting: string[]
  error?: string
  /** What it is told, its own defaults filled in.  No secret is in it. */
  config: Record<string, unknown>
  /** The fields of its config in the order it declares them: JSON's objects keep none on the way to Settings. */
  fields: string[]
  /** The fields of its config that are secrets, and of each the last four characters of what is kept, or
   *  nothing when nothing is: enough to tell which key it is, and no use to anyone else. */
  secrets: Record<string, string>
  /** Whose secrets they are: a secret is kept as `account.field`, so the models of one company, which share
   *  a key, are given it once.  A plugin that names no account has its own. */
  account: string
  /** Whose model it is, as that company is called: the models of one provider are shown together. */
  provider: string
  /** The fields of its config that are one of a few values, and the values. */
  choices: Record<string, string[]>
  /** What a field is called where it is shown, when that is not its name with a capital. */
  labels: Record<string, string>
  /** The fields few will ever change: shown after the others, folded away. */
  advanced: string[]
}

interface Loaded {
  entry: Entry
  file: string
  builtin: boolean
  module?: Record<string, any>
  fiber?: Fiber
  error?: string
  watcher?: FSWatcher
}

/** What a first run has on.  Whatever else ships beside these is listed, off (`start`). */
const DEFAULT: Entry[] = [
  { id: 'cesium', use: 'cesium', config: { server: 'http://127.0.0.1:8000' } },
  { id: 'talk', use: 'talk' },
  { id: 'usage', use: 'usage' },
]

const ACTIVE = 2
const FAILED = 3

export class Loader {
  /** Called when a row changed: Settings is told. */
  onchange: () => void = () => {}
  secrets: Record<string, string> = {}
  private readonly ctx: Context
  private readonly home: string
  private readonly builtin: string
  private loaded = new Map<string, Loaded>()
  private found: Entry[] = [] // files in the plugins folder that no row names
  private version = 0
  private folder?: FSWatcher
  private busy: Promise<unknown> = Promise.resolve()

  constructor(ctx: Context, home: string, builtin: string) {
    this.ctx = ctx
    this.home = home
    this.builtin = builtin
    ctx.on('internal/status', () => this.onchange())
  }

  /** One change at a time, in the order they were asked for.  Changes come from a window whose switches can be
   *  thrown faster than a plugin starts, and each of them writes the config: two at once would write over each
   *  other, and start what the other was stopping. */
  private one<T>(change: () => Promise<T>): Promise<T> {
    const done = this.busy.then(change, change)
    this.busy = done.catch(() => {})
    return done
  }

  private get path(): string {
    return join(this.home, 'config.json')
  }

  private get plugins(): string {
    return join(this.home, 'plugins')
  }

  async start(): Promise<void> {
    await mkdir(this.plugins, { recursive: true })
    let entries: Entry[]
    try {
      entries = JSON.parse(await readFile(this.path, 'utf8')).plugins
    } catch {
      entries = structuredClone(DEFAULT) // its own: a row is changed where it stands
      await this.save(entries)
    }
    // A plugin that ships with the app and that the config has never heard of (the app was updated, or it is a
    // model nobody has connected yet) becomes a row, off.
    const known = new Set(entries.map((entry) => entry.use))
    const shipped = (await readdir(this.builtin)).filter((file) => file.endsWith('.ts')).map((file) => file.slice(0, -3))
    const fresh = shipped.filter((use) => !known.has(use)).map((use): Entry => ({ id: use, use, disabled: true }))
    if (fresh.length) await this.save((entries = [...entries, ...fresh]))
    for (const entry of entries) await this.load(entry)
    await this.look()
    this.folder = watch(this.plugins, () => void this.look())
  }

  async stop(): Promise<void> {
    this.folder?.close()
    for (const loaded of this.loaded.values()) await this.unload(loaded)
  }

  /** The config's file, written whole and moved into place: a reader never finds half of one. */
  private async save(entries = [...this.loaded.values()].map((loaded) => loaded.entry)): Promise<void> {
    await mkdir(this.home, { recursive: true })
    await writeFile(this.path + '.tmp', JSON.stringify({ plugins: entries }, null, 2) + '\n')
    await rename(this.path + '.tmp', this.path)
  }

  private locate(use: string): { file: string; builtin: boolean } {
    if (use.startsWith('~/')) return { file: join(homedir(), use.slice(2)), builtin: false }
    if (isAbsolute(use)) return { file: use, builtin: false }
    if (use.includes('/') || use.includes('.')) return { file: resolve(this.plugins, use), builtin: false }
    return { file: join(this.builtin, use + '.ts'), builtin: true }
  }

  private async load(entry: Entry): Promise<void> {
    const loaded: Loaded = { entry, ...this.locate(entry.use) }
    this.loaded.set(entry.id, loaded)
    await this.run(loaded)
    // A file saved is a file loaded again: by its owner in an editor, or by whoever wrote it for them.
    let timer: NodeJS.Timeout | undefined
    try {
      loaded.watcher = watch(loaded.file, () => {
        clearTimeout(timer)
        timer = setTimeout(() => void this.run(loaded), 100)
      })
    } catch {
      // no file: `run` has said so
    }
  }

  /** Bring a row to what its entry says: its file read again, the plugin stopped, and started if it is on. */
  private async run(loaded: Loaded): Promise<void> {
    await loaded.fiber?.dispose()
    loaded.fiber = loaded.error = undefined
    try {
      loaded.module = await import(pathToFileURL(loaded.file).href + '?v=' + ++this.version)
    } catch (error) {
      loaded.error = String((error as Error).message ?? error)
    }
    const module = loaded.module
    if (module && !loaded.error && !loaded.entry.disabled) {
      const plugin = typeof module.apply === 'function' ? module : module.default
      if (typeof plugin?.apply !== 'function' && typeof plugin !== 'function') {
        loaded.error = 'a plugin exports apply(ctx, config)'
      } else {
        const component = {
          name: plugin.name ?? loaded.entry.id,
          inject: plugin.inject,
          apply: typeof plugin === 'function' ? plugin : plugin.apply,
        }
        loaded.fiber = this.ctx.use(component, this.config(loaded, true))
      }
    }
    this.onchange()
  }

  private async unload(loaded: Loaded): Promise<void> {
    loaded.watcher?.close()
    await loaded.fiber?.dispose()
    loaded.fiber = undefined
  }

  /** What a plugin is told: its defaults, then its row's config, then (for the plugin, not for Settings) its
   *  secrets, which are kept by the shell and never written here. */
  private config(loaded: Loaded, secret: boolean): Record<string, unknown> {
    const config = { ...loaded.module?.defaults, ...loaded.entry.config }
    for (const field of (loaded.module?.secrets as string[] | undefined) ?? []) {
      delete config[field]
      if (secret) config[field] = this.kept(loaded, field)
    }
    return config
  }

  /** A secret of a plugin's: the one kept for its account, or one kept under its own name before it had an
   *  account to share.  A key that was saved once goes on working. */
  private kept(loaded: Loaded, field: string): string {
    return this.secrets[`${this.account(loaded)}.${field}`] ?? this.secrets[`${loaded.entry.id}.${field}`] ?? ''
  }

  private account(loaded: Loaded): string {
    return (loaded.module?.account as string | undefined) ?? loaded.entry.id
  }

  /** The plugins folder: a file no row names is listed, off. */
  private async look(): Promise<void> {
    const used = new Set([...this.loaded.values()].map((loaded) => loaded.file))
    const files = (await readdir(this.plugins).catch(() => [])).filter((file) => /\.(ts|js|mjs)$/.test(file))
    this.found = files
      .filter((file) => !used.has(join(this.plugins, file)))
      .map((file) => ({ id: basename(file).replace(/\.\w+$/, ''), use: file, disabled: true }))
    this.onchange()
  }

  rows(): Row[] {
    const all = [...this.loaded.values()]
    const provides = (loaded: Loaded): string[] => (loaded.module?.provides as string[] | undefined) ?? []
    const rows = all.map((loaded): Row => {
      const { entry, fiber, module } = loaded
      const inject: unknown = module?.inject
      const asked = (Array.isArray(inject) ? inject : Object.keys((inject as object) ?? {})) as string[]
      const needs = asked
        .filter((name) => !BODY.has(name))
        .map((capability) => {
          const could = all.filter((other) => provides(other).includes(capability))
          return {
            capability,
            from: could.find((other) => !other.entry.disabled)?.entry.id,
            could: could.map((other) => other.entry.id),
          }
        })
      const waiting = fiber && fiber.state !== ACTIVE ? this.missing(module?.inject) : []
      const failed = loaded.error !== undefined || fiber?.state === FAILED
      return {
        id: entry.id,
        name: module?.name ?? entry.id,
        title: module?.title,
        description: module?.description ?? '',
        icon: module?.icon,
        builtin: loaded.builtin,
        kind: provides(loaded).length ? 'model' : needs.length ? 'feature' : 'other',
        provides: provides(loaded),
        needs,
        state: failed ? 'failed' : entry.disabled ? 'off' : fiber?.state === ACTIVE ? 'on' : 'waiting',
        waiting,
        error: loaded.error ?? (fiber?.state === FAILED ? String((fiber as any)._error?.message ?? 'it failed') : undefined),
        config: this.config(loaded, false),
        fields: Object.keys(this.config(loaded, false)),
        choices: module?.choices ?? {},
        labels: module?.labels ?? {},
        advanced: module?.advanced ?? [],
        account: this.account(loaded),
        provider: module?.provider ?? module?.title ?? module?.name ?? entry.id,
        secrets: Object.fromEntries(
          ((module?.secrets as string[] | undefined) ?? []).map((field) => [
            field,
            this.kept(loaded, field).slice(-4),
          ]),
        ),
      }
    })
    const found = this.found.map(
      (entry): Row => ({
        id: entry.id,
        name: entry.id,
        description: join(this.plugins, entry.use),
        builtin: false,
        kind: 'other',
        provides: [],
        needs: [],
        state: 'off',
        waiting: [],
        config: {},
        fields: [],
        account: entry.id,
        provider: entry.id,
        secrets: {},
        choices: {},
        labels: {},
        advanced: [],
      }),
    )
    return [...rows, ...found]
  }

  private missing(inject: unknown): string[] {
    const names = Array.isArray(inject) ? inject : Object.keys((inject as object) ?? {})
    return names.filter((name) => this.ctx.get(name) === undefined)
  }

  /** What a plugin is told was changed. */
  configure(id: string, config: Record<string, unknown>): Promise<void> {
    return this.one(async () => {
      const loaded = this.loaded.get(id)
      if (!loaded) return
      loaded.entry.config = { ...loaded.entry.config, ...config }
      await this.save()
      await this.run(loaded)
    })
  }

  /** A plugin was turned on or off.  One found in the folder becomes a row when it is first turned on. */
  enable(id: string, on: boolean): Promise<void> {
    return this.one(async () => {
      const loaded = this.loaded.get(id)
      if (!loaded) {
        const entry = this.found.find((entry) => entry.id === id)
        if (!entry || !on) return
        await this.load({ id: entry.id, use: entry.use })
        await this.save()
        return this.look()
      }
      loaded.entry.disabled = on ? undefined : true
      await this.save()
      await this.run(loaded)
      if (on) await this.supply(loaded)
      else await this.rest()
    })
  }

  /** The capabilities a plugin needs: what it asks for, less what the shell gives everyone. */
  private needs(loaded: Loaded): string[] {
    const inject: unknown = loaded.module?.inject
    return ((Array.isArray(inject) ? inject : Object.keys((inject as object) ?? {})) as string[]).filter((name) => !BODY.has(name))
  }

  /** A model runs for as long as some feature that is on has an ability from it.  One that none has any more
   *  is turned off: nobody turns a model on or off by hand, and one left running would go on asking after its
   *  server for nothing. */
  private async rest(): Promise<void> {
    const all = [...this.loaded.values()]
    const needed = new Set(all.filter((loaded) => !loaded.entry.disabled).flatMap((loaded) => this.needs(loaded)))
    for (const loaded of all) {
      const provides = (loaded.module?.provides as string[] | undefined) ?? []
      if (loaded.entry.disabled || !provides.length || provides.some((capability) => needed.has(capability))) continue
      loaded.entry.disabled = true
      await this.run(loaded)
    }
    await this.save()
  }

  /** A feature turned on is given what it needs: for each ability nobody provides yet, a model that could is
   *  turned on with it, one whose key is already kept before one that would have to be asked for. */
  private async supply(feature: Loaded): Promise<void> {
    for (const capability of this.needs(feature)) {
      const could = [...this.loaded.values()].filter((other) => ((other.module?.provides as string[] | undefined) ?? []).includes(capability))
      if (!could.length || could.some((other) => !other.entry.disabled)) continue
      const keyed = (other: Loaded) => ((other.module?.secrets as string[] | undefined) ?? []).every((field) => this.kept(other, field))
      await this.give(capability, (could.find(keyed) ?? could[0]).entry.id)
    }
  }

  /** A capability is to be had from this model: it is turned on, and the others that provide it off, since
   *  a capability has one provider at a time. */
  choose(capability: string, id: string): Promise<void> {
    return this.one(() => this.give(capability, id))
  }

  private async give(capability: string, id: string): Promise<void> {
    for (const loaded of this.loaded.values()) {
      if (!((loaded.module?.provides as string[] | undefined) ?? []).includes(capability)) continue
      const off = loaded.entry.id !== id
      if (!!loaded.entry.disabled === off) continue
      loaded.entry.disabled = off ? true : undefined
      await this.run(loaded)
    }
    await this.save()
  }

  /** The shell holds a secret that changed: the plugins it is for are told again. */
  secret(name: string, value: string): Promise<void> {
    return this.one(async () => {
      this.secrets[name] = value
      const account = name.slice(0, name.lastIndexOf('.'))
      for (const loaded of this.loaded.values()) if (this.account(loaded) === account) await this.run(loaded)
    })
  }
}
