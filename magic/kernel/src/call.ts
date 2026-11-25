// A call: streams given to a model and a stream taken from it, for as long as both sides stay.
//
// It is what the `realtime` capability hands back, and `live`, whoever provides it: a full-duplex model, or a recogniser,
// a language model and a voice in a row.  A feature opens one and shows it; a provider carries it.

import { Stream, type Kind } from './stream.ts'
import { now } from './clock.ts'

/** Anything that gives a stream when asked: a part of the Mac's body, or a stream already open.  A part that
 *  can be had in more than one form (a screen: pictures, or video) gives the one asked for, if it has it. */
export interface Port {
  open(as?: Kind): Stream
}

export interface Ports {
  /** What the model is given as it happens: a microphone, a screen. */
  hear: Port[]
  /** What the call is about, said once before it begins and again when it changes: a selection. */
  about?: Port
  /** Where the model's voice goes. */
  say: Port
}

export type CallState = 'connecting' | 'live' | 'ended'

/** Seconds an answer is taken to be on its way before it is taken not to be coming. */
const LONGEST = 15

export class Call {
  state: CallState = 'connecting'
  /** Why it ended, when nobody hung up: the server refused it, could not be reached, went away. */
  reason?: string
  /** Who is on the other side, in a line, for whoever shows the call.  Its provider says. */
  label?: string
  readonly hear: Stream[]
  readonly about?: Stream
  readonly say: Stream
  /** When the other side picked up, on the app's clock. */
  since?: number
  /** Whether the other side has heard something out and has not yet begun to answer it: the quiet between
   *  a question and its answer is then its thinking, and not nothing. */
  thinking = false
  private waited?: NodeJS.Timeout
  /** Settles when the call has ended. */
  readonly closed: Promise<void>
  private settle!: () => void
  private watchers = new Set<(call: Call) => void>()

  /** `sees` is the form whoever carries the call takes what is seen in: pictures, unless it says video. */
  constructor(ports: Ports, sees: Kind = 'image') {
    this.closed = new Promise((resolve) => (this.settle = resolve))
    this.hear = ports.hear.map((port) => port.open(sees))
    this.about = ports.about?.open()
    this.say = ports.say.open()
    // A stream that closes under the call (a screen it may not see) changes what the call is, and is shown.
    for (const stream of this.hear) stream.subscribe({ close: () => this.state !== 'ended' && this.notify() })
    this.say.subscribe({ chunk: () => this.think(false) }) // the answer has begun
  }

  /** The other side has heard something out and owes an answer (or, with `false`, does not after all).  A
   *  provider says so when it knows; it is over by itself when the answer begins, and when none has for a while. */
  think(on = true): void {
    if (this.state !== 'live' || this.thinking === on) return
    this.thinking = on
    clearTimeout(this.waited)
    if (on) this.waited = setTimeout(() => this.think(false), LONGEST * 1000).unref()
    this.notify()
  }

  /** The other side picked up.  A provider says so. */
  live(): void {
    if (this.state !== 'connecting') return
    this.state = 'live'
    this.since = now()
    this.notify()
  }

  /** It is over: the other side hung up, or never came.  A provider says so, and why.  What was said and is
   *  still to be heard is heard out. */
  end(reason?: string): void {
    if (this.state === 'ended') return
    this.state = 'ended'
    this.thinking = false
    clearTimeout(this.waited)
    this.reason = reason
    for (const stream of this.hear) stream.close()
    this.about?.close()
    this.say.close()
    this.notify()
    this.settle()
  }

  /** Hang up, now: what was said and not yet heard is cut. */
  close(): void {
    if (this.state === 'ended') return
    this.say.truncate(now())
    this.end()
  }

  /** Be told whenever the call changes.  Returns how to stop. */
  watch(watcher: (call: Call) => void): () => void {
    this.watchers.add(watcher)
    return () => void this.watchers.delete(watcher)
  }

  private notify(): void {
    for (const watcher of [...this.watchers]) watcher(this)
  }
}
