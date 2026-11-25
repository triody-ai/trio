// What a plugin finds on its context, and what it may hear and say there.  Types only: a plugin imports
// nothing of the kernel that runs, so one written outside this directory is written the same way.

import type { Call, Port, Ports } from './call.ts'
import type { Stream } from './stream.ts'

/** The kernel's own kit, for a plugin that makes streams and calls of its own. */
export interface Magic {
  Stream: typeof Stream
  Call: typeof Call
  /** Seconds on the app's clock. */
  now(): number
}

/** The capability a call is asked of.  Whoever provides it carries the call.  As `realtime` it hears and
 *  speaks; as `live` it sees as well, whatever it is shown as it hears. */
export interface Realtime {
  call(ports: Ports): Call
}

/** The capability that looks: frames of something as they come, questions about it as they are asked, and what
 *  it has to say, a piece at a time.  A line's end in what it says is the end of an answer. */
export interface Vision {
  watch(sees: { frames: Stream; asks: Stream }): Stream
}

/** The capability that hears words: sound in, and each thing that was said, whole, when it has been said.
 *  An empty element says that someone has begun to speak: what is being said aloud to them should stop. */
export interface Transcribe {
  listen(sound: Stream): Stream
}

/** The capability that says words: text in, a piece at a time, and its sound into wherever it is to be heard. */
export interface Speak {
  say(words: Stream, into: Stream): void
}

/** Something going on that the island shows for as long as it goes on: a call is one as it is. */
export interface Activity {
  state: string
  reason?: string
  label?: string
  /** An answer is owed and has not begun. */
  thinking?: boolean
  hear?: Stream[]
  say?: Stream
  watch(watcher: () => void): () => void
}

export interface Island {
  /** Show it until it ends.  Returns how to take it down sooner. */
  show(activity: Activity): () => void
}

/** One use of a capability, counted when it is over. */
export interface Usage {
  capability: string
  provider: string
  seconds: number
}

declare module 'cordis' {
  interface Context {
    magic: Magic
    // The body: what the shell gives.
    mic: Port
    screen: Port
    selection: Port
    speaker: Port
    island: Island
    shell: { send(message: { op: string; [key: string]: unknown }): void }
    // The capabilities: what a provider gives.
    realtime: Realtime
    live: Realtime
    vision: Vision
    transcribe: Transcribe
    speak: Speak
  }
  interface Events {
    /** A key was pressed: fn with a letter ('fn+t'), a key tapped by itself ('right-option'), or 'escape'. */
    'hotkey/tap'(key: string): void
    /** A plugin says how it is, under its own name: a provider its server, the usage its counts.  `ok` is
     *  whether what it is for can be had; `says` is the line shown beside it, and `brief` the few words of it
     *  there is room for on the island; `cannot` is why what it provides is not there, said when its key is
     *  tapped anyway. */
    'magic/status'(
      source: string,
      value: { ok?: boolean; says?: string; brief?: string; cannot?: string; [key: string]: unknown },
    ): void
    'magic/usage'(usage: Usage): void
    /** A message of the shell's that the body does not take itself. */
    'shell/message'(message: { op: string; [key: string]: unknown }): void
  }
}

export type { Call, Port, Ports, Stream }
