// Talk to the Mac: press a key and a call opens; press it again, or Escape, and it ends.
//
// The model hears the microphone, is told what is selected, and answers aloud.  It is not shown the screen:
// talking is talking, and what looks at the screen is another feature.  The island shows the call for as long
// as it lasts.

import type { Context } from 'cordis'
import type { Call } from '../src/types.ts'

export const name = 'talk'
export const description = 'Talk, and it answers aloud. Speak over it whenever you like'
export const inject = ['mic', 'selection', 'speaker', 'island', 'realtime']
export const icon = 'waveform'
export const defaults = { key: 'fn+t' }
export const choices = { key: ['fn+t', 'fn+s', 'fn+g', 'fn+j', 'fn+k', 'fn+l', 'right-option', 'right-command'] }

export function apply(ctx: Context, config: typeof defaults) {
  let call: Call | undefined

  ctx.on('hotkey/tap', (key) => {
    if (key === 'escape' || (key === config.key && call)) return call?.close()
    if (key !== config.key) return
    const mine = (call = ctx.realtime.call({ hear: [ctx.mic], about: ctx.selection, say: ctx.speaker }))
    ctx.island.show(mine)
    void mine.closed.then(() => call === mine && (call = undefined))
  })

  // Turned off, or its file saved again, in the middle of a call: the call ends with it.
  ctx.effect(() => () => call?.close())
}
