// Screen & Talk: press a key and talk about what is on the screen; it looks at it with you, and answers aloud.
// Press it again, or Escape, to stop.
//
// It is a call to a model that sees as it hears (`live`): the microphone and the screen go to it together, and
// its voice comes back.  The island shows the call for as long as it lasts.

import type { Context } from 'cordis'
import type { Call } from '../src/types.ts'

export const name = 'screen-talk'
export const title = 'Screen & Talk'
export const description = 'Talk about what is on your screen: it looks at it with you, and answers aloud'
export const inject = ['mic', 'screen', 'speaker', 'island', 'live']
export const icon = 'eye'
export const defaults = { key: 'fn+s' }
export const choices = { key: ['fn+t', 'fn+s', 'fn+g', 'fn+j', 'fn+k', 'fn+l', 'right-option', 'right-command'] }

export function apply(ctx: Context, config: typeof defaults) {
  let call: Call | undefined

  ctx.on('hotkey/tap', (key) => {
    if (key === 'escape' || (key === config.key && call)) return call?.close()
    if (key !== config.key) return
    const mine = (call = ctx.live.call({ hear: [ctx.mic, ctx.screen], say: ctx.speaker }))
    // It cannot look without a screen to look at: one that may not be seen, or that the model will not take.
    mine.hear[1].subscribe({ close: (reason) => mine.end(reason ?? 'The screen closed') })
    ctx.island.show(mine)
    void mine.closed.then(() => call === mine && (call = undefined))
  })

  // Turned off, or its file saved again, in the middle of a call: the call ends with it.
  ctx.effect(() => () => call?.close())
}
