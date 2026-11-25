// Screen & Talk: press a key and talk about what is on the screen; it looks, and answers aloud.  Press it again,
// or Escape, to stop.
//
// Three abilities in a row, each from whichever model has it: what is said is put into words (`transcribe`),
// the words are asked of a model that is watching the screen (`vision`), and what it answers is said
// (`speak`).  Speak while it is answering, and it stops to listen.

import type { Context } from 'cordis'
import type { Call } from '../src/types.ts'

export const name = 'screen-talk'
export const title = 'Screen & Talk'
export const description = 'Talk about what is on your screen: it looks at it with you, and answers aloud'
export const inject = ['magic', 'mic', 'screen', 'speaker', 'island', 'transcribe', 'vision', 'speak']
export const icon = 'eye'
export const defaults = { key: 'fn+s' }
export const choices = { key: ['fn+t', 'fn+s', 'fn+g', 'fn+j', 'fn+k', 'fn+l', 'right-option', 'right-command'] }

export function apply(ctx: Context, config: typeof defaults) {
  let looking: Call | undefined

  ctx.on('hotkey/tap', (key) => {
    if (key === 'escape' || (key === config.key && looking)) return looking?.close()
    if (key !== config.key) return
    // What is going on is shown and ended as a call is: the microphone and the screen in, a voice out.
    const mine = (looking = new ctx.magic.Call({ hear: [ctx.mic, ctx.screen], say: ctx.speaker }))
    const [mic, screen] = mine.hear
    mine.label = 'Looking at your screen'
    ctx.island.show(mine)

    const heard = ctx.transcribe.listen(mic)
    const asks = new ctx.magic.Stream('text')
    const answers = ctx.vision.watch({ frames: screen, asks })
    ctx.speak.say(answers, mine.say)
    heard.subscribe({
      // Someone began to speak: what is being said to them stops.  What they said is asked.
      chunk: ({ at, data }) => (data ? asks.append({ at, data }) : mine.say.truncate(ctx.magic.now())),
      close: (reason) => mine.end(reason),
    })
    // It cannot look without a screen to look at, nor go on when the model that hears or the one that looks has gone.
    screen.subscribe({ close: (reason) => mine.end(reason ?? 'The screen closed') })
    mic.subscribe({ close: (reason) => mine.end(reason ?? 'The microphone closed') })
    answers.subscribe({ close: (reason) => mine.end(reason) })
    mine.live()
    void mine.closed.then(() => {
      for (const stream of [heard, asks, answers]) stream.close()
      if (looking === mine) looking = undefined
    })
  })

  ctx.effect(() => () => looking?.close())
}
