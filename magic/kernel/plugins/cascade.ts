// Three models in a row, as one that hears, sees and speaks: with all three, `live` is provided.
//
// What is said is put into words (`transcribe`), the words are asked of a model that is watching what is shown
// (`vision`), and what it answers is said (`speak`), each from whichever model has it.  Speak while it is
// answering, and it stops to listen.  It answers later than a model that does all three at once, by the time
// the three take to hand a question along; it is here for when there is no such model to be had.

import type { Context } from 'cordis'
import type { Call, Ports } from '../src/types.ts'

export const name = 'cascade'
export const title = 'Cascade'
export const description = 'A model that hears, one that looks and one that speaks, in a row: slower than one that does all three'
export const inject = ['magic', 'transcribe', 'vision', 'speak']
export const provider = 'Built in'
export const provides = ['live']
export const icon = 'square.stack.3d.up'

export function apply(ctx: Context) {
  ctx.provide('live', { call })

  function call(ports: Ports): Call {
    const call = new ctx.magic.Call(ports) // what it sees, it sees as pictures
    const mic = call.hear.find((stream) => stream.kind === 'audio')
    const screen = call.hear.find((stream) => stream.kind === 'image')
    call.label = 'Hearing, looking, speaking'
    if (!mic || !screen) {
      call.end('It needs a microphone and something to look at')
      return call
    }
    const heard = ctx.transcribe.listen(mic)
    const asks = new ctx.magic.Stream('text')
    const answers = ctx.vision.watch({ frames: screen, asks })
    ctx.speak.say(answers, call.say)
    heard.subscribe({
      // Someone began to speak: what is being said to them stops.  What they said is asked.
      chunk: ({ at, data }) => {
        call.think(!!data) // a question whole is owed an answer
        if (data) asks.append({ at, data })
        else call.say.truncate(ctx.magic.now())
      },
      close: (reason) => call.end(reason),
    })
    // It cannot go on when the microphone has gone, nor when the model that hears or the one that looks has.
    mic.subscribe({ close: (reason) => call.end(reason ?? 'The microphone closed') })
    answers.subscribe({ close: (reason) => call.end(reason) })
    call.live()
    void call.closed.then(() => {
      for (const stream of [heard, asks, answers]) stream.close()
    })
    return call
  }
}
