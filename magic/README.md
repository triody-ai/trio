# cesium-magic

Press a key and talk to your Mac. It hears you, knows what you have
selected, answers aloud, and stops when you speak over it. Press the key
again and it is gone. Press another, and it looks at your screen with you.

It is a program of its own, like the [playground](../playground/): it
imports nothing of cesium and reaches a server only through its API. What
it is for is the other half of what cesium is about. The benchmark says how
many sessions a card keeps on time; this is what one of those sessions is
like to have.

```bash
cesium serve nvidia/personaplex-7b-v1     # a server, on 8000: beside the Mac, or on a machine with a card
magic/build.sh                            # magic/build/cesium-magic.app
open magic/build/cesium-magic.app
```

Press **fn T** to talk. The island opens from the notch: your voice on its
left, the model's on its right. The pointer is lit from behind, in its
own shape, for as long as the call lasts. Press fn T again, or Escape, to
hang up. With no model to call, the island says so and closes.

Press **fn S** for **Screen & Talk**: it watches your screen while you talk
about it, and answers aloud. It is one call to a model that sees as it
hears: the microphone and the screen go to it together, the screen as
video. Its model is chosen on its page in Home; turning the feature on
chooses one.

A feature's key is fn with a letter, taken before whatever has the
keyboard sees it, so that the letter is not typed there too. Each
feature's page says which, and offers others.

The island is there between calls too. Put the pointer on the notch and it
swells; leave it there a moment and it opens: how things are, a button to
talk, and the way into Home. During a call it opens on who is on the
line, for how long, and a button that ends it.

**Home** is the app's one window. Its first page says whether everything
is ready and, when it is not, the one thing to do about it: allow the
microphone, connect a model. Beside it every feature has a page, and
every provider: a feature says which model it has each ability from and
lets you choose another; a provider is a company whose models these are,
with its key given once and under it each of its models, what the model is
for, who has it in use, and what of it can be set. Nobody turns a model
on or off: it runs while a feature has an ability from it.

Three providers ship with it. **Cesium** is a server you run. **MOSI** has
MOSS-Live, a full-duplex voice that also sees, which Talk and Screen & Talk
can each be given; **ElevenLabs** has a voice agent. A model that hears, one
that looks and one that speaks can be put in a row and used as one that
sees (**Cascade**), from either's models; it answers later. Each of the last two takes your own
key and bills it: paste it on the provider's page and press Save. A key is
kept in the keychain, read back when the app starts, and shown afterwards
by its last four characters. The first time ElevenLabs has a key, an agent named cesium-magic
is made in that account for the app to call.

It needs macOS 26 and Node 22.18 or later (`brew install node`), or
`magic/build.sh --node PATH` to put a standalone Node inside the app.

## How it is made

Two processes, each doing what only it can.

| | Is | Does |
|---|---|---|
| the shell (`shell/`) | native Swift | what has to follow the Mac's own clock: capture, echo cancellation, playback, the island and the glow |
| the kernel (`kernel/`) | [Cordis](https://github.com/cordiverse/cordis), in Node | everything that could be otherwise: which key means what, which server a call goes to, what a call is given |

The shell starts the kernel and talks to it over its stdin and stdout
(`kernel/src/wire.ts`, `shell/Sources/Shell/Wire.swift`: one framing, said
twice). The shell decides nothing; the kernel touches no device.

Everything in the kernel is a plugin, of three kinds:

| | Is | Here |
|---|---|---|
| a capability | a name and an interface | `realtime`: a call, streams in and a stream out; `live`: the same, and it sees; `transcribe`, `vision`, `speak` |
| a model | a plugin that provides one | `plugins/cesium.ts`: a cesium server; `plugins/moss.ts`: MOSS-Live |
| a feature | a plugin that uses some | `plugins/talk.ts`: a key opens a call; `plugins/screen-talk.ts`: a call that is shown the screen |

A feature names what it needs (`inject`) and runs while all of it is
there. So nothing lists which features a server allows: `talk` needs
`realtime`, the `cesium` model provides `realtime` while its server
serves calls, and the feature starts and stops by that alone. A
capability has one provider at a time: choosing a model for it in Home
turns that model on and the one that had it off.

What every service passes to every other is one type, a stream
(`kernel/src/stream.ts`): elements in order, each with its time on the
app's one clock. There are three kinds and one format of each: sound is
PCM16 mono at 24 kHz, a picture is a JPEG, text is UTF-8. A value given
once (a selection) is a stream of one element.

### The body

What the shell gives, each a port that opens a stream. This list is what
plugins are written against; it grows, and does not change.

| Port | Gives |
|---|---|
| `ctx.mic` | the microphone, with the speaker's sound taken out of it |
| `ctx.speaker` | where a voice is played; cut when it is spoken over |
| `ctx.screen` | the screen, a frame when it changes and at most one a second, the pointer in it |
| `ctx.selection` | the selected text, and again when it changes |
| `ctx.island` | shows something going on for as long as it goes on |

A key is not a stream: `ctx.on('hotkey/tap', key => ...)`, where the key is `fn+t`, or a key tapped by
itself such as `right-option`.

## A plugin

A plugin is a file. This is `talk`, with its types and its description taken off:

```ts
export const inject = ['mic', 'selection', 'speaker', 'island', 'realtime']
export const defaults = { key: 'fn+t' }

export function apply(ctx, config) {
  let call
  ctx.on('hotkey/tap', (key) => {
    if (key === 'escape' || (key === config.key && call)) return call?.close()
    if (key !== config.key) return
    const mine = (call = ctx.realtime.call({ hear: [ctx.mic], about: ctx.selection, say: ctx.speaker }))
    ctx.island.show(mine)
    void mine.closed.then(() => call === mine && (call = undefined))
  })
  ctx.effect(() => () => call?.close())
}
```

Put a file in `~/Library/Application Support/cesium-magic/plugins/` and
it is listed in Home, off. Code that can hear the microphone runs
when you turn it on, not because a file appeared. From then on, saving
the file runs it again: there is no build and nothing to restart.

A plugin imports nothing of the kernel. What it needs is on its context;
`ctx.magic` has `Stream`, `Call` and the clock for one that makes its
own. What it exports is how Home shows it: `defaults` are its config and
become its fields, `secrets` names the ones kept in the keychain instead
of the config, `choices` the ones that are one of a few values;
`provides` names the capabilities a model gives, which is what makes it
a model; `title`, `description` and `icon` (an SF Symbol) are how it is
named. `kernel/src/types.ts` has the types.

## Tests

| Touched | Run |
|---|---|
| `kernel/` | `cd magic/kernel && npm ci && npm test && npm run check` |
| `shell/` | `cd magic/shell && swift test` |
| the look of the island or the glow | `cesium-magic --snapshot DIR` writes pictures of each state; `--preview [page]` shows Home with made-up rows |
| a call, end to end, with no Mac in it | `node magic/kernel/test/serve.ts`, then `cesium-magic --selftest URL` |
| a feature against the services themselves, and how late its answers begin | `cesium-magic --selftest keys screen-talk --voice FILE --turns 4` asks a recorded question (PCM16 mono, 24 kHz) of a made-up screen, with the keys in the keychain; `--with live=cascade` names the model an ability is had from, `--wait 4` is quiet before the question |
| the microphone and the speaker themselves | `cesium-magic --devicetest` runs them for three seconds and says what the engine gave; `--permissions` says what the Mac allows |
| the screen as video | `cesium-magic --screentest` encodes it for three seconds and says what frames came; none of it leaves the process |
| Screen & Talk with the Mac's own microphone, speaker and screen, and none of it leaving the Mac | `node magic/kernel/test/serve-moss.ts`, then `cesium-magic --calltest URL screen-talk`: the stand-in says what it was sent |
| the keys | `cesium-magic --keytest` sends fn with a key that types nothing and says whether it was taken |
| the kernel against a server as `cesium serve` makes one, over each of its wires | `pytest tests/programs/test_magic.py` |

The kernel's tests use a shell that is not there and servers that do no
math: a cesium server's two wires, and MOSS-Live and ElevenLabs as their
references write them (which is this repository's reading of those
references: MOSS-Live has since been talked to with a real key, ElevenLabs
has not). The shell's test what can be
tested without a device (the wire, what a tap is, what the microphone's
sound becomes, how long a voice waits to be played, what the island and
Home show). The devices themselves are `--devicetest`; that the model
does not hear itself is tried by ear.

## Not here yet

- **WebRTC across a real network.** A call to a cesium server across
  the internet goes over WebRTC (`/v1/realtime/calls`, Opus over UDP;
  [plan/WEBRTC.md](../plan/WEBRTC.md) measured why), and over a WebSocket
  to one beside the Mac; `wire` in the model's page names one outright.
  It is done in the kernel (`plugins/lib/cesium-wires.ts`) and tested
  against the server's own WebRTC, on one machine. What a long path does
  to it, and a TURN relay, have not been tried.
- **A model that sees.** The app sends the screen and the selection as
  the OpenAI Realtime protocol says them. A server that takes none says
  so and is sent none; PersonaPlex takes none, so today the screen is
  offered and let go. What is selected is said in the call's
  instructions, which PersonaPlex does read.
- **A model on the Mac.** The server is one you run, at an address you
  give. cesium on Apple silicon is not fast enough for a call yet.
- **The first answer about the screen is late.** On MOSS-Live an answer
  begins about a second and a half after a question ends, with the screen
  or without; the first of a call that is shown the screen begins four to
  eight seconds after, however long the call had been open before the
  question (`--wait`), and now and then a later one does. It is
  MOSS-Live's to mend; meanwhile the island's side of the model ripples
  from the end of a question until its answer begins. It is sent
  the screen 960 pixels at its longest, the most it takes: large text is
  read, small text is not. The cascade answers two to five seconds after,
  every time. These are single runs against MOSI's and ElevenLabs' own
  services; with a real microphone and a real screen it is tried by
  hand. What the kernel says of itself, and why a plugin failed, is in
  `kernel.log` beside the config.
- **`chat`**, and the other ports of the body ([plan/MAGIC.md](../plan/MAGIC.md)).
