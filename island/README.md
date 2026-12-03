# Island

taco, in the Mac's notch. While it is on it hears you: say what you want
done, and what it cannot do itself it offers to Claude Code, on a card
under the notch. Tab sends it. When Claude Code is done the notch lights
up, and Tab again has taco tell you what came of it. Why it is the way it
is, and what is not done, is in [plan/ISLAND.md](../plan/ISLAND.md).

## Handing a job over

```
you    帮我查一下南昌今天的天气。
taco   好，这就看。
       ┌ AGENT          PROJECT     SESSION ─────────────────┐
       │ Claude Code  ›  life-os  ›  New session             │
       │ 查一下南昌今天的天气                                 │
       │ SAY IT TO CHANGE IT            esc Cancel  tab Send │
       └────────────────────────────────────────────────────┘
you    › 再查一下新加坡的吧。               查一下南昌和新加坡今天的天气
you    › 顺便看看明天会不会下雨。           + 看看明天会不会下雨
you    › 新加坡的不要了，换成上海。         查一下南昌和~~新加坡~~上海今天的天气
       ⇥
       ┌ Claude Code  ›  life-os  ›  New session             │
       │ ● STARTING A SESSION                ━━━━━━━──────── │
       │ ✓ CLAUDE CODE HAS IT                ━━━━━━━━━━━━━━━ │
       ▪ 查一下南昌和上海的天气  life-os       WORKING
         Searching the web for 南昌 今天 天气       1 TOOL
you    现在进展怎么样了？
taco   南昌的查到了，正在看上海明天的。
       …
       ✓ 查一下南昌和上海的天气  life-os       tab HEAR IT
       ⇥
taco   南昌今天多云，十八到二十四度；上海今天小雨，明天转阴，不下了。
```

- **Asking.** There is no name to call and nothing to hold down: while
  taco is on, what you say is said to it. What it knows, it answers. What
  it cannot do from where it is (look something up, read a file, change
  code, run a command) it offers to Claude Code without being told to,
  and says no more of it than "行，我来。": what to do next is on the
  notch, not in its mouth.
- **The card.** Your words stay where they were heard and become the job:
  the letters the two share stay, and the rest is written in. Over it is
  who is to do it, in which project, and in which session. Nothing goes
  for being offered. Tab sends it and Esc drops it, whatever app the
  keyboard is in; so do Send and Cancel, and so does saying yes, or
  "算了". Left alone for twenty seconds, it is put away.
- **Changing it.** Say what is different, or what else: "再查一下新加坡的",
  "顺便看看明天", "新加坡的不要了", "put it in life-os". What you are
  saying is under the job as you say it, the job dims, and a project you
  name is where it goes at once. A few seconds later the job is edited
  where it stands, the way a person edits a sentence: what you added is
  written in, on a wash of green that fades; what you took out is struck
  through and fades where it stood; the rest does not move. A job of
  several things has a line for each. The offer before it is withdrawn.
- **Where it goes.** A new Claude Code session, in the background, in the
  project the model made out: a project is a folder Claude Code has worked
  in and trusts, or one a session is in now (`taco doctor` lists them). A
  job that is no project's, like the weather, goes where the last one
  went, and the card says where before it goes anywhere. It goes on from a
  session there is only when you say so; Claude Code then works in that
  session, or in a copy of it while someone is typing there. A project
  that was named and is not there is not guessed at: the card says the job
  was not sent, and taco says why.
- **What goes.** The job as the card had it, and under it what you said
  for it, as it was heard: Claude Code reads your words and not only a
  voice model's sentence. It is asked to end with a sentence or two that
  can be said aloud.
- **Going.** Claude Code takes some seconds to begin a session, and the
  card stays for them: the job goes along its route, Claude Code, then the
  project, then the session, each lit as it gets there; a light passes
  over the words; a line under them fills, quickly and then slower. When
  Claude Code names the session the line is full, and the card closes on
  it. The session is "New session", or the title of the one the job goes
  on in: never a number nobody can read.
- **After.** The card closes into a row, and the row is the session: for
  a few seconds it is under the notch by itself, with what Claude Code is
  doing now ("Reading deadline.rs", "Running cargo test") and how many
  tools it has used. After that it is a dot beside the notch, and the row
  is under a mouse. The voice model is told the same, a line every ten
  seconds, and says none of it until you ask how it is going. The notch
  shows the sessions taco began and no others. Click a row to go to that
  session (`claude attach` in a terminal). When one stops the notch lights
  up twice and shows the row, and it sounds the moment Tab can ask for it,
  not before: a word said in the room does not keep it off the notch,
  only taco's speaking does. Tab, or HEAR IT, is answered at once with a
  sound, and its last words go back
  to the voice model on the line the conversation is on, which tells you
  in its own voice. A session that asks leave opens the notch too: Allow
  and Deny answer it where it is.
- **The two keys.** Tab and Esc are taco's only while the notch offers
  something, a card or a row that has just stopped, and are every app's
  again the moment it does not.
- **When nothing happened.** `~/Library/Logs/taco.log` has what taco
  heard, what it said, what it offered and what came of it.

## The app

`island/scripts/dmg.sh` makes `island/build/taco-<version>.dmg`: open it,
drag taco to Applications, open taco. It needs macOS 14 and a Mac of
either kind.

The first time, a window asks for what taco needs, one thing a page, and
each can be left for later:

- **The microphone.** The Mac asks; once it is allowed, the ring on the
  page lights up with your voice.
- **A voice.** A key for MOSS-Live, which taco speaks through for now. It
  is asked of MOSS-Live before it is kept, and kept in the keychain.
- **Claude Code.** taco adds itself to Claude Code as a plugin (`claude
  plugin install`, run for you), so every session tells taco what it does
  and asks it for leave. Claude Code writes its own settings; taco writes
  none of them.
- **Just say it.** The line opens on this page and not before, and the page
  says how a job is handed over, with a project of your own for example.

After that taco is the notch, and its window is a place to look at it
from:

- Move the mouse onto the notch and it opens on the sessions taco began; a
  session that asks leave, or has just stopped, opens it by itself with
  that one row.
- The voice is Triody's mark, the black hole's ring of light that
  triody-web draws, by the same sums, set turning. It is the switch, and so
  is the one under the sessions: on, taco hears; off, the microphone is
  closed. It says which without being opened: a grey ring that does not
  move is off; seal red, turning slowly, is on. Whoever speaks lights it
  as loud as they are: you in pine, taco in seal. Turned on or off from
  anywhere else, the notch says so for a moment, and it says so when taco
  starts with the Mac.
- Open taco again (or OPEN TACO under the sessions, or right-click the
  notch) for its window, four pages down its side. **Home**: how taco
  stands and the switch for it, things to say, the jobs at work, and how
  many it has handed over, finished and how many tools they used.
  **Jobs**: every job taco handed over, newest first, with what it is
  doing or what Claude Code said at the end; a click is being in its
  session. **Projects**: where jobs go, and the default for a job that
  names none, which you can change. **Settings**: the key, the
  microphone, Claude Code, whether it opens at login, its sounds, the two
  keys, and the log. A taco that is turned on and cannot hear says there
  what it lacks.

While taco is on the microphone goes to MOSS-Live, all of it, and the line
is paid for by the minute (¥0.15 at the time of writing). So do the names
of your projects and of the sessions taco began, which the model is told so
that it can name one. The model is told to say nothing to what was not
said to it, and it is a model: it may answer the room. The ring turns it
off in one click. The line is closed while taco is off, while the Mac
sleeps, and while its screen is locked.

To be rid of it: turn Claude Code off in its settings (or `taco
disconnect`), quit, and put the app in the Trash. What it kept is the
key in the keychain (`taco-moss`), `~/Library/Application Support/taco`
and `~/Library/Logs/taco.log`.
A taco that was only thrown away leaves a plugin that says nothing.

A disk image made without a Developer ID is signed ad hoc: it opens on the
Mac that made it, and another Mac asks its owner to allow it (System
Settings, Privacy & Security, Open Anyway). `SIGN` and `NOTARY` in the
script's head are what a notarized one takes.

## From source

```bash
swift build --package-path island
B=island/.build/debug

$B/taco demo        # the notch, playing the minute taco is for: no call, no Claude Code
$B/taco demo --mute --film /tmp/film   # the same once, kept as fifteen frames a second: how motion is looked at
$B/taco             # everything the app is, run as a program
$B/taco --off       # off to begin with: a monitor for Claude Code until it is turned on
$B/taco --welcome   # with the first run gone through again
```

Run from a terminal, the microphone is the terminal's to allow, and taco
cannot open at login. `MOSS_API_KEY` in the environment is used before the
keychain's.

```bash
$B/taco doctor                                     # what taco needs of this Mac, and how each stands
$B/taco connect                                    # Claude Code is given taco's plugin; `disconnect` takes it away
$B/taco --mic a.wav,b.wav --mute --dry --verbose   # a call tried with files for a microphone, handing nothing over
$B/taco --mic a.wav --tab 3 --mute --dry           # and Tab pressed three seconds after the notch offers something
$B/taco ear                                        # what the microphone hears, as a meter; nothing leaves the machine
$B/taco shot /tmp/shots                            # the notch and the window in every state, as pictures
$B/taco watch                                      # the sessions as text; y or n answers the one that asked longest
$B/taco hand --in ~/notes "Tidy this afternoon's meeting notes into minutes"
```

The island is a program of its own. It imports nothing of cesium, and it
asks Claude Code only what its command line and its plugins give anyone.
A session taco begins is given the plugin for itself (`--plugin-dir`)
while Claude Code does not have it for all of them.

| Where | |
|---|---|
| `Sources/Wire` | The socket Claude Code's hooks find taco at, and the bytes that cross it |
| `Sources/Sessions` | A session as a row, the four things it can be doing, and the table an event at a time |
| `Sources/Hooks` | The door: a hook in, an event out, and one that asks leave kept until it is answered. The plugin Claude Code is given |
| `Sources/Hand` | A brief, the places a job can go (`Places`), and Claude Code's command line: the sessions there are, the folders it trusts, a job handed over, the plugin installed |
| `Sources/Moss` | A call with MOSS-Live as a value: what it says goes in, what is to be done comes out |
| `Sources/Ear` | The microphone and the speaker on one engine, so that taco does not hear itself; files in place of a microphone |
| `Sources/Face` | Everything drawn. The notch: what it shows of the sessions and the call (`Scene`), the voice as Triody's mark (`Hole`), the panel, the sounds. The window: what taco needs and how each stands (`Setup`), a page of the first run as a value (`Page`), and after it taco's home (`Home`). The icon |
| `Sources/taco` | The command: the app's wiring (`App`), what it asks of the Mac (`Mac`), the log, the demo, the pictures |
| `Sources/taco-hook` | What a hook runs: it carries the hook to taco and the answer back, and says nothing when taco is not there |
| `App/` | What makes the program an app: its `Info.plist`, its entitlements |
| `scripts/dmg.sh` | The app built for both kinds of Mac, signed, and put in a disk image |

`swift test --package-path island` runs its tests; `scripts/check` runs
them when `island/` changed, on a Mac.
