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
       ✓ 查一下南昌和上海的天气  life-os  [tab] Hear it [hold] See it
       ⇥
taco   南昌今天多云，十八到二十四度；上海今天小雨，明天转阴，不下了。
```

- **Asking.** There is no name to call and nothing to hold down: while
  taco is on, what you say is said to it. The notch widens the instant the
  Mac hears a voice (the Mac tells one by itself, in a fifth of a second:
  it is loud a while, smooth and low, where keys being struck are clicks),
  with the ring lit by it, and your words come in
  beside the notch as they are made out; it comes down only with taco's
  answer, so what is said to someone else never opens it. What it knows,
  it answers. What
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
  written in, on a wash of taco's colour that fades; what you took out is struck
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
  tools it has used. After that the notch widens around it for as long as
  it works, and is no lower: its name on the side of the ring (and `+2`
  when two more are at work), and on the other side the tool it is using,
  as an icon, what it is used on, and its plan's steps or the tools so
  far. The row is under a mouse. The voice model is told the same, a line every ten
  seconds, and says none of it until you ask how it is going. The notch
  shows the sessions taco began and no others, the newest first: three of
  them (as many as you choose in Settings), and every one that asks for
  you; the rest are folded into a line under those until it is asked for. Click a row and the
  session opens in a window of taco's, to be read: what was asked on the
  right, what Claude Code said on the left in its Markdown (headings,
  lists that hang, task lists, tables, quotes, code with its language and
  a copy button), the tools it used folded between, the commands you ran
  with what they printed, where it was compacted or interrupted, and at
  the foot what it is doing now, all of it as it is written. Under it you
  say what is next, typed or into its microphone (made into words on the
  Mac, where it can be, and taco hears none of it); Return sends it to the
  session, and to a session at work it goes when the session is done. A
  slash lists the commands the session takes, Claude Code's own that work
  in the background (`/compact`, `/context`, `/model`, …) and yours, your
  project's and your plugins': Return runs one, Tab leaves room for what
  it is given. What the session asks waits at the end of the
  conversation, all of it to read before you answer: the whole command,
  an edit as the lines that go and come, the plan, the questions with
  their answers to choose (⌘1, ⌘2, …). Yes (⌘↩), Yes with what Claude Code
  offers to remember ("don't ask again for Bash(git push:*)", "accept
  edits from now on"), and No (Esc); or type what it should do instead,
  or an answer of your own. Terminal at the top (⌘T), or a right-click on
  a session in the notch or the window, goes on with it in Claude Code
  itself. When a job is done, Share there sends it to someone as a
  picture, through the Mac's share menu: what you said out loud, where it
  went and how many tools Claude Code used, and what came of it.
- **Done.** When a session stops the notch lights up twice and shows the
  row, and it sounds the moment Tab can ask for it, not before: a word
  said in the room does not keep it off the notch, only taco's speaking
  does. At the row's end the notch says what Tab does, two keys that are
  buttons as well: `tab` Hear it, `hold` See it. Tab is answered at once
  with a sound, and taco tells you what came of it in its own voice. Tab
  held does that too, and shows
  it: the moment the session stops, Claude Code is asked, apart from the
  session (`claude -p`, with no tools, no hooks and nothing kept), to make
  a short animation of what came of it, in taco's colours, and the job is
  shown at work on that ("Drawing what came of it") until it is made, so
  that it is there the moment it is asked for: half a minute or so. Held,
  the notch swells under the key and the `hold` key fills, for as long as
  a press takes to be held; in that while the card is made ready, unseen
  (its window, the page, the session's words, the picture it flies as),
  so that held, all there is left is for it to move; and the card pours out of it the way a window comes out of the Dock, plays it
  while taco speaks, and moves aside for the session, which can be typed
  or said into there. Esc, or a click outside it, pours it back. What
  came of it is told to the voice model the moment the session stops, and
  not said: ask taco about it later, and it knows. A job you have not
  heard stays done, a dot and a row with HEAR IT, until you have. A
  session that asks leave opens the notch too: Allow and Deny answer it
  where it is (a question with answers to choose is answered in its
  window, where they can be read), and so does a yes or a no said out loud ("可以", "不行",
  "allow"), while it is the only one asking. A word that means yes is
  needed; a sound of agreement, or a sentence, answers nothing.
- **The two keys.** Tab and Esc are taco's only while the notch offers
  something, a card or a row that has just stopped, or while words written
  ahead are drawn after your caret (which come first), and are every
  app's again the moment nothing is. Tab pressed is the voice; Tab held is the
  voice and the card, out while the key is still down.
- **When nothing happened.** `~/Library/Logs/taco.log` has what taco
  heard, what it said, what it offered and what came of it.

## Writing ahead (research preview)

Off until it is turned on, by the AHEAD switch at the foot of the notch
(or its right-click menu) or in the window's own page for it (Write
Ahead), which also says whether it is working where you are now, and
how often today it offered words and you took them. In any app, where you write at
length, what you would type next appears in grey after your caret, as if
already typed: in the app's own type, on the caret's baseline, wrapping
inside the field, with a small `tab` at its end. Tab takes it, Esc drops it,
and typing what it says eats it a character at a time without asking for
more; typing anything else and it is gone.

- **Where it comes from.** Not from the screen as a picture: taco reads
  what apps say they show, the way a screen reader does (it needs
  Accessibility for that). From the field up to the nearest thing that
  holds enough to read, it takes what is around the field: the
  conversation you are answering, the mail, the page.
- **What you were doing.** taco keeps the last half hour of your
  attention, in the order it came: each window you stayed on and what it
  showed, what you copied, what you sent. What you write next is told
  best by what you did just before, in whatever app; it is kept in
  memory, and gone with taco.
- **In your words.** What you send is kept, with what it answered, in
  `~/Library/Application Support/taco/wrote.jsonl`, and the model is
  shown how you write from it: in the same app first. What you said to
  Claude Code after each of its answers, in the sessions already on this
  Mac, is how you write to Claude from the first day.
- **When.** On, it always offers: an empty field a whole message the
  moment you arrive in it, a field you have begun the rest of the
  sentence once you pause, and after what Tab took, what comes after it.
  Whether to offer is never the model's to decide. It waits only while an
  input method is still making a word, with the caret anywhere but the
  end, after Esc until you write on, and in an app that will not say
  where its caret is. Terminals, code editors and password managers are left alone.
- **Working.** While taco works out what comes next, the notch widens,
  its ring beats, and beside it PREDICTING runs its three dots.
- **Taken.** What Tab takes goes in as if pasted, which every app takes
  whatever input method is on; the clipboard is put back after. taco
  never presses Return.
- **The model.** DeepSeek's `deepseek-flash`, with its thinking off, and
  a key kept beside MOSS-Live's (its page asks for it). What is around the field
  and what you did in the last half hour go to DeepSeek with each
  request; nothing else leaves your Mac.

## The app

`island/scripts/dmg.sh` makes `island/build/taco-<version>.dmg`: open it,
drag taco to Applications, open taco. It needs macOS 14 and a Mac of
either kind.

The first time, a window asks for what taco needs, one thing a page; none
can be skipped, so that taco works when the window is done:

- **The microphone.** The Mac asks; once it is allowed, the ring on the
  page lights up with your voice.
- **A voice.** What taco speaks through, chosen on the page: MOSS-Live
  unless another is chosen, OpenAI, or a cesium server of your own. A key
  for the first two, the server's address (`http://host:8000`) for the
  last; it is tried before it is kept, and kept in
  `~/Library/Application Support/taco/keys.json`, which only you can read.
- **Claude Code.** Where it is not installed yet, the page says where to
  get it, and looks again when you come back. taco adds itself to Claude Code as a plugin (`claude
  plugin install`, run for you), so every session tells taco what it does
  and asks it for leave. Claude Code writes its own settings; taco writes
  none of them.
- **How it works.** A small notch on the page, the real one made small,
  plays taco being used once: a job said, changed, sent, asked about,
  let through with a yes, and heard. A line under it says each beat, and
  any beat can be played again. `taco demo` plays the same on the notch.
- **Try it now.** The line opens on this page and not before, and the page
  is the lesson done once, for real: it suggests a job in a project of
  your own (what you got done there this week: quick, and nothing is
  changed), and follows it, a step lit at a time, from what you say to
  the card, to what Claude Code is doing, to taco saying what came of it.
  Skip is there for whoever would rather not.

After that taco is the notch, and its window is a place to look at it
from:

- Move the mouse onto the notch and it opens on the sessions taco began; a
  session that asks leave, or has just stopped, opens it by itself with
  that one row.
- The voice is Triody's mark, the black hole's ring of light that
  triody-web draws, by the same sums, set turning. It is the switch, and so
  is the one under the sessions: on, taco hears; off, the microphone is
  closed. It says which without being opened: a grey ring that does not
  move is off; a grey ring that breathes, slowly, is asleep; in taco's
  colour, turning slowly, is on. Whoever speaks
  lights it and widens it as loud as they are. taco's colour is seal red,
  as the mark is, or pine green, chosen in Settings; what needs you is red
  either way. Turned on or off from
  anywhere else, the notch says so for a moment, and it says so when taco
  starts with the Mac.
- Open taco again (or OPEN TACO under the sessions, or right-click the
  notch) for its window, a page for each thing taco does down its side.
  **Voice**: how taco stands and the switch for it, then what it speaks
  through (one setting: MOSS-Live, OpenAI or cesium) and the key or
  address kept for it, the microphone and when it sleeps. What is kept for
  each stays kept, so switching back needs nothing typed again. A key, here or for DeepSeek on
  Write Ahead's page, shows its last four characters and how quickly it
  answered when last tried; it can be tried again, changed (a new key is
  tried before it is kept) or removed. Each page also says what its
  service costs: for DeepSeek, how long what is left in the account lasts
  at the pace of your last days of use, read from the account's own
  balance as it goes down (so a change of price changes nothing), with
  today's spend and tokens; for MOSS-Live, which says no balance, today's
  minutes on the line at ¥9 an hour and what a month comes to at that
  pace. What was spent is kept by day in
  `~/Library/Application Support/taco/spend.json`. **Jobs**: every job taco handed
  over, newest first, with what it is doing or what Claude Code said at
  the end (a click opens it to be read); the projects jobs go to, with
  the default for a job that names none; and whether every Claude Code
  session shows in the notch. **Write Ahead**: below. **Settings**: taco's
  colour, whether it opens at login, its sounds, how many sessions the
  notch lists, and the log. Turned on, taco asks for what it lacks while you are there
  to answer: the microphone, and Speech Recognition for its name; what was
  refused before, it opens System Settings at. One that still cannot hear
  says there what it lacks, and one whose account (MOSS-Live's or OpenAI's) is out of
  credit says so, with the way to top it up, instead of dialling again.
- Three bars beside OPEN TACO, and under the switch on the Voice page, are the line
  to what taco speaks through, named beside them: lit as it answers a ping, sent every five seconds (three
  under 250 ms, two under 600, one beyond), with the milliseconds beside
  them; swept while it is dialled, in red where it dropped and is dialled
  again; dark red where it cannot be had.

While taco is on the microphone goes to the far end of its line, all of
it: MOSS-Live, where the line is paid for by the minute (¥0.15 at the
time of writing), OpenAI, where it is paid for by what is heard and said,
or your cesium server. So do the names
of your projects and of the sessions taco began, which the model is told so
that it can name one. The model is told to say nothing to what was not
said to it, and it is a model: it may answer the room. The ring turns it
off in one click. The line is closed while taco is off, while the Mac
sleeps, and while its screen is locked; and taco hangs up by itself after
three minutes with nothing said to it (Settings, Sleep: up to half an hour,
or never), unless it is offering a job, or a job it handed over is at work
or done and not yet heard. What came of a job can be said only on the line
whose model took it: the model has no name for a job on any other, even on
one that takes up the same conversation again, and a job told by no name
is spoken two seconds of and then stops. So the line is kept until Tab
has taco say it, or the row has been looked at. Asleep, it listens for "taco taco" on the Mac alone, with Apple's
on-device speech recognition, and nothing it hears leaves the Mac; said,
the line is dialled again, and taco is there to be spoken to. It sleeps
only on a Mac that lets it hear its name that way (Speech Recognition, asked
when it is turned on, or the first time the line opens). A job offered on a line that
closed anyway (MOSS-Live keeps one an hour at most) is known on the next,
as news of the session, and taco answers when asked about it; it is not
offered to be heard.

To be rid of it: turn Claude Code off in its settings (or `taco
disconnect`), quit, and put the app in the Trash. What it kept is the
keys and what you sent, in `~/Library/Application Support/taco`,
and `~/Library/Logs/taco.log`.
A taco that was only thrown away leaves a plugin that says nothing.

A disk image made without a Developer ID is signed ad hoc: it opens on the
Mac that made it, and another Mac asks its owner to allow it (System
Settings, Privacy & Security, Open Anyway). `SIGN` and `NOTARY` in the
script's head are what a notarized one takes.

## What taco speaks through

The Voice setting is one choice of three, and the rest of taco is the same
whichever it is: what the model hands off is the card, Tab sends it, what
came of it is told back to the call and said in the same voice.

- **MOSS-Live**, the default: a key from platform.moss.cn.
- **OpenAI**: a key from platform.openai.com, for its Realtime API
  (`gpt-realtime`). The model is told who taco is and your projects, as
  MOSS-Live's is, and asks for a job as a call of a `delegate` function.
  Not yet tried against OpenAI's own server: the line is written to its
  published API and tested against recorded events only.
- **cesium**: the address of a cesium server of your own, serving
  Realtime-Venus on `/v1/realtime`, a model that talks with you and hands
  off what takes long. Serve it on a machine with a GPU:

  ```bash
  cesium serve inclusionAI/Realtime-Venus/Realtime-Venus-Omni --port 8000
  ```

  A task asked while one waits is one more line of the same card. The
  server says what the model says, not what you said: your words are made
  on the Mac (Speech Recognition, on the device alone) for the notch and
  the card. And the model is told nothing of taco: Realtime-Venus hands
  off only with the instructions it was trained with, so it does not know
  your projects by name, and a job names its project from what you said.

## From source

```bash
swift build --package-path island
B=island/.build/debug

$B/taco demo        # the notch, playing the first run's lesson: no call, no Claude Code
$B/taco demo --mute --film /tmp/film   # the same once, kept as fifteen frames a second: how motion is looked at
$B/taco draw <session> /tmp/card.html  # what came of a session, drawn as its card is
$B/taco demo --card /tmp/card.html [--film /tmp/film | /tmp/card.png]   # the card pouring out of the notch and back
$B/taco demo --hover [--film /tmp/film]   # a mouse coming to the notch and leaving; frames named for the millisecond they were taken
$B/taco             # everything the app is, run as a program
$B/taco --off       # off to begin with: a monitor for Claude Code until it is turned on
$B/taco --welcome   # with the first run gone through again
```

Run from a terminal, the microphone is the terminal's to allow, and taco
cannot open at login. `MOSS_API_KEY`, `OPENAI_API_KEY`,
`CESIUM_URL` (a server's address) and `DEEPSEEK_API_KEY` in the
environment are used before the keys taco keeps, and `TACO_VOICE` (`moss`,
`openai` or `cesium`) before the Voice setting.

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
| `Sources/Sessions` | A session as a row, the four things it can be doing, and the table an event at a time; what was said in one, read out of Claude Code's own file (`Transcript`); what one asks, all the tool was given, and a person's reply (`Ask`); a command it takes after a slash (`Command`) |
| `Sources/Hooks` | The door: a hook in, an event out, and one that asks leave kept until it is answered, with a reply as Claude Code reads it (`Answer`). The plugin Claude Code is given |
| `Sources/Hand` | A brief, the places a job can go (`Places`), and Claude Code's command line: the sessions there are, the folders it trusts, the commands a session takes (`Commands`), a job handed over, the plugin installed |
| `Sources/Phone` | A call as a value: what the far end says goes in, what is to be done comes out (`Call`). The far end is a `Party`, dialled by what was kept (`Far`): MOSS-Live (`Moss`), or a server of OpenAI's Realtime API, OpenAI's own or a cesium server's `/v1/realtime` (`Realtime`) |
| `Sources/Ear` | The microphone and the speaker on one engine, so that taco does not hear itself; whether what it hears is a voice (`Speech`); words said into the window (`Dictation`); what is said made into words on the Mac, for a far end that does not say what it heard (`Listener`); files in place of a microphone |
| `Sources/Face` | Everything drawn. The notch: what it shows of the sessions and the call (`Scene`), the voice as Triody's mark (`Hole`), the panel, the sounds. The window: what taco needs and how each stands (`Setup`), a page of the first run as a value (`Page`), and after it a page for each thing taco does (`Home`); words written ahead, drawn in the app's own type after its caret (`Ahead`). A session read in its own window (`Conversation`), its Markdown set as it was meant (`Markdown`). The icon |
| `Sources/taco` | The command: the app's wiring (`App`), what it asks of the Mac (`Mac`), the log, the demo, the pictures |
| `Sources/taco-hook` | What a hook runs: it carries the hook to taco and the answer back, and says nothing when taco is not there |
| `App/` | What makes the program an app: its `Info.plist`, its entitlements |
| `scripts/dmg.sh` | The app built for both kinds of Mac, signed, and put in a disk image |

`swift test --package-path island` runs its tests; `scripts/check` runs
them when `island/` changed, on a Mac.
