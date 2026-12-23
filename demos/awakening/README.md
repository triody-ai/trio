# Awakening

A local, silent pixel town for trying out the day/night interaction before connecting models.
Start a static server from the repository root and open [the town](http://127.0.0.1:8764/)
or [the Chinese version](http://127.0.0.1:8764/?lang=zh) in Chrome.

```sh
python3 -m http.server 8764 --bind 127.0.0.1 --directory demos/awakening
```

Nova (#000) believes the town is simulated and never changes her mind. Each day the 256
residents form 128 random pairs. Nobody meets the same partner twice in 30 days.
At dawn, follow the nameplates or compare yesterday’s partner with today’s.
Click a resident to follow both sides of a conversation. At night, the whole town updates
together. Open Memories for the lines and rationale from each night.
The run ends at 129 believers or after 30 nights.

- Drag and zoom to explore. The focus button returns to Nova.
- Space starts or pauses. N advances one phase. The speed button cycles from 1× to 8×.
- V toggles the network. Short links are today's pairs. Moving dots follow the latest changes.
  Red curves show conversions and turquoise curves show reversals, drawn between the current
  locations of past partners. Click a node to inspect that resident.
- Click the counter to see nightly totals. Reload to replay the default seed, or reset to
  shuffle the pairings.

All lines are scripted. The local rule in `Town.resolve()` uses both residents' morning
beliefs, traits and seeded randomness. It favors conversion to make the animation easy to
preview. Memory entries are illustrative explanations from the same script. The preview
does not evaluate speech or measure persuasion. There is no audio, GPU, model or API call.

A future server could send the day's conversations and role cards to DeepSeek and return
one validated outcome per resident. Keep credentials server-side. Never put keys in the page
or URL. Apply a complete batch together and preserve #000's immutable belief.

Run the simulation tests with Node 22 or newer.

```sh
node --test demos/awakening/world.test.mjs
```

The town and residents are drawn in Canvas. Pixelify Sans and Press Start 2P are bundled
from Fontsource under the SIL Open Font License. See the license files in `fonts/`.
