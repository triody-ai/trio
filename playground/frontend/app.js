// The page asks the server what it makes and becomes that; beside it, the room.

import { ask, refused } from "./ask.js";
import { call } from "./call.js";
import { room } from "./room.js";

const $ = (id) => document.getElementById(id);
const status = (state, text) => { $("status").dataset.state = state; $("statusText").textContent = text; };

async function open() {
  let model;
  try {
    const r = await fetch("/v1/models");
    if (!r.ok) throw new Error(await refused(r));
    model = (await r.json()).data[0];
  } catch (err) {  // no server yet: say so, and look again
    $("none").hidden = false; $("noneWhy").textContent = err.message;
    status("bad", "No server");
    return setTimeout(open, 2000);
  }
  $("none").hidden = true;
  document.title = `cesium · ${model.id}`;
  $("model").textContent = model.id;
  status("ready", "Ready");
  room((model.pipelines || []).includes("realtime") ? call(model) : ask(model));
}
open();
