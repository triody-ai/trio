// The room: everyone else the server holds while you use it.  The playground opens them (playground/room.py) and
// says ten times a second how each is doing; this draws that, and asks for more or fewer.
//
// The room measures delays and passes no verdict.  What delay is late is the reader's to say: the line on the
// chart of delays is theirs to move, and everything on the page that says "late" is read against it.

import { player } from "./audio.js";
import { canvas, colors, voice, TAU } from "./voice.js";

const $ = (id) => document.getElementById(id);
const count = new Intl.NumberFormat("en-US");
const ms = (seconds) => seconds == null ? "–" : `${Math.round(seconds * 1000)}<small>ms</small>`;
const share = (part, whole) => {  // how much of what was counted, never rounded up to all of it
  if (!whole) return "–";
  const p = (100 * part) / whole;
  return (part === whole ? "100" : p > 99.99 ? "99.99" : p >= 99 ? (Math.floor(p * 100) / 100).toFixed(2) : (Math.floor(p * 10) / 10).toFixed(1)) + "<small>%</small>";
};

// What a session is, by what the server makes: the words, the readings, and the delays worth a mark.
const KINDS = {
  call: {
    others: "Other callers", one: "caller", clock: "of the microphone",
    marks: [[80, "one frame of audio"], [150, "ITU-T G.114: unnoticed"], [200, "a pause between turns"], [400, "ITU-T G.114: the limit"]],
    readings: (s, n) => [[n, n === 1 ? "call at once" : "calls at once"], [ms(s.p50), "median, mic to speaker"], [ms(s.p99), "99th percentile"]],
  },
  speech: {
    others: "Other voices", one: "voice", clock: "of running out of sound",
    marks: [[0, "never a gap"], [100, ""], [200, ""], [400, ""]],
    readings: (s, n) => [[n, n === 1 ? "voice at once" : "voices at once"], [s.rate == null ? "–" : `${s.rate.toFixed(1)}<small>×</small>`, "real time, all together"], [ms(s.first), "to first sound"]],
  },
  chat: {
    others: "Other conversations", one: "conversation", clock: null,  // text has no clock: nothing of it is late
    headline: (s) => [s.rate == null ? "–" : count.format(Math.round(s.rate)), "tokens a second"],
    readings: (s, n) => [[n, n === 1 ? "conversation at once" : "conversations at once"], [ms(s.first), "to first token"], null],
  },
};

export function room(mine) {
  let snap = null, ws = null, kind = null, wanted = 0, sending = 0, adopt = false;
  let heardText = ["", ""];  // what the one listened to said, and what the call it talks to said
  let asked = 0;  // when this page last said whom it listens to
  let after = 0.08, delays = null;  // late is past `after` seconds; `delays`: the room's and yours, bin by bin
  const drawn = new Map();  // session id -> where and how large it is drawn now
  const sound = [player(), player()];  // a side each: two voices at once, each on its own clock
  const hush = () => sound.forEach((s) => s.close());
  let c = colors();
  window.matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => { c = colors(); });

  // ----- hearing of it -----
  function connect() {
    ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/playground/room");
    ws.binaryType = "arraybuffer";
    // The room is the server's, not this page's: a page that asks for nothing takes it as it finds it.
    ws.onopen = () => {
      if (!wanted) return void (adopt = true);
      ws.send(JSON.stringify(start ? { want: wanted, run: true } : { want: wanted }));
      start = false;
    };
    ws.onmessage = (e) => {
      if (typeof e.data !== "string") {  // a byte for the side, then its PCM16
        const side = new Uint8Array(e.data, 0, 1)[0];
        return sound[side].play(new Uint8Array(e.data.slice(1)));
      }
      const m = JSON.parse(e.data);
      if ("text" in m) { heardText[m.side] = (heardText[m.side] + m.text).slice(-400); return said(); }
      snap = m;
      if (m.kind !== kind) setKind(m.kind);
      // Nobody is listened to any more (it hung up), unless that is only because the room has not heard us ask yet.
      if (m.heard == null && !$("heard").hidden && performance.now() - asked > 1500) { $("heard").hidden = true; hush(); }
      if (m.heard != null) said();
      read();
    };
    ws.onclose = () => { snap = null; setTimeout(connect, 1000); };
  }
  const tell = (what) => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(what)); };

  function setKind(k) {
    kind = k;
    const words = KINDS[k];
    $("room").hidden = !words;
    $("main").classList.toggle("with-room", !!words);
    if (!words) return;
    $("wantLabel").textContent = words.others;
    $("field").title = `Click a ${words.one} to listen in`;
    $("statusText").textContent = snap.server.replace(/^https?:\/\//, "");
    $("lateness").hidden = !words.clock;
    if (words.clock) {
      $("marks").replaceChildren(...words.marks.map(([t]) => {
        const b = document.createElement("button");
        b.type = "button"; b.textContent = `${t} ms`; b.dataset.t = t; b.style.left = `calc(9px + (100% - 18px) * ${t / MOST})`;
        b.onclick = () => line(t);
        return b;
      }));
      line(words.marks[0][0]);
    }
  }

  // ----- what late means -----
  const MOST = Number($("after").max);
  function line(t) {
    after = t / 1000;
    $("after").value = t;
    const words = KINDS[kind], mark = words.marks.find(([m]) => m === t);
    $("means").innerHTML = `On time: within <b>${t} ms</b> ${words.clock}` + (mark && mark[1] ? ` · ${mark[1]}` : "");
    for (const b of $("marks").children) b.setAttribute("aria-pressed", Number(b.dataset.t) === t);
    if (snap) read();
  }
  $("after").oninput = () => line(Number($("after").value));

  // ----- the numbers -----
  function read() {
    const words = KINDS[kind];
    if (!words) return;
    const me = mine(), n = snap.live + (me.live ? 1 : 0);
    if (words.clock) {
      // The room's delays of the last half minute, read next to the server; on time is what fell within the line.
      delays = snap.delays;
      const first = Math.ceil(after / snap.bin + 1e-9);  // the first bin wholly past the line
      let all = 0, within = 0;
      delays.forEach((x, i) => { all += x; if (i < first) within += x; });
      $("n").innerHTML = share(within, all);
      $("nLabel").textContent = "on time";
    } else {
      const [big, label] = words.headline(snap);
      $("n").textContent = big; $("nLabel").textContent = label;
    }
    words.readings(snap, n).forEach((r, i) => {
      $(`r${i + 1}`).parentElement.hidden = !r;
      if (r) { $(`r${i + 1}`).innerHTML = r[0]; $(`l${i + 1}`).textContent = r[1]; }
    });
    $("empty").style.opacity = snap.sessions.length ? 0 : 1;
    $("field").style.cursor = "default";
    const refused = snap.sessions.filter((s) => s[1] === "refused").length;
    // A ruler that is itself late says so: past the server's allowance for a caller's path, what it reads is its own.
    $("fine").textContent = refused && snap.note ? `${refused} not taken: ${snap.note.replace(/^\w+: /, "")}`
      : snap.lag > 0.005 ? `The playground itself is ${Math.round(snap.lag * 1000)} ms late with the microphones: these delays are partly its own.` : "";
    if (adopt) { adopt = false; dial(snap.want); }
    // The room is set up, and started when asked: seats first, then whoever sits in them.
    $("run").disabled = !snap.want;
    $("run").textContent = snap.running ? "Stop" : "Start";
    $("run").dataset.on = snap.running;
    $("again").hidden = !snap.running;
  }

  function said() {
    // A line a side: who it is, and the end of what it has said.
    const ids = [snap.heard, snap.heard_with].filter((id) => id != null);
    $("heard").hidden = false;
    $("heard").replaceChildren(...ids.map((id, side) => {
      const line = document.createElement("span"), b = document.createElement("b");
      b.textContent = `${KINDS[kind].one} ${id}`;
      const text = heardText[side].replace(/\s+/g, " ");  // the end of it: as much as a line holds
      line.append(b, text.length > 52 ? "…" + text.slice(-52) : text);
      return line;
    }));
  }

  // ----- the dial -----
  function dial(n) {
    wanted = n;
    $("want").value = n;
    $("wantOut").textContent = n;
    $("want").style.setProperty("--at", `${(100 * n) / $("want").max}%`);
  }
  $("want").oninput = () => {
    dial(Number($("want").value));
    clearTimeout(sending);
    sending = setTimeout(() => { sending = 0; tell({ want: wanted }); }, 120);  // not a message a pixel
  };

  $("run").onclick = () => {
    if (snap.running) { heardText = ["", ""]; hush(); $("heard").hidden = true; }
    tell({ run: !snap.running });
  };

  // Every session over from the start: one that has gone on long is not what it was when it began.
  $("again").onclick = () => {
    heardText = ["", ""]; hush(); $("heard").hidden = true;
    tell({ again: true });
  };

  // ----- the delays: where every one fell, and the line -----
  canvas($("delays"), (g, w, h) => {
    if (!delays || !snap) return;
    // The range's thumb runs from half its width in to half its width short: the chart stands on the same scale.
    const pad = 9, span = w - 2 * pad, per = snap.bin * 1000;
    const group = Math.max(1, Math.round(5 / per)), bins = Math.round(MOST / (per * group));  // a column is 5 ms
    const cols = new Array(bins).fill(0);
    delays.forEach((x, i) => { cols[Math.min(bins - 1, Math.floor(i / group))] += x; });  // the last: all beyond
    const most = Math.max(1, ...cols), bw = span / bins, first = Math.ceil(after * 1000 / (per * group) - 1e-9), floor = h - 9;
    cols.forEach((x, i) => {
      if (!x) return;
      const bar = (floor - 4) * x / most;  // in proportion: what is rare looks rare
      g.fillStyle = i >= first ? c.faint : c.ink;
      g.fillRect(pad + i * bw + 0.5, floor - bar, Math.max(1, bw - 1), bar);
    });
    const x = pad + span * (after * 1000) / MOST;
    g.fillStyle = c.ink; g.globalAlpha = 0.35; g.fillRect(x - 0.5, 0, 1, h); g.globalAlpha = 1;
  });

  // ----- the field -----
  function place(n, w, h) {
    const cols = Math.max(1, Math.ceil(Math.sqrt((n * w) / Math.max(h, 1)))), rows = Math.ceil(n / cols);
    const cell = Math.min(w / cols, h / rows, 92);
    return { cols, cell, x0: (w - cols * cell) / 2 + cell / 2, y0: (h - rows * cell) / 2 + cell / 2 };
  }
  canvas($("field"), (g, w, h, t) => {
    const sessions = snap ? snap.sessions : [];
    const p = place(sessions.length, w, h), seen = new Set();
    sessions.forEach(([id, state, level, worst], i) => {
      const x = p.x0 + (i % p.cols) * p.cell, y = p.y0 + Math.floor(i / p.cols) * p.cell, r = p.cell * 0.4;
      let d = drawn.get(id);
      if (!d) drawn.set(id, d = { x, y, r: 0, level: 0 });  // it comes in where it will stand, from nothing
      d.x += (x - d.x) * 0.16; d.y += (y - d.y) * 0.16; d.r += (r - d.r) * 0.16;
      d.level += (level - d.level) * (level > d.level ? 0.5 : 0.14);  // quick to speak, slow to fall quiet
      seen.add(id);
      const late = KINDS[kind]?.clock && worst > after;  // it was late within the last second, by the line as it stands
      voice(g, d.x, d.y, d.r, d.level, state === "live" && late ? "late" : state, c, t, id);
      if (snap.heard === id || snap.heard_with === id) {  // the one listened to, and the call it talks to
        g.strokeStyle = c.accent; g.lineWidth = 1.5;
        g.beginPath(); g.arc(d.x, d.y, d.r * 1.04, 0, TAU); g.stroke();
      }
    });
    for (const id of drawn.keys()) if (!seen.has(id)) drawn.delete(id);
  });

  const under = (e) => {
    const box = $("field").getBoundingClientRect(), x = e.clientX - box.left, y = e.clientY - box.top;
    for (const [id, d] of drawn) if (Math.hypot(x - d.x, y - d.y) <= d.r) return id;
    return null;
  };
  $("field").onmousemove = (e) => { $("field").style.cursor = under(e) == null ? "default" : "pointer"; };
  $("field").onclick = (e) => {
    const id = under(e), next = id === snap?.heard ? null : id;
    heardText = ["", ""];
    hush();
    if (next != null) { sound.forEach((s) => s.open()); snap.heard = next; snap.heard_with = null; said(); } else $("heard").hidden = true;
    asked = performance.now();
    tell({ listen: next });
  };

  // `?others=64` opens the page with that many seats; `?others=64&start` starts them too: a link to show someone.
  const asks = new URLSearchParams(location.search);
  dial(Math.max(0, Math.min(Number($("want").max), Number(asks.get("others")) || 0)));
  let start = asks.has("start");
  connect();
}
