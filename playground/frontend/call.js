// A call: the microphone up, the model's voice down, both at once, over /v1/realtime.

import { b64, player, unb64 } from "./audio.js";
import { canvas, colors, voice, TAU } from "./voice.js";

const $ = (id) => document.getElementById(id);
const RATE = 24000, FRAME = 1920, PERIOD = FRAME / RATE;

// The worklet hands 1920 samples of float at a time; here they become PCM16 and go up as a frame.
const worklet = `
class Frames extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(${FRAME}); this.n = 0; this.skip = 0; this.port.onmessage = (e) => { this.skip += e.data; }; }
  process(inputs) {
    const x = inputs[0][0]; if (!x) return true;
    for (let i = 0; i < x.length; i++) {
      if (this.skip > 0) { this.skip--; continue; }  // starting the frames later: these samples are let go, once
      this.buf[this.n++] = x[i];
      if (this.n === ${FRAME}) { this.port.postMessage(this.buf); this.buf = new Float32Array(${FRAME}); this.n = 0; }
    }
    return true;
  }
}
registerProcessor("frames", Frames);`;

export function call(model) {
  const sound = player({ sampleRate: RATE });
  let ws = null, mic = null, on = false, live = false, text = "";
  let sent = [], heard = 0, before = 0, behind = [], micLevel = 0;


  for (const v of model.voices?.length ? model.voices : ["NATF2"]) {
    const o = document.createElement("option"); o.textContent = o.value = v; $("voice").append(o);
  }
  $("call").hidden = false;

  const reading = (html, bad = false) => { $("callReading").innerHTML = html; $("callReading").classList.toggle("late", bad); };

  async function start() {
    const ctx = sound.open();
    mic = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, sampleRate: RATE, echoCancellation: true, noiseSuppression: true } });
    await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([worklet], { type: "application/javascript" })));
    const frames = new AudioWorkletNode(ctx, "frames");
    ctx.createMediaStreamSource(mic).connect(frames);
    ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/v1/realtime");
    ws.onopen = () => ws.send(JSON.stringify({ type: "session.update", session: { voice: $("voice").value, instructions: $("role").value } }));
    frames.port.onmessage = (e) => {
      if (!ws || ws.readyState !== 1) return;
      const f = e.data, pcm = new Int16Array(f.length);
      let most = 0;
      for (let i = 0; i < f.length; i++) { pcm[i] = Math.max(-32768, Math.min(32767, Math.round(f[i] * 32767))); most = Math.max(most, Math.abs(f[i])); }
      micLevel = Math.min(1, most * 3);
      sent.push(performance.now());  // frame k of the microphone was given now: frame k of the voice is due
      ws.send(JSON.stringify({ type: "input_audio_buffer.append", audio: b64(new Uint8Array(pcm.buffer)) }));
    };
    ws.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.type === "session.updated") {
        // The server takes every call's frame on one beat and says when ours wait for it: start them that much later.
        if (m.session.frame_early_ms) frames.port.postMessage(Math.round(m.session.frame_early_ms * RATE / 1000));
        // It put silence before our audio to cut it to its beat: its frame k ends that much before ours.
        if (m.session.audio_start_ms != null) before = Math.floor(-m.session.audio_start_ms / 1000 / PERIOD) * PERIOD;
      } else if (m.type === "response.output_audio.delta") {
        sound.play(unb64(m.delta), RATE);
        const k = heard++;
        if (k >= sent.length) return;
        const was = (performance.now() - sent[k]) / 1000 + before;
        if (!live && was > PERIOD) return;  // ringing: the model reads who it is
        live = true;
        behind.push(was); if (behind.length > 25) behind.shift();
        const median = [...behind].sort((a, b) => a - b)[behind.length >> 1];
        reading(`<b>${Math.round(median * 1000)} ms</b> microphone to speaker, through your own connection`);
      } else if (m.type === "response.output_audio_transcript.delta") {
        text = (text + m.delta).slice(-400);
        const tail = text.replace(/\s+/g, " ").slice(-130);
        $("said").textContent = tail.length < 130 ? tail : "…" + tail.slice(tail.indexOf(" ") + 1);
      } else if (m.type === "error") { stop(); reading(m.error.message, true); }
      else if (m.type === "response.done") stop();
    };
    ws.onclose = () => { if (on) stop(); };
  }

  function stop() {
    on = live = false;
    if (ws && ws.readyState === 1) { ws.send(JSON.stringify({ type: "input_audio_buffer.commit" })); ws.close(); }
    if (mic) mic.getTracks().forEach((t) => t.stop());
    sound.close();
    ws = mic = null; micLevel = 0;
    $("callBtn").textContent = "Call"; $("callBtn").dataset.on = false; $("you").setAttribute("aria-label", "Call");
    reading("&nbsp;");
  }

  async function toggle() {
    if (on) return stop();
    on = true; text = ""; sent = []; heard = 0; before = 0; behind = [];
    $("said").textContent = "";
    $("callBtn").textContent = "Hang up"; $("callBtn").dataset.on = true; $("you").setAttribute("aria-label", "Hang up");
    reading("Ringing");
    try { await start(); } catch (err) {
      stop();
      reading(err.name === "NotAllowedError" || !navigator.mediaDevices
        ? "No microphone. A browser gives one only on localhost or over HTTPS." : String(err.message || err), true);
    }
  }
  $("callBtn").onclick = $("you").onclick = toggle;
  $("whoBtn").onclick = () => {
    const open = $("who").hidden;
    $("who").hidden = !open; $("whoBtn").setAttribute("aria-expanded", open);
  };

  // You: the same disc as everyone in the room, large.  It is as large as the model is loud; the ring is you.
  let c = colors(), level = 0, ring = 0;
  window.matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => { c = colors(); });
  canvas($("youCanvas"), (g, w, h, t) => {
    const r = Math.min(w, h) / 2 - 8, target = on ? sound.level() : 0.34 + 0.03 * Math.sin(t * 1.6);
    level += (target - level) * (target > level ? 0.45 : 0.12);
    ring += (micLevel - ring) * 0.3;
    voice(g, w / 2, h / 2, r * 0.92, level, on && !live ? "opening" : "live", c, t);
    if (on) {
      g.strokeStyle = c.accent; g.globalAlpha = 0.35 + 0.65 * ring; g.lineWidth = 1.5 + 5 * ring;
      g.beginPath(); g.arc(w / 2, h / 2, r, 0, TAU); g.stroke(); g.globalAlpha = 1;
    }
  });

  return () => ({ live });
}
