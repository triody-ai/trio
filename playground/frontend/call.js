// A call: the microphone up, the model's voice down, both at once.
//
// Over WebRTC (/v1/realtime/calls) when the server takes it and a way over UDP is found: a packet the network
// loses is lost, and does not hold up the ones after it, and the browser's own jitter buffer, loss concealment
// and echo canceller do what they are for.  Over the WebSocket (/v1/realtime) when not: TCP, which on a long
// path holds everything back for one lost packet.  The page says which it is, and why.

import { b64, player, unb64 } from "./audio.js";
import { canvas, colors, voice, TAU } from "./voice.js";

const $ = (id) => document.getElementById(id);
// What a call sends and hears, until the line says otherwise (`session.created`): PCM16 at 24 kHz, 80 ms a frame.
const RATE = 24000, FRAME = 1920;
// How long the browser looks for its own addresses, and then for a way to the server, before the call goes
// over the WebSocket instead.
const GATHER_MS = 1500, CONNECT_MS = 6000;
// The STUN servers the browser finds its public address through: the playground's to say (--ice-server).
const ICE = fetch("/playground/ice").then((r) => (r.ok ? r.json() : [])).catch(() => []);

// The worklet hands a frame's samples of float at a time; here they become PCM16 and go up as a frame.
const worklet = (FRAME) => `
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

// Resolves when `pc` has gathered its candidates, or after `ms`: what it has by then is what it offers.
const gathered = (pc, ms) => new Promise((done) => {
  if (pc.iceGatheringState === "complete") return done();
  pc.addEventListener("icegatheringstatechange", () => pc.iceGatheringState === "complete" && done());
  setTimeout(done, ms);
});

// Resolves when `pc` is connected; fails when it cannot be, or is not within `ms`.
const connected = (pc, ms) => new Promise((done, fail) => {
  const look = () => {
    if (pc.connectionState === "connected") done();
    else if (pc.connectionState === "failed" || pc.connectionState === "closed") fail(new Error("no way over UDP"));
  };
  pc.addEventListener("connectionstatechange", look);
  setTimeout(() => fail(new Error("no way over UDP")), ms);
  look();
});

class NoWebRTC extends Error {}

export function call(model) {
  const sound = player({ sampleRate: RATE });
  let line = null, mic = null, micMeter = null, on = false, live = false, text = "", over = "";

  for (const v of model.voices?.length ? model.voices : ["NATF2"]) {
    const o = document.createElement("option"); o.textContent = o.value = v; $("voice").append(o);
  }
  $("call").hidden = false;
  // A model that is who its checkpoint is (Moshi) is told nothing: no role to write.
  const told = model.instructions !== false;
  $("role").hidden = $("role").labels[0].hidden = !told;

  const reading = (html, bad = false) => { $("callReading").innerHTML = html; $("callReading").classList.toggle("late", bad); };
  const who = () => ({ voice: $("voice").value, ...(told ? { instructions: $("role").value } : {}) });

  // What the server says, on either wire.  `heard` takes the model's voice when it comes as events.
  function said(m, heard) {
    // A model that stops speaking when asked says so as its line opens: the page has a button for it.
    if (m.type === "session.created") $("hush").hidden = !m.session.cancel;
    else if (m.type === "session.updated") {
      if (m.session.voice && !live) { live = true; reading(over); }  // picked up
    } else if (m.type === "response.output_audio.delta") heard?.(unb64(m.delta));
    else if (m.type === "response.output_audio_transcript.delta") {
      text = (text + m.delta).slice(-400);
      const tail = text.replace(/\s+/g, " ").slice(-130);
      $("said").textContent = tail.length < 130 ? tail : "…" + tail.slice(tail.indexOf(" ") + 1);
    } else if (m.type === "error") { stop(); reading(m.error.message, true); }
    else if (m.type === "response.done") stop();
  }

  // Over WebRTC: the microphone is a track, the voice a track the browser plays, the events on a data channel.
  async function viaWebRTC() {
    const pc = new RTCPeerConnection({ iceServers: await ICE });
    line = { close: () => pc.close(), say: () => {} };
    mic.getTracks().forEach((t) => pc.addTrack(t, mic));
    const events = pc.createDataChannel("oai-events");
    events.onopen = () => events.send(JSON.stringify({ type: "session.update", session: who() }));
    events.onmessage = (e) => said(JSON.parse(e.data));
    events.onclose = () => { if (on && line?.pc === pc) stop(); };
    const out = new Audio();
    out.autoplay = true;
    pc.ontrack = (e) => {
      const stream = e.streams[0] || new MediaStream([e.track]);
      out.srcObject = stream;
      sound.watch(stream);
    };
    await pc.setLocalDescription(await pc.createOffer());
    await gathered(pc, GATHER_MS);  // the server does not trickle, and is offered what was found by then
    const r = await fetch("/v1/realtime/calls", {
      method: "POST", headers: { "Content-Type": "application/sdp" }, body: pc.localDescription.sdp,
    });
    if (!r.ok) {
      pc.close();
      const why = await r.json().then((b) => b.error.message, () => `${r.status}`);
      // A server without WebRTC (or before it) is called the other way; one that refused the call is not.
      if (r.status === 404 || r.status === 501) throw new NoWebRTC(why);
      throw new Error(why);
    }
    await pc.setRemoteDescription({ type: "answer", sdp: await r.text() });
    try { await connected(pc, CONNECT_MS); } catch (err) { pc.close(); throw new NoWebRTC(err.message); }
    line = { pc, close: () => { out.srcObject = null; pc.close(); }, say: (m) => events.send(JSON.stringify(m)) };
    over = "WebRTC";
    watchStats(pc);
  }

  // What the browser measures of the call: the way there and back, what its jitter buffer holds, what was lost.
  async function watchStats(pc) {
    let was = null;
    while (on && line?.pc === pc) {
      await new Promise((r) => setTimeout(r, 1000));
      if (!on || line?.pc !== pc) return;
      const stats = await pc.getStats();
      let rtt = null, relayed = false, inbound = null;
      stats.forEach((s) => {
        if (s.type === "candidate-pair" && s.state === "succeeded" && s.nominated) {
          rtt = s.currentRoundTripTime;
          relayed = stats.get(s.localCandidateId)?.candidateType === "relay" || stats.get(s.remoteCandidateId)?.candidateType === "relay";
        }
        if (s.type === "inbound-rtp" && s.kind === "audio") inbound = s;
      });
      if (!inbound) continue;
      const now = { held: inbound.jitterBufferDelay, emitted: inbound.jitterBufferEmittedCount, lost: inbound.packetsLost, got: inbound.packetsReceived };
      if (was && live) {
        const held = (now.held - was.held) / Math.max(1, now.emitted - was.emitted);
        const lost = (now.lost - was.lost) / Math.max(1, now.lost - was.lost + now.got - was.got);
        over = `WebRTC${relayed ? " through a relay" : ""}`;
        reading(
          (rtt != null ? `<b>${Math.round(rtt * 1000)} ms</b> there and back · ` : "") +
          `${Math.round(held * 1000)} ms held to ride out jitter` +
          (lost > 0.001 ? ` · ${(lost * 100).toFixed(1)}% lost` : "") + ` · ${over}`,
        );
      }
      was = now;
    }
  }

  // Over the WebSocket: the microphone in frames of PCM, the voice back in events, played here.  The line
  // says first what it hears at and how much of it a frame is, and what it speaks at; the microphone is heard
  // in a context of that rate, which need not be the one the voice is played in.
  async function viaWebSocket(why) {
    const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/v1/realtime");
    const created = await new Promise((done, fail) => {
      ws.onmessage = (e) => done(JSON.parse(e.data).session || {});
      ws.onerror = ws.onclose = () => fail(new Error("the line did not open"));
    });
    const rate = created.input_audio?.rate || RATE, frame = created.input_audio?.frame || FRAME;
    const spoken = created.output_audio?.rate || RATE, period = frame / rate;
    // A frame of the voice for every frame of microphone, or not: only then is one the answer to the other.
    const paced = rate === spoken;
    const ctx = new AudioContext({ sampleRate: rate });
    await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([worklet(frame)], { type: "application/javascript" })));
    const frames = new AudioWorkletNode(ctx, "frames");
    ctx.createMediaStreamSource(mic).connect(frames);
    line = {
      ws,
      close: () => {
        if (ws.readyState === 1) { ws.send(JSON.stringify({ type: "input_audio_buffer.commit" })); ws.close(); }
        ctx.close();
      },
      say: (m) => ws.readyState === 1 && ws.send(JSON.stringify(m)),
    };
    $("hush").hidden = !created.cancel;
    over = `WebSocket: ${why}. Over a long way it may stutter`;
    let sent = [], heard = 0, before = 0, behind = [];
    ws.send(JSON.stringify({ type: "session.update", session: who() }));
    frames.port.onmessage = (e) => {
      if (ws.readyState !== 1) return;
      const f = e.data, pcm = new Int16Array(f.length);
      for (let i = 0; i < f.length; i++) pcm[i] = Math.max(-32768, Math.min(32767, Math.round(f[i] * 32767)));
      sent.push(performance.now());  // frame k of the microphone was given now: frame k of the voice is due
      ws.send(JSON.stringify({ type: "input_audio_buffer.append", audio: b64(new Uint8Array(pcm.buffer)) }));
    };
    ws.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.type === "session.updated") {
        // The server takes every call's frame on one beat and says when ours wait for it: start them that much later.
        if (m.session.frame_early_ms) frames.port.postMessage(Math.round(m.session.frame_early_ms * rate / 1000));
        // It put silence before our audio to cut it to its beat: its frame k ends that much before ours.
        if (m.session.audio_start_ms != null) before = Math.floor(-m.session.audio_start_ms / 1000 / period) * period;
      }
      said(m, (pcm) => {
        sound.play(pcm, spoken);
        const k = heard++;
        if (!paced) { if (live) reading(over); return; }
        if (k >= sent.length) return;
        const was = (performance.now() - sent[k]) / 1000 + before;
        behind.push(was); if (behind.length > 25) behind.shift();
        const median = [...behind].sort((a, b) => a - b)[behind.length >> 1];
        if (live) reading(`<b>${Math.round(median * 1000)} ms</b> microphone to speaker · ${over}`);
      });
    };
    ws.onclose = () => { if (on && line?.ws === ws) stop(); };
  }

  async function start() {
    const ctx = sound.open();
    // With the camera: a video track beside the microphone's, which a model that sees is shown a frame a second of
    // (over WebRTC; a model that does not see lets it go).
    const camera = $("camera").checked ? { width: 640, height: 480, frameRate: 5 } : false;
    mic = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true }, video: camera,
    });
    micMeter = ctx.createAnalyser();
    micMeter.fftSize = 512;
    ctx.createMediaStreamSource(mic).connect(micMeter);
    try {
      await viaWebRTC();
    } catch (err) {
      if (!(err instanceof NoWebRTC) || !on) throw err;
      await viaWebSocket(err.message);
    }
  }

  function stop() {
    on = live = false;
    if (line) line.close();
    if (mic) mic.getTracks().forEach((t) => t.stop());
    sound.close();
    line = mic = micMeter = null;
    $("callBtn").textContent = "Call"; $("callBtn").dataset.on = false; $("you").setAttribute("aria-label", "Call");
    $("hush").hidden = true;
    reading("&nbsp;");
  }

  async function toggle() {
    if (on) return stop();
    on = true; text = ""; over = "";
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
  // The model is asked to end what it is saying: it does within the second, and listens.
  $("hush").onclick = () => line?.say?.({ type: "response.cancel" });
  $("whoBtn").onclick = () => {
    const open = $("who").hidden;
    $("who").hidden = !open; $("whoBtn").setAttribute("aria-expanded", open);
  };

  // You: the same disc as everyone in the room, large.  It is as large as the model is loud; the ring is you.
  let c = colors(), level = 0, ring = 0;
  const heard = new Float32Array(512);
  const micLevel = () => {
    if (!micMeter) return 0;
    micMeter.getFloatTimeDomainData(heard);
    let most = 0;
    for (let i = 0; i < heard.length; i++) most = Math.max(most, Math.abs(heard[i]));
    return Math.min(1, most * 3);
  };
  window.matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => { c = colors(); });
  canvas($("youCanvas"), (g, w, h, t) => {
    const r = Math.min(w, h) / 2 - 8, target = on ? sound.level() : 0.34 + 0.03 * Math.sin(t * 1.6);
    level += (target - level) * (target > level ? 0.45 : 0.12);
    ring += (micLevel() - ring) * 0.3;
    voice(g, w / 2, h / 2, r * 0.92, level, on && !live ? "opening" : "live", c, t);
    if (on) {
      g.strokeStyle = c.accent; g.globalAlpha = 0.35 + 0.65 * ring; g.lineWidth = 1.5 + 5 * ring;
      g.beginPath(); g.arc(w / 2, h / 2, r, 0, TAU); g.stroke(); g.globalAlpha = 1;
    }
  });

  return () => ({ live });
}
