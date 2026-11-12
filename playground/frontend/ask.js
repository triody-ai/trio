// Every model but a full-duplex one: something asked, something made.  What the server makes decides which:
// a conversation, one that answers aloud, speech, an image, a video.

import { player, unb64 } from "./audio.js";

const $ = (id) => document.getElementById(id);
const state = (text, cls = "") => { $("state").textContent = text; $("state").className = cls; };
const post = (path, body, signal) => fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
const read = (file, how) => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = no; r[how](file); });

export async function refused(r) {  // an answer that is not a 2xx: its message, whatever shape the error has
  const text = await r.text();
  try { const e = JSON.parse(text).error; return e.message || e; } catch { return text || r.statusText; }
}

export function ask(model) {
  const sound = player();
  const say = (cls, text = "") => { const p = document.createElement("p"); p.className = "turn " + cls; p.textContent = text; $("out").append(p); return p; };
  const down = () => { $("out").scrollTop = $("out").scrollHeight; };

  // ----- chat: text as it is written; with a voice, the answer spoken as it is -----
  const messages = [];
  async function chat(signal) {
    const text = $("prompt").value.trim(), file = $("file").files[0];
    if (!text && !file) return;
    let content = text;
    if (file) {
      const part = file.type.startsWith("image/")
        ? { type: "image_url", image_url: { url: await read(file, "readAsDataURL") } }
        : { type: "input_audio", input_audio: { data: (await read(file, "readAsDataURL")).split(",")[1], format: "wav" } };
      content = [part, ...(text ? [{ type: "text", text }] : [])];
    }
    messages.push({ role: "user", content });
    const asked = say("user", (file ? `[${file.name}] ` : "") + text);
    $("prompt").value = ""; $("file").value = ""; grow(); down();
    const voice = $("askVoice").value, body = { messages, stream: true };
    if (voice) Object.assign(body, { modalities: ["text", "audio"], audio: { voice, format: "wav" } });
    const r = await post("/v1/chat/completions", body, signal);
    if (!r.ok) { messages.pop(); asked.remove(); $("prompt").value = text; throw new Error(await refused(r)); }
    const p = say("assistant"), reader = r.body.getReader(), decoder = new TextDecoder();
    let pending = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      pending += decoder.decode(value, { stream: true });
      const lines = pending.split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data: ") || line === "data: [DONE]") continue;
        const delta = JSON.parse(line.slice(6)).choices[0].delta;
        p.textContent += delta.content || delta.audio?.transcript || "";
        if (delta.audio?.data) {  // a wav of its own a chunk: its rate is in its header, its samples after it
          const wav = unb64(delta.audio.data);
          sound.play(wav.subarray(44), new DataView(wav.buffer).getUint32(24, true));
        }
      }
      down();
    }
    messages.push({ role: "assistant", content: p.textContent });
  }

  // ----- speech: the words, heard as they are made -----
  async function speech(signal) {
    const r = await post("/v1/audio/speech", { input: $("prompt").value, voice: $("voiceName").value || "tara", response_format: "pcm" }, signal);
    if (!r.ok) throw new Error(await refused(r));
    const reader = r.body.getReader();
    let odd = new Uint8Array(0);
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      const all = new Uint8Array(odd.length + value.length);  // a sample may be cut in two by a chunk's edge
      all.set(odd); all.set(value, odd.length);
      sound.play(all.slice(0, all.length & ~1), 24000);
      odd = all.slice(all.length & ~1);
    }
  }

  // ----- an image -----
  async function image() {
    const r = await post("/v1/images/generations", { prompt: $("prompt").value.trim() });
    if (!r.ok) throw new Error(await refused(r));
    const img = new Image();
    img.src = "data:image/png;base64," + (await r.json()).data[0].b64_json;
    $("out").replaceChildren(img);
  }

  // ----- a video: it plays from its first clip, while the rest is made -----
  async function video(signal) {
    const r = await post("/v1/videos", { prompt: $("prompt").value, seconds: Number($("seconds").value) }, signal);
    if (!r.ok) throw new Error(await refused(r));
    const made = await r.json(), v = document.createElement("video");
    v.controls = v.autoplay = true; v.src = `/v1/videos/${made.id}/content`;
    $("out").replaceChildren(v);
    signal.addEventListener("abort", () => fetch(`/v1/videos/${made.id}`, { method: "DELETE" }));
    for (;;) {
      const now = await (await fetch(`/v1/videos/${made.id}`, { signal })).json();
      if (now.status === "failed") throw new Error(now.error?.message || "failed");
      if (now.status !== "queued" && now.status !== "in_progress") return;
      state(`${now.progress}%`, "live");
      await new Promise((ok) => setTimeout(ok, 1000));
    }
  }

  const MODES = {
    video: { title: "Describe a video. Watch it arrive.", label: "What happens in it, and what it sounds like", go: "Make it", run: video, show: ["secondsBox"],
             prompt: "A lighthouse at dusk, waves breaking below, a foghorn in the distance." },
    image: { title: "Name a class. See it.", label: "An ImageNet class, 0 to 999", go: "Draw it", run: image, show: [], prompt: "207" },
    speech: { title: "Give it words. Hear them.", label: "What to say", go: "Say it", run: speech, show: ["voiceBox"],
              prompt: "The lighthouse keeper found a bottle on the rocks, and in it a letter with his own name." },
    chat: { title: "Ask it.", label: "Enter to send, Shift Enter for a new line", go: "Send", run: chat, show: [], prompt: "" },
  };

  const made = model.pipelines || [];
  const mode = MODES[["video", "image", "speech"].find((k) => made.includes(k)) || "chat"];
  mode.show.forEach((id) => { $(id).hidden = false; });
  if (mode === MODES.chat && made.includes("omni")) {  // an omni model: the answer in a voice, or in text alone
    mode.title = "Ask it. Hear it answer.";
    for (const v of [...(model.voices || []), ""]) { const o = document.createElement("option"); o.value = v; o.textContent = v || "Text only"; $("askVoice").append(o); }
    $("voiceBox").hidden = false;
  }
  if (mode === MODES.speech) { $("askVoice").hidden = true; $("voiceName").hidden = false; $("voiceName").type = "text"; $("voiceName").value = (model.voices || [])[0] || "tara"; }
  const takes = (model.inputs || []).filter((k) => k !== "text");
  if (mode === MODES.chat && takes.length) {
    $("fileBox").hidden = false; $("fileLabel").textContent = "Attach " + takes.map((k) => k === "audio" ? "a WAV" : "a picture").join(" or ");
    $("file").accept = takes.map((k) => k === "audio" ? ".wav,audio/wav" : "image/*").join(",");
  }
  $("title").textContent = mode.title; $("promptLabel").textContent = mode.label; $("prompt").value = mode.prompt;
  $("go").textContent = mode.go; $("go").disabled = false;
  $("ask").hidden = false;

  const grow = () => { $("prompt").style.height = "auto"; $("prompt").style.height = $("prompt").scrollHeight + "px"; };
  let running = null;
  async function go(e) {
    e?.preventDefault();
    if (running) return running.abort();
    running = new AbortController();
    sound.open();
    $("go").textContent = "Stop"; $("go").dataset.on = true; state("", "live");
    try { await mode.run(running.signal); state(""); }
    catch (err) { state(err.name === "AbortError" ? "" : err.message, "bad"); }
    running = null; $("go").textContent = mode.go; $("go").dataset.on = false;
  }
  $("composer").onsubmit = go;
  $("prompt").oninput = grow;
  $("prompt").onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) go(e); };
  grow();
  $("prompt").focus();

  return () => ({ live: !!running });
}
