// Sound out: PCM16 as it arrives, each piece right after the one before, and how loud what is playing is.

// What is played is held this long before it is heard, to begin with: a frame of the server's.  A piece that
// comes after its time leaves a gap, and the hold grows by what it was late by, up to `MOST`: a path that was
// late once will be again, and a gap every few seconds is worse than a voice a little later.
const LEAD = 0.08, MOST = 0.5;

export function player(options) {
  let ctx, meter, samples, at = 0, lead = LEAD, watched = null;
  const open = () => {
    if (!ctx) {
      ctx = new AudioContext(options);
      meter = ctx.createAnalyser();
      meter.fftSize = 512;
      meter.connect(ctx.destination);
      samples = new Float32Array(meter.fftSize);
    }
    if (ctx.state === "suspended") ctx.resume();
    return ctx;
  };
  return {
    open,
    // `pcm`: a Uint8Array of little-endian PCM16, mono, at `rate`.
    play(pcm, rate = 24000) {
      const n = pcm.length >> 1;
      if (!n) return;
      open();
      const f = new Float32Array(n), v = new DataView(pcm.buffer, pcm.byteOffset);
      for (let i = 0; i < n; i++) f[i] = v.getInt16(2 * i, true) / 32768;
      const buf = ctx.createBuffer(1, n, rate);
      buf.copyToChannel(f, 0);
      const s = ctx.createBufferSource();
      s.buffer = buf;
      s.connect(meter);
      const now = ctx.currentTime;
      if (at < now + 0.01) {  // the first piece, or one after a gap
        if (at) lead = Math.min(MOST, lead + (now - at) + 0.02);
        at = now + lead;
      }
      s.start(at);
      at += n / rate;
    },
    // A stream the browser plays itself (a WebRTC call's): only how loud it is is read here.
    watch(stream) {
      open();
      watched = ctx.createAnalyser();
      watched.fftSize = 512;
      ctx.createMediaStreamSource(stream).connect(watched);
    },
    level() {
      const m = watched || meter;
      if (!m) return 0;
      m.getFloatTimeDomainData(samples);
      let most = 0;
      for (let i = 0; i < samples.length; i++) most = Math.max(most, Math.abs(samples[i]));
      return Math.min(1, most * 2.4);
    },
    close() {
      if (ctx) ctx.close();
      ctx = meter = watched = null;
      at = 0; lead = LEAD;
    },
  };
}

export const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
export function b64(bytes) {
  let s = "";
  for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
  return btoa(s);
}
