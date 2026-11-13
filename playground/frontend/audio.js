// Sound out: PCM16 as it arrives, each piece right after the one before, and how loud what is playing is.

export function player(options) {
  let ctx, meter, samples, at = 0;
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
      if (at < ctx.currentTime + 0.01) at = ctx.currentTime + 0.08;  // the first piece, or after a gap: a frame of headroom
      s.start(at);
      at += n / rate;
    },
    level() {
      if (!meter) return 0;
      meter.getFloatTimeDomainData(samples);
      let most = 0;
      for (let i = 0; i < samples.length; i++) most = Math.max(most, Math.abs(samples[i]));
      return Math.min(1, most * 2.4);
    },
    close() {
      if (ctx) ctx.close();
      ctx = meter = null;
      at = 0;
    },
  };
}

export const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
export function b64(bytes) {
  let s = "";
  for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
  return btoa(s);
}
