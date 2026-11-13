// A voice: a session, drawn.  The page has one shape, a disc that is as large as its session is loud, and
// everything on it is that shape: yours, large, and everyone else's, small.

export const TAU = 2 * Math.PI;

export function colors() {
  const s = getComputedStyle(document.documentElement), v = (name) => s.getPropertyValue(name).trim();
  return { ink: v("--ink"), mute: v("--mute"), faint: v("--faint"), accent: v("--accent"), late: v("--late") };
}

// A canvas that is as sharp as its screen.  `draw(g, w, h, t)` is called every frame, in CSS pixels.
export function canvas(el, draw) {
  const g = el.getContext("2d");
  let w = 0, h = 0;
  const fit = () => {
    const r = el.getBoundingClientRect(), d = window.devicePixelRatio || 1;
    w = r.width; h = r.height;
    el.width = Math.round(w * d); el.height = Math.round(h * d);
    g.setTransform(d, 0, 0, d, 0, 0);
  };
  new ResizeObserver(fit).observe(el);
  fit();
  const still = window.matchMedia("(prefers-reduced-motion: reduce)");
  const frame = (ms) => {
    g.clearRect(0, 0, w, h);
    draw(g, w, h, still.matches ? 0 : ms / 1000);
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

// `r` is the room the voice has; `level` 0 to 1; `state` waiting, opening, live, late or refused.
export function voice(g, x, y, r, level, state, c, t, seed = 0) {
  if (state === "live" || state === "late") {
    g.globalAlpha = state === "late" ? 0.3 : 1;  // it missed its time within the last second: it fades, and comes back
    g.fillStyle = c.ink;
    g.beginPath(); g.arc(x, y, r * (0.3 + 0.7 * level), 0, TAU); g.fill();
  } else {
    // Ringing: a ring that waits.  An empty seat, or a call not taken: the same ring, still and faint.
    g.globalAlpha = state === "opening" ? 0.38 + 0.22 * Math.sin(t * 3.2 + seed) : 0.55;
    g.strokeStyle = state === "opening" ? c.mute : c.faint;
    g.lineWidth = Math.max(1, r * 0.07);
    g.beginPath(); g.arc(x, y, r * 0.3, 0, TAU); g.stroke();
  }
  g.globalAlpha = 1;
}
