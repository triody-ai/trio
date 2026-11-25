// The app's one clock.  It is the shell's, which stamps what the Mac hears and sees as it is captured; the
// kernel reads it by the difference from its own, taken when the shell says hello.

let ahead = 0

/** Seconds on the app's clock. */
export function now(): number {
  return performance.now() / 1000 + ahead
}

/** The shell's clock reads `shell` now. */
export function sync(shell: number): void {
  ahead = shell - performance.now() / 1000
}
