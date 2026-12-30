import { afterAll } from "vitest";

// Taken now, because a test can replace the timers.
const { setTimeout } = globalThis;
const nextTimer = () => new Promise<void>((done) => { setTimeout(done); });

/**
 * A spec's cleanup closes its dialogs. Radix then runs `onCloseAutoFocus` in a
 * timer, and `restoreFocus` places focus in a second one. Let both run while the
 * page still exists.
 */
afterAll(async () => {
  await nextTimer();
  await nextTimer();
});
