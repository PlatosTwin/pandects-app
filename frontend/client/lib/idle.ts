/**
 * Runs `callback` when the browser is idle, or after `timeout` ms at the
 * latest. Where requestIdleCallback is missing (Safari), it runs after
 * `fallbackDelay` ms. Returns a function that cancels the call.
 */
export function scheduleWhenBrowserIdle(
  callback: () => void,
  timeout = 1500,
  fallbackDelay = Math.min(timeout, 400),
) {
  if (typeof window === "undefined") {
    return () => undefined;
  }

  if ("requestIdleCallback" in window) {
    const idleId = window.requestIdleCallback(callback, { timeout });
    return () => {
      window.cancelIdleCallback(idleId);
    };
  }

  const timeoutId = globalThis.setTimeout(callback, fallbackDelay);
  return () => {
    globalThis.clearTimeout(timeoutId);
  };
}
