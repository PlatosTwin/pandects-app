/**
 * Runs `callback` when the browser is idle, or after `timeout` ms at the
 * latest. Pass null to skip the deadline. Browsers without requestIdleCallback
 * run it after `fallbackDelay` ms. Returns a function that cancels the call.
 */
export function scheduleWhenBrowserIdle(
  callback: () => void,
  timeout: number | null = 1500,
  fallbackDelay = Math.min(timeout ?? 400, 400),
) {
  if (typeof window === "undefined") {
    return () => undefined;
  }

  if ("requestIdleCallback" in window) {
    const idleId = timeout === null
      ? window.requestIdleCallback(callback)
      : window.requestIdleCallback(callback, { timeout });
    return () => {
      window.cancelIdleCallback(idleId);
    };
  }

  const timeoutId = globalThis.setTimeout(callback, fallbackDelay);
  return () => {
    globalThis.clearTimeout(timeoutId);
  };
}
