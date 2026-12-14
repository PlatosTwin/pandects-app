export function scheduleWhenBrowserIdle(
  callback: () => void,
  timeout = 1500,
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

  const timeoutId = globalThis.setTimeout(callback, Math.min(timeout, 400));
  return () => {
    globalThis.clearTimeout(timeoutId);
  };
}
