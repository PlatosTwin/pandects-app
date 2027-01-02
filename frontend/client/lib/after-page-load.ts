import { scheduleWhenBrowserIdle } from "./idle";

// No deadline. A busy browser can skip optional artwork entirely.
export function afterPageLoad(visit: () => void) {
  const controller = new AbortController();
  const { signal } = controller;
  let cancelIdle: (() => void) | undefined;
  function schedule() {
    cancelIdle?.();
    cancelIdle = undefined;
    if (!document.hidden && document.readyState === "complete") {
      cancelIdle = scheduleWhenBrowserIdle(visit, null, 2500);
    }
  }
  window.addEventListener("load", schedule, { signal, once: true });
  document.addEventListener("visibilitychange", schedule, { signal });
  schedule();
  return () => {
    controller.abort();
    cancelIdle?.();
  };
}
