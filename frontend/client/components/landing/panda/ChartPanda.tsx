import { startTransition, useEffect, useRef, useState, type ReactNode } from "react";
import { useMediaQuery } from "@/hooks/use-media-query";
import { readLocalStorage, writeLocalStorage } from "@/lib/storage";

const visitKey = "pandects.home.panda";
const desktop =
  "(min-width: 1024px) and (hover: hover) and (pointer: fine) and (prefers-reduced-motion: no-preference)";

// Nothing on the page depends on the panda. Even the storage check can wait.
function afterPageLoad(visit: () => void) {
  let cancelIdle: (() => void) | undefined;
  function schedule() {
    cancelIdle?.();
    cancelIdle = undefined;
    if (document.hidden || document.readyState !== "complete") return;
    if ("requestIdleCallback" in window) {
      // No timeout. A busy browser can skip this entirely.
      const id = window.requestIdleCallback(visit);
      cancelIdle = () => window.cancelIdleCallback(id);
    } else {
      const id = setTimeout(visit, 2500);
      cancelIdle = () => clearTimeout(id);
    }
  }
  if (document.readyState === "complete") schedule();
  else window.addEventListener("load", schedule, { once: true });
  document.addEventListener("visibilitychange", schedule);
  return () => {
    window.removeEventListener("load", schedule);
    document.removeEventListener("visibilitychange", schedule);
    cancelIdle?.();
  };
}

function recordVisit() {
  const saved = readLocalStorage(visitKey);
  const position = Number(saved);
  // Keep 15 distinct from no previous visit. Only a new browser gets a draw.
  const first = !Number.isInteger(position) || position < 1 || position > 15;
  const next = first ? 1 : (position % 15) + 1;
  writeLocalStorage(visitKey, String(next));
  if (readLocalStorage(visitKey) !== String(next)) return false;
  return first ? Math.random() < 1 / 7 : next === 15;
}

export function ChartPanda({ ready }: { ready: boolean }) {
  const eligible = useMediaQuery(desktop) && ready;
  const counted = useRef(false);
  const [panda, setPanda] = useState<ReactNode>(null);

  useEffect(() => {
    if (!eligible || counted.current || import.meta.env.VITE_DISABLE_PANDA_EASTER_EGG === "1") return;
    let cancelled = false;
    function visit() {
      if (cancelled || counted.current || document.hidden) return;
      counted.current = true;
      cancel();
      if (!recordVisit()) return;
      void import("./Panda")
        .then(({ Panda }) => {
          if (!cancelled) startTransition(() => setPanda(<Panda onFinish={() => setPanda(null)} />));
        })
        .catch(() => {
          // A stale or unavailable animation chunk must not interrupt the chart.
        });
    }
    const cancel = afterPageLoad(() => {
      if (cancelled || counted.current) return;
      // Serialize simultaneous tabs where the browser supports Web Locks.
      if (navigator.locks) void navigator.locks.request(visitKey, visit).catch(visit);
      else visit();
    });
    return () => {
      cancelled = true;
      cancel();
      setPanda(null);
    };
  }, [eligible]);

  return eligible ? panda : null;
}
