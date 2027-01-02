import { useEffect, useRef } from "react";
import { prefersReducedMotion } from "@/lib/scroll";

function scrollToSection(id: string, instant = false) {
  const el = document.getElementById(id);
  if (!el) return;

  // Calculate target position manually to avoid scrollIntoView inconsistencies
  // with scroll-margin-top during concurrent re-renders
  const rect = el.getBoundingClientRect();
  const scrollMarginTop =
    parseFloat(getComputedStyle(el).scrollMarginTop) || 0;
  const targetY = window.scrollY + rect.top - scrollMarginTop;

  window.scrollTo({
    top: targetY,
    behavior: instant || prefersReducedMotion() ? "auto" : "smooth",
  });
}

/**
 * Scrolls to the URL hash on load (instantly) and on hash changes (smoothly).
 * `onDeepLink` runs for every hash that names an element on the page. Must be
 * stable.
 */
export function useDeepLinkSettle(onDeepLink: () => void) {
  const pendingHashRef = useRef<string | null>(null);

  useEffect(() => {
    // A deep link stays "pending" until the reader takes over (wheel, touch,
    // keys) or a few seconds pass; while pending, layout shifts from the lazy
    // metrics re-scroll to the target so the link never lands short.
    let settleTimer = 0;
    const release = () => {
      pendingHashRef.current = null;
      window.clearInterval(settleTimer);
    };
    // Re-check the target while pending; cheap, and independent of
    // ResizeObserver timing in throttled or background tabs.
    const settle = () => {
      const pending = pendingHashRef.current;
      if (!pending) return;
      const el = document.getElementById(pending);
      if (!el) return;
      const margin = parseFloat(getComputedStyle(el).scrollMarginTop) || 0;
      if (Math.abs(el.getBoundingClientRect().top - margin) > 2) {
        scrollToSection(pending, true);
      }
    };
    // The initial deep link jumps; later hash changes (TOC clicks) animate.
    const syncFromHash = (instant = false) => {
      let id: string;
      try {
        id = decodeURIComponent(window.location.hash.replace(/^#/, ""));
      } catch {
        return;
      }
      if (!id || !document.getElementById(id)) return;
      pendingHashRef.current = id;
      window.clearTimeout(releaseTimer);
      window.clearInterval(settleTimer);
      releaseTimer = window.setTimeout(release, 6000);
      // Only the initial jump settles; a smooth TOC scroll must not be cut short.
      if (instant) settleTimer = window.setInterval(settle, 250);
      onDeepLink();
      scrollToSection(id, instant);
    };
    const onHashChange = () => syncFromHash();

    let releaseTimer = 0;
    const timer = window.setTimeout(() => syncFromHash(true), 0);
    const inputEvents = ["wheel", "touchstart", "keydown", "pointerdown"] as const;

    window.addEventListener("hashchange", onHashChange);
    inputEvents.forEach((name) =>
      window.addEventListener(name, release, { passive: true }),
    );
    return () => {
      window.clearTimeout(timer);
      window.clearTimeout(releaseTimer);
      window.clearInterval(settleTimer);
      window.removeEventListener("hashchange", onHashChange);
      inputEvents.forEach((name) => window.removeEventListener(name, release));
    };
  }, [onDeepLink]);
}
