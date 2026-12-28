import { useCallback, useEffect, useState } from "react";
import type { RefObject } from "react";

/** Site navigation bar height (Navigation.tsx `h-16`); the reader header pins below it. */
const SITE_NAV_HEIGHT = 64;

/**
 * Bottom edge, in viewport px, of the sticky reader header: where jumps land
 * and where the scroll-spy line sits. A jump can run in the frame before
 * ResizeObserver reports a new breadcrumb or pin, so measure on demand too.
 */
export function useStickyBottom(headerRef: RefObject<HTMLElement | null>, measureKey: unknown) {
  const [stickyBottom, setStickyBottom] = useState(SITE_NAV_HEIGHT + 48);
  const measureBottom = useCallback(() => {
    const element = headerRef.current;
    if (!element) return SITE_NAV_HEIGHT + 48;
    // In landscape the site navigation scrolls away and the reader pins at 0.
    const top = parseFloat(window.getComputedStyle(element).top);
    const stickyTop = Number.isFinite(top) ? top : SITE_NAV_HEIGHT;
    return stickyTop + element.getBoundingClientRect().height;
  }, [headerRef]);

  useEffect(() => {
    const element = headerRef.current;
    if (!element) return;
    const update = () => setStickyBottom(measureBottom());
    update();
    const observer = new ResizeObserver(update);
    observer.observe(element);
    window.addEventListener("resize", update);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", update);
    };
  }, [headerRef, measureKey, measureBottom]);

  return { stickyBottom, measureBottom };
}
