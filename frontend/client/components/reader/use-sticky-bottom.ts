import { useEffect, useRef, useState } from "react";
import type { RefObject } from "react";

/** Site navigation bar height (Navigation.tsx `h-16`); the reader header pins below it. */
const SITE_NAV_HEIGHT = 64;

/**
 * Bottom edge, in viewport px, of the sticky reader header: where jumps land
 * and where the scroll-spy line sits. The ref copy is for scroll handlers that
 * must not wait for a render. `measureKey` re-measures when the header's
 * content changes.
 */
export function useStickyBottom(headerRef: RefObject<HTMLElement | null>, measureKey: unknown) {
  const [stickyBottom, setStickyBottom] = useState(SITE_NAV_HEIGHT + 48);
  const stickyBottomRef = useRef(stickyBottom);

  useEffect(() => {
    const element = headerRef.current;
    if (!element) return;
    const update = () => {
      // `top-16` is 4rem, which tracks the root font size.
      const stickyTop = parseFloat(window.getComputedStyle(element).top) || SITE_NAV_HEIGHT;
      const next = stickyTop + element.getBoundingClientRect().height;
      stickyBottomRef.current = next;
      setStickyBottom(next);
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(element);
    return () => observer.disconnect();
  }, [headerRef, measureKey]);

  return { stickyBottom, stickyBottomRef };
}
