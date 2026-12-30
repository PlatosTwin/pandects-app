import { useLayoutEffect, useRef } from "react";

/**
 * Parts of the box turn `inert` or `disabled` while it loads, which drops focus
 * to the document. Give focus back when the load ends, unless it moved on. When
 * new content replaced the control, the box gets focus.
 */
export function useFocusThroughLoading<T extends HTMLElement>(loading: boolean) {
  const box = useRef<T>(null);
  const held = useRef<Element | null>(null);
  useLayoutEffect(() => {
    if (loading) {
      // The browser drops focus only when it next paints, so the control still has it here.
      const active = document.activeElement;
      held.current = box.current?.contains(active) ? active : null;
      return;
    }
    const control = held.current;
    held.current = null;
    if (!(control instanceof HTMLElement) || document.activeElement !== document.body) return;
    (control.isConnected ? control : box.current)?.focus({ preventScroll: true });
  }, [loading]);
  return box;
}
