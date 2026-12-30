import { useRef, type MouseEvent } from "react";

/**
 * Radix returns focus to the menu button when a menu closes. That is right for
 * Escape, but after a link to another page it takes focus away from that page.
 * Spread these props on the menu content.
 */
export function useFocusAfterVisit() {
  const visited = useRef(false);
  return {
    // The router prevents the default only when it opens the link in this tab.
    onClick: (event: MouseEvent) => {
      if (event.defaultPrevented) visited.current = true;
    },
    onCloseAutoFocus: (event: Event) => {
      if (!visited.current) return;
      visited.current = false;
      event.preventDefault();
      // The new page may already have placed focus, for example in a form field.
      const main = document.getElementById("main-content");
      if (main && !main.contains(document.activeElement)) main.focus({ preventScroll: true });
    },
  };
}
