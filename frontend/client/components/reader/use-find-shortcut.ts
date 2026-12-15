import { useEffect } from "react";
import type { RefObject } from "react";

/**
 * Cmd+F (Ctrl+F elsewhere) opens the reader's find bar. A second press while
 * the find input has focus falls through to the browser's own find.
 */
export function useFindShortcut(
  inputRef: RefObject<HTMLInputElement | null>,
  openFind: () => void,
) {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (!(event.metaKey || event.ctrlKey) || event.altKey || event.shiftKey) return;
      if (event.key.toLowerCase() !== "f") return;
      if (document.activeElement === inputRef.current) return;
      event.preventDefault();
      openFind();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [inputRef, openFind]);
}
