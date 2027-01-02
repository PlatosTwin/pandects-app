import { useCallback, useEffect, useRef } from "react";

/**
 * Whose focus a jump may take. `move`: the control that started the jump, or
 * nobody. `idle`: only nobody, for an arrival the reader did not start here.
 * `keep`: none, for controls that are used again and again.
 */
export type JumpFocus = "move" | "idle" | "keep";

function isIdle(element: Element | null) {
  return !element || element === document.body || element.id === "main-content";
}

/**
 * Focus text, also when it is not a control, without a new tab stop and without
 * scrolling. Browsers outline what a script focuses when nothing had focus
 * before, so `outlined` says whether the reader is on the keyboard.
 */
export function focusInText(element: HTMLElement, outlined = true) {
  if (!outlined) element.style.outline = "none";
  element.focus({ preventScroll: true });
  const plain = document.activeElement !== element;
  const reset = () => {
    if (plain) element.removeAttribute("tabindex");
    element.style.removeProperty("outline");
  };
  if (plain) {
    element.tabIndex = -1;
    element.focus({ preventScroll: true });
  }
  if (document.activeElement !== element) {
    reset();
    return false;
  }
  element.addEventListener("blur", reset, { once: true });
  return true;
}

/** Moves keyboard focus to where a jump lands, unless the reader has moved on. */
export function useJumpFocus() {
  const wish = useRef<{
    from: Element | null;
    target: HTMLElement | null;
    outlined: boolean;
  } | null>(null);
  const landed = useRef<HTMLElement | null>(null);

  const start = useCallback((focus: JumpFocus) => {
    const from = focus === "move" ? document.activeElement : null;
    wish.current = focus === "keep" ? null : {
      from,
      target: null,
      outlined: !!from?.matches(":focus-visible"),
    };
  }, []);

  const land = useCallback((target: Element) => {
    if (!wish.current || !(target instanceof HTMLElement)) return;
    wish.current.target = target;
    const active = document.activeElement;
    // A second jump can follow the first, as when a hash resolves after the focus section.
    if (active !== wish.current.from && active !== landed.current && !isIdle(active)) return;
    if (focusInText(target, wish.current.outlined)) landed.current = target;
  }, []);

  /**
   * For `onCloseAutoFocus`: a sheet or popover holds focus until it closes, and
   * then returns it to its button. After a jump, focus belongs to the target.
   */
  const claim = useCallback((event: Event) => {
    if (!wish.current) return false;
    event.preventDefault();
    wish.current.from = document.activeElement;
    if (wish.current.target?.isConnected) land(wish.current.target);
    return true;
  }, [land]);

  /** Focus is still where the last jump put it. */
  const holds = useCallback(
    () => landed.current !== null && document.activeElement === landed.current,
    [],
  );

  // A folded target may take several frames to open. Any new input wins. A
  // screen reader can click without a key or a pointer.
  useEffect(() => {
    const inputs = ["keydown", "pointerdown", "click"];
    const cancel = () => { wish.current = null; };
    for (const type of inputs) window.addEventListener(type, cancel, true);
    return () => {
      for (const type of inputs) window.removeEventListener(type, cancel, true);
    };
  }, []);

  return { start, land, claim, holds };
}
