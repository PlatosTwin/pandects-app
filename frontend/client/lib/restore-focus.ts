const DIALOG = '[role="dialog"], [role="alertdialog"]';

/**
 * Focus a control after the focused one was removed. Focus that moved elsewhere stays there,
 * and so does the page: the user can have scrolled on while a save ran.
 */
export function restoreFocus(find: () => HTMLElement | null | undefined) {
  setTimeout(() => {
    const active = document.activeElement;
    const target = find();
    if (!target) return;
    // An open dialog takes focus on its own box when the focused control inside it goes away.
    const lost = active === document.body || (active?.matches(DIALOG) && active.contains(target));
    if (lost) target.focus({ preventScroll: true });
  });
}

/**
 * A ref for a control, or a bar of controls, that goes away when it is used.
 * If it holds focus at that moment, focus goes to the element that `find` returns.
 * `find` runs while the control is still on the page.
 */
export function returnFocusTo(find: (removed: HTMLElement) => HTMLElement | null | undefined) {
  return (node: HTMLElement | null) => {
    if (!node) return;
    return () => {
      if (!node.contains(document.activeElement)) return;
      const target = find(node);
      restoreFocus(() => target);
    };
  };
}

/** The same, for a control in a row of buttons: focus goes to the next one, or else to the last one left. */
export const returnFocusToNeighbor = returnFocusTo((removed) => {
  for (let group = removed.parentElement; group; group = group.parentElement) {
    const others = Array.from(group.querySelectorAll("button")).filter((button) => button !== removed);
    if (others.length > 0) {
      return others.find((button) => removed.compareDocumentPosition(button) & Node.DOCUMENT_POSITION_FOLLOWING)
        ?? others[others.length - 1];
    }
  }
});
