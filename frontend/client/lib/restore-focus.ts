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
 * A ref for a control, or a group of controls, that can go away while it holds focus.
 * Focus then goes to the element that `find` returns. An open popover of the group counts
 * as part of it, although Radix puts the popover elsewhere in the document.
 * `find` runs while the control is still on the page.
 */
export function returnFocusTo(find: (removed: HTMLElement) => HTMLElement | null | undefined) {
  return (node: HTMLElement | null) => {
    if (!node) return;
    return () => {
      const popover = node.querySelector('[aria-haspopup="dialog"][aria-expanded="true"]');
      if (!popover && !node.contains(document.activeElement)) return;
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

/** The same: focus goes to the part of the page around the control, such as the search results or the main content. */
export const returnFocusToSection = returnFocusTo((removed) => removed.closest<HTMLElement>('[tabindex="-1"]'));
