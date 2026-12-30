/** Room for the focus ring between a control and the bar beside it. */
const RING_GAP = 8;
/** A bar that slid away on a phone returns within this time after the page scrolls up. */
const SETTLE_MS = 300;

/** The sticky or fixed bar that covers `control` at this point, if the page can scroll them apart. */
function barAt(x: number, y: number, control: Element) {
  let node = document.elementFromPoint(x, y);
  // A tooltip or popover belongs to a control and closes on its own.
  if (!node || control.contains(node) || node.closest("[data-radix-popper-content-wrapper]")) return null;
  let bar: Element | null = null;
  for (; node && !node.contains(control); node = node.parentElement) {
    const { position, top, bottom } = getComputedStyle(node);
    if (position === "fixed" || (position === "sticky" && (top !== "auto" || bottom !== "auto"))) bar ??= node;
  }
  if (!bar) return null;
  // The page does not move a control in a fixed layer, or a bar and a control in one scroll box.
  for (let around: Element | null = control; around && around !== document.body; around = around.parentElement) {
    const { position, overflowY } = getComputedStyle(around);
    if (position === "fixed" || (around.contains(bar) && /auto|scroll/.test(overflowY))) return null;
  }
  return bar.getBoundingClientRect();
}

/** How far to scroll so that no bar covers `control`. Bars at both ends leave no room: 0. */
function distanceToClear(control: Element) {
  const box = control.getBoundingClientRect();
  const { innerWidth, innerHeight } = window;
  const right = Math.min(box.right, innerWidth) - 1;
  const left = Math.min(Math.max(box.left, 0) + 1, right);
  const first = Math.max(box.top, 0) + 1;
  const last = Math.min(box.bottom, innerHeight) - 1;
  const columns = [left, (left + right) / 2, right];
  let up = 0;
  let down = 0;
  // A floating bar can end above the bottom of the control, so test its middle too.
  for (const y of [first, (first + last) / 2, last]) {
    for (const x of columns) {
      const bar = barAt(x, y, control);
      if (!bar) continue;
      // Keep the far end of a tall control on the screen.
      if (bar.top < innerHeight - bar.bottom) {
        up = Math.min(up, Math.max(box.top - bar.bottom - RING_GAP, box.bottom - innerHeight));
      } else {
        down = Math.max(down, Math.min(box.bottom - bar.top + RING_GAP, box.top));
      }
    }
  }
  return up && down ? 0 : up + down;
}

/**
 * Scroll the page until no bar covers `control`. The next bar can lie behind the
 * first. Pass the returned direction to the next call: the page then never moves
 * back and forth when the control does not fit between two bars. Returns null
 * when the control does not move with the page, as in a sticky bar under a toast.
 */
export function scrollClearOfBars(control: Element, direction = 0): number | null {
  for (let bars = 0; bars < 4; bars += 1) {
    const top = distanceToClear(control);
    if (Math.abs(top) < 1 || top * direction < 0) break;
    const from = window.scrollY;
    const before = control.getBoundingClientRect().top;
    window.scrollBy({ top, behavior: "instant" });
    const scrolled = window.scrollY - from;
    if (!scrolled) break;
    if (Math.abs(control.getBoundingClientRect().top - before) < 1) {
      window.scrollBy({ top: -scrolled, behavior: "instant" });
      return null;
    }
    direction = Math.sign(top);
  }
  return direction;
}

/**
 * Keep the control that Tab reaches out from under the sticky bars. A browser
 * counts a control behind a bar as on the screen. This reads the real bars, so
 * it holds for any page and state. `scroll-padding` would need their heights and
 * would add to every `scroll-margin` and jump. Clicks and page code never start it.
 */
export function keepFocusClearOfBars() {
  let tabbed = false;
  let frame = 0;
  const onInput = (event: Event) => {
    tabbed = event instanceof KeyboardEvent && event.key === "Tab";
  };
  for (const type of ["keydown", "pointerdown", "wheel"]) {
    window.addEventListener(type, onInput, { capture: true, passive: true });
  }
  document.addEventListener("focusin", ({ target }) => {
    cancelAnimationFrame(frame);
    if (!tabbed || !(target instanceof Element)) return;
    const until = performance.now() + SETTLE_MS;
    let direction: number | null = 0;
    const check = () => {
      if (!tabbed || document.activeElement !== target || direction === null) return;
      direction = scrollClearOfBars(target, direction);
      if (performance.now() < until) frame = requestAnimationFrame(check);
    };
    frame = requestAnimationFrame(check);
  });
}
