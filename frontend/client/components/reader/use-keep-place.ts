import { useCallback, useEffect, useLayoutEffect, useRef, type RefObject } from "react";
import { READER_JUMP_GAP } from "@/lib/scroll";
import { edgeOfBody, locatePoint, wordsAtLine, type ReaderPlace } from "./reader-place";

/** How often the place is read while the text scrolls. */
const READ_MS = 100;
/** A new width renders in several steps. The text holds still until this long after the last one. */
const SETTLE_MS = 500;
const INPUTS = ["pointerdown", "touchstart", "wheel", "keydown"];

interface UseKeepPlaceOptions {
  contentRef: RefObject<HTMLElement | null>;
  measureBottom: () => number;
  docReady: boolean;
  showBodyOnly: boolean;
}

/**
 * Keeps the same words at the reading line when the page gets another width, as
 * when a phone turns. A browser keeps the element at the top center of the
 * window in its place. Here that is a sticky header, so the text runs away under
 * it, and to the top of the page where the header stops being sticky.
 *
 * The same goes for "Show body only", which takes text away above the reader or
 * puts it back. Call the function this returns right before the person changes
 * that option. A jump that leaves the body-only view has its own place to go to.
 *
 * Otherwise only a new width of the page moves the text. The on-screen keyboard changes
 * the height, pinch zoom changes neither, and a panel or another text size
 * changes the text but not the page.
 */
export function useKeepPlace({ contentRef, measureBottom, docReady, showBodyOnly }: UseKeepPlaceOptions) {
  const keeper = useRef<{ hold: () => void; put: () => void; settle: () => void } | null>(null);
  const held = useRef(false);
  const holdPlace = useCallback(() => {
    held.current = true;
    keeper.current?.hold();
  }, []);
  useLayoutEffect(() => {
    if (held.current) keeper.current?.put();
    else keeper.current?.settle();
    held.current = false;
  }, [showBodyOnly]);

  useEffect(() => {
    const root = contentRef.current;
    if (!docReady || !root) return;
    const pageWidth = () => document.documentElement.clientWidth;
    let width = pageWidth();
    /** `top` counts from the bottom of the header, whose height can change with the width. */
    let kept: ReaderPlace | undefined;
    /** Where this hook last scrolled to. The place stays until the reader leaves it. */
    let placed = NaN;
    let reading: number | undefined;
    /** A width that no resize event has told of. */
    let untold: number | undefined;
    let settling: number | undefined;

    const readSoon = () => { reading ??= window.setTimeout(read, READ_MS); };
    const read = () => {
      reading = undefined;
      const now = pageWidth();
      if (now !== width) {
        // The event for this width can be on its way. A dialog that hides the scroll bar sends none.
        if (now !== untold) {
          untold = now;
          return readSoon();
        }
        width = now;
      }
      untold = undefined;
      take();
    };
    const take = () => {
      const bottom = measureBottom();
      const words = wordsAtLine(root, bottom + READER_JUMP_GAP + 8);
      kept = words && { at: words.at, top: words.top - bottom };
    };
    const settle = () => {
      window.clearTimeout(settling);
      settling = undefined;
    };
    const atPlaced = () => Math.abs(window.scrollY - placed) < 1;
    const hold = () => {
      window.clearTimeout(reading);
      reading = undefined;
      if (!atPlaced()) take();
    };
    const put = () => {
      window.clearTimeout(settling);
      settling = window.setTimeout(settle, SETTLE_MS);
      if (!kept) return;
      const found = locatePoint(root, kept.at);
      const target = found ?? edgeOfBody(root, kept.at);
      if (!target) return;
      const distance = target.top - measureBottom() - (found ? kept.top : READER_JUMP_GAP);
      if (Math.abs(distance) >= 1) window.scrollTo({ top: Math.max(0, window.scrollY + distance) });
      placed = window.scrollY;
    };

    const onResize = () => {
      if (pageWidth() === width) return;
      width = pageWidth();
      // The browser can have moved the text already. Do not read that as the place.
      window.clearTimeout(reading);
      reading = undefined;
      put();
    };
    const onScroll = () => {
      if (settling !== undefined || atPlaced()) return;
      placed = NaN;
      readSoon();
    };
    const observer = new ResizeObserver(() => {
      if (settling === undefined) readSoon();
      else put();
    });

    read();
    keeper.current = { hold, put, settle };
    observer.observe(root);
    window.addEventListener("resize", onResize);
    window.addEventListener("scroll", onScroll, { passive: true });
    for (const type of INPUTS) window.addEventListener(type, settle, { passive: true, capture: true });
    return () => {
      keeper.current = null;
      window.clearTimeout(reading);
      settle();
      observer.disconnect();
      window.removeEventListener("resize", onResize);
      window.removeEventListener("scroll", onScroll);
      for (const type of INPUTS) window.removeEventListener(type, settle, { capture: true });
    };
  }, [contentRef, docReady, measureBottom]);

  return holdPlace;
}
