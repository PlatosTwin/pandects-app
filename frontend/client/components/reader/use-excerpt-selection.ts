import { useEffect, useRef, useState, type RefObject } from "react";
import { firstSelectedText, locateExcerpt, type ExcerptLocation } from "./excerpt-location";

export interface Passage {
  quote: string;
  location: ExcerptLocation;
  sectionUuid: string | null;
  sectionTitle: string | null;
}

interface SelectedPassage extends Passage {
  x: number;
  y: number;
  above: boolean;
}

type PointerEnd = Pick<PointerEvent, "clientX" | "clientY">;

function readSelection(container: HTMLElement | null, touch: boolean, pointer?: PointerEnd): SelectedPassage | null {
  const selection = window.getSelection();
  if (!container || !selection || selection.isCollapsed || selection.rangeCount !== 1) return null;
  const range = selection.getRangeAt(0);
  if (!container.contains(range.commonAncestorContainer)) return null;
  const quote = selection.toString().trim();
  if (!quote) return null;
  const selected = firstSelectedText(range);
  const start = selected.startContainer;
  const element = start instanceof Element ? start : start.parentElement;
  if (!element || element.closest("button, [data-section-actions]")) return null;
  const section = element.closest<HTMLElement>("[data-section-uuid]");
  const region = element.closest<HTMLElement>("[data-reader-region]")?.dataset.readerRegion ?? "body";
  const heading = section?.querySelector("[data-section-heading] :is(h2,h3,h4,h5,h6)");
  // A range is always in document order. Its focus is where the gesture ended.
  const backward = selection.focusNode === range.startContainer && selection.focusOffset === range.startOffset;
  let x: number;
  let top: number;
  let bottom: number;
  if (pointer) {
    x = pointer.clientX;
    top = pointer.clientY - 12;
    bottom = pointer.clientY + 12;
  } else {
    // For keyboard selections and touch handles, use the line at the moving end.
    const lines = range.getClientRects();
    const end = lines[backward ? 0 : lines.length - 1] ?? range.getBoundingClientRect();
    if (end.bottom < 0 || end.top > window.innerHeight) return null;
    const gap = touch ? 24 : 8;
    x = backward ? end.left : end.right;
    top = end.top - gap;
    bottom = end.bottom + gap;
  }
  const above = top >= 56 && (backward || bottom + 56 > window.innerHeight);
  return {
    quote,
    location: locateExcerpt(container, selected, region),
    sectionUuid: section?.dataset.sectionUuid ?? null,
    sectionTitle: heading?.getAttribute("aria-label") || heading?.textContent?.trim() || null,
    x,
    y: above ? Math.min(top, window.innerHeight - 8) : Math.max(bottom, 8),
    above,
  };
}

/** Keep the native selection for copying. Tab moves into the dialog on demand. */
export function useExcerptSelection(contentRef: RefObject<HTMLElement | null>) {
  const [selection, setSelection] = useState<SelectedPassage | null>(null);
  const actionsRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let dragging = false;
    let touch = false;
    let released: Pick<Selection, "anchorNode" | "anchorOffset" | "focusNode" | "focusOffset"> | undefined;
    let timer: number | undefined;
    const dismiss = () => {
      window.clearTimeout(timer);
      timer = undefined;
      released = undefined;
      setSelection(null);
    };
    const update = () => {
      timer = undefined;
      if (dragging || actionsRef.current?.contains(document.activeElement)) return;
      setSelection(readSelection(contentRef.current, touch));
    };
    const onChange = () => {
      // Ignore a late selectionchange after pointerup, but a live Range can change in place.
      const current = window.getSelection();
      if (
        released && current?.rangeCount === 1 &&
        current.anchorNode === released.anchorNode && current.anchorOffset === released.anchorOffset &&
        current.focusNode === released.focusNode && current.focusOffset === released.focusOffset
      ) return;
      released = undefined;
      window.clearTimeout(timer);
      if (dragging) return;
      if (actionsRef.current && !touch) update();
      else timer = window.setTimeout(update, 120);
    };
    const onPointerDown = (event: PointerEvent) => {
      if (actionsRef.current?.contains(event.target as Node)) return;
      touch = event.pointerType === "touch";
      dismiss();
      dragging = event.button === 0 && Boolean(contentRef.current?.contains(event.target as Node));
    };
    const onPointerUp = (event: PointerEvent) => {
      if (!dragging) return;
      dragging = false;
      if (touch || event.type === "pointercancel") {
        onChange();
        return;
      }
      const passage = readSelection(contentRef.current, false, event);
      const current = window.getSelection();
      if (passage && current) {
        const { anchorNode, anchorOffset, focusNode, focusOffset } = current;
        released = { anchorNode, anchorOffset, focusNode, focusOffset };
      }
      setSelection(passage);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") dismiss();
      if (event.key === "Tab" && !event.shiftKey && actionsRef.current && !actionsRef.current.contains(document.activeElement)) {
        event.preventDefault();
        actionsRef.current.querySelector("button")?.focus({ preventScroll: true });
      }
    };
    const reposition = () => {
      if (!actionsRef.current && timer === undefined) return;
      dismiss();
      if (touch) onChange();
    };
    document.addEventListener("selectionchange", onChange);
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("pointerup", onPointerUp);
    document.addEventListener("pointercancel", onPointerUp);
    document.addEventListener("keydown", onKey);
    window.addEventListener("scroll", reposition, true);
    window.addEventListener("resize", reposition);
    return () => {
      window.clearTimeout(timer);
      document.removeEventListener("selectionchange", onChange);
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("pointerup", onPointerUp);
      document.removeEventListener("pointercancel", onPointerUp);
      document.removeEventListener("keydown", onKey);
      window.removeEventListener("scroll", reposition, true);
      window.removeEventListener("resize", reposition);
    };
  }, [contentRef]);

  return {
    selection,
    actionsRef,
    clearSelection: () => {
      setSelection(null);
      window.getSelection()?.removeAllRanges();
    },
  };
}
