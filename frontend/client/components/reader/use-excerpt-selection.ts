import { useEffect, useRef, useState, type RefObject } from "react";

export interface Passage {
  quote: string;
  sectionUuid: string | null;
  sectionTitle: string | null;
}

interface SelectedPassage extends Passage {
  x: number;
  y: number;
  above: boolean;
}

function readSelection(container: HTMLElement | null, touch: boolean): SelectedPassage | null {
  const selection = window.getSelection();
  if (!container || !selection || selection.isCollapsed || selection.rangeCount !== 1) return null;
  const range = selection.getRangeAt(0);
  if (!container.contains(range.commonAncestorContainer)) return null;
  const quote = selection.toString().trim();
  if (!quote) return null;
  const start = range.startContainer;
  const element = start instanceof Element ? start : start.parentElement;
  if (!element || element.closest("button, [data-section-actions]")) return null;
  const section = element.closest<HTMLElement>("[data-section-uuid]");
  const heading = section?.querySelector("[data-section-heading] :is(h2,h3,h4,h5,h6)");
  const rect = range.getBoundingClientRect();
  if (rect.bottom < 0 || rect.top > window.innerHeight) return null;
  const above = rect.top > 135 && (!touch || rect.bottom + 120 > window.innerHeight);
  return {
    quote,
    sectionUuid: section?.dataset.sectionUuid ?? null,
    sectionTitle: heading?.getAttribute("aria-label") || heading?.textContent?.trim() || null,
    x: rect.left + rect.width / 2,
    y: above ? rect.top - 8 : Math.min(rect.bottom + (touch ? 24 : 8), window.innerHeight - 64),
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
    let timer: number | undefined;
    const dismiss = () => {
      window.clearTimeout(timer);
      timer = undefined;
      setSelection(null);
    };
    const update = () => {
      timer = undefined;
      if (dragging || actionsRef.current?.contains(document.activeElement)) return;
      setSelection(readSelection(contentRef.current, touch));
    };
    const onChange = () => {
      window.clearTimeout(timer);
      if (!dragging) timer = window.setTimeout(update, 120);
    };
    const onPointerDown = (event: PointerEvent) => {
      if (actionsRef.current?.contains(event.target as Node)) return;
      touch = event.pointerType === "touch";
      dismiss();
      dragging = Boolean(contentRef.current?.contains(event.target as Node));
    };
    const onPointerUp = () => {
      if (!dragging) return;
      dragging = false;
      onChange();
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
