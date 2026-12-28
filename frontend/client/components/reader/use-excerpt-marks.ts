import { useEffect, useState, type RefObject } from "react";
import type { Favorite } from "@/lib/favorites-api";
import { excerptRange, isExcerptLocation, legacyLocation, pointSelector } from "./excerpt-location";

export interface SavedPassage {
  favorite: Favorite;
  quote: string;
  section: string | null;
  title: string;
}

export function source(root: Element, passage: SavedPassage) {
  const location = passage.favorite.context?.location;
  if (location === undefined) return legacyLocation(root, passage.section, passage.quote);
  return isExcerptLocation(location) ? location : null;
}

interface BookmarkLine {
  top: number;
  ids: string[];
  ranges: Range[];
}

const SAVED = "reader-saved";
const BOOKMARK = "reader-bookmark";

/** Keep controls outside the text tree so they don't change offsets, Find or copying. */
export function useExcerptMarks(
  contentRef: RefObject<HTMLElement | null>,
  passages: SavedPassage[],
  openBookmark: (id: string) => void,
  activeId: string | null,
) {
  const [margin, setMargin] = useState<{ host: HTMLElement; width: number; lines: BookmarkLine[] } | null>(null);

  useEffect(() => {
    if (!activeId || !passages.length || !CSS.highlights || typeof Highlight === "undefined") return;
    const line = margin?.lines.find(item => item.ids.includes(activeId));
    if (!line) return;
    CSS.highlights.set(BOOKMARK, new Highlight(...line.ranges));
    return () => { CSS.highlights.delete(BOOKMARK); };
  }, [activeId, margin, passages.length]);

  useEffect(() => {
    const root = contentRef.current;
    const host = root?.parentElement;
    if (!root || !host || !passages.length) return;
    const ranges = new Map<string, Range>();
    const measure = () => {
      const rect = host.getBoundingClientRect();
      const points: { top: number; id: string; range: Range }[] = [];
      for (const [id, range] of ranges) {
        const line = range.getClientRects?.()[0];
        if (line) points.push({ top: line.top + line.height / 2 - rect.top, id, range });
      }
      const lines: BookmarkLine[] = [];
      for (const point of points.sort((a, b) => a.top - b.top)) {
        const last = lines.at(-1);
        if (last && point.top - last.top < 26) {
          last.ids.push(point.id);
          last.ranges.push(point.range);
        } else {
          lines.push({ top: point.top, ids: [point.id], ranges: [point.range] });
        }
      }
      setMargin({ host, width: Math.min(32, rect.left), lines });
    };
    const mark = () => {
      ranges.clear();
      for (const passage of passages) {
        const location = source(root, passage);
        if (!location) continue;
        const block = root.querySelector(pointSelector(location.start));
        const range = block && excerptRange(root, block, location, passage.quote);
        if (range) ranges.set(passage.favorite.id, range);
      }
      if (CSS.highlights && typeof Highlight !== "undefined") {
        if (ranges.size) CSS.highlights.set(SAVED, new Highlight(...ranges.values()));
        else CSS.highlights.delete(SAVED);
      }
      measure();
    };
    const onClick = (event: MouseEvent) => {
      if (!window.getSelection()?.isCollapsed || !(event.target instanceof Element) ||
          event.target.closest("a,button,[data-term-id]")) return;
      for (const [id, range] of ranges) {
        if (range.intersectsNode(event.target) && Array.from(range.getClientRects?.() ?? []).some(rect =>
          event.clientX >= rect.left && event.clientX <= rect.right &&
          event.clientY >= rect.top && event.clientY <= rect.bottom
        )) {
          openBookmark(id);
          return;
        }
      }
    };
    mark();
    // Rebuild endpoints when the renderer changes nodes. Reflow alone only
    // needs a new measurement of the first line of each range.
    const observer = new MutationObserver(mark);
    observer.observe(root, { childList: true, subtree: true, characterData: true });
    const resize = new ResizeObserver(measure);
    resize.observe(root);
    window.addEventListener("resize", measure);
    root.addEventListener("click", onClick);
    return () => {
      observer.disconnect();
      resize.disconnect();
      window.removeEventListener("resize", measure);
      root.removeEventListener("click", onClick);
      CSS.highlights?.delete(SAVED);
    };
  }, [contentRef, passages, openBookmark]);
  return margin;
}
