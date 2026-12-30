import { useCallback, useEffect, useMemo, useRef, useState, useTransition } from "react";
import type { RefObject } from "react";
import { clearTop, readerViewport } from "@/lib/scroll";
import { expandLigatures } from "@/lib/normalized-matches";
import {
  FIND_CONTINUATION_ATTR,
  FIND_CURRENT_ATTR,
  FIND_HIT_ATTR,
  findColorNames,
  type FindColor,
  type FindTerm,
} from "@/components/reader/find-highlight";

const DEBOUNCE_MS = 200;
const HIT_MARGIN = 8;
const FIRST_TERM: FindTerm = { id: 1, query: "", color: "Gold" };

interface UseFindInDocumentOptions {
  containerRef: RefObject<HTMLElement | null>;
  /** Viewport px covered by sticky chrome; hits are scrolled below it. */
  topOffset: number;
  matchDockRef?: RefObject<HTMLElement | null>;
  /** Floats over the text; a hit behind it is scrolled clear. */
  panelRef?: RefObject<HTMLElement | null>;
  /** Identity of the rendered document; a change re-attaches the observer. */
  contentKey?: unknown;
  /** False while the panel is closed: terms stay, but no match is current. */
  enabled?: boolean;
  debounceMs?: number;
}

export type FindInDocumentState = ReturnType<typeof useFindInDocument>;

function normalize(query: string) {
  return expandLigatures(query).trim().replace(/\s+/g, " ").toLowerCase();
}

function isDuplicate(term: FindTerm, terms: FindTerm[]) {
  const query = normalize(term.query);
  return !!query && terms.some((other) => other.id !== term.id && normalize(other.query) === query);
}

/** Returns false when the hit is in view already. */
function scrollHitIntoView(element: HTMLElement, topOffset: number, bottomOffset: number, panel?: HTMLElement | null) {
  const rect = element.getBoundingClientRect();
  const { top, bottom } = readerViewport(clearTop(rect, topOffset, panel), bottomOffset);
  const visible = rect.top >= top + HIT_MARGIN && rect.bottom <= bottom - HIT_MARGIN;
  if (visible) return false;
  // Put the hit a third of the way down the area below the sticky chrome.
  const target = window.scrollY + rect.top - top - Math.max(0, bottom - top) / 3;
  // Jump, as browsers do. During a smooth scroll the next match can look
  // visible on its way past, and a second Enter would leave it off screen.
  window.scrollTo({ top: Math.max(0, target), behavior: "instant" });
  return true;
}

/** The input edits one term. The other terms stay highlighted while typing. */
export function useFindInDocument({
  containerRef,
  topOffset,
  matchDockRef,
  panelRef,
  contentKey,
  enabled = true,
  debounceMs = DEBOUNCE_MS,
}: UseFindInDocumentOptions) {
  const [terms, setTerms] = useState([FIRST_TERM]);
  const [activeId, setActiveId] = useState(FIRST_TERM.id);
  const [settled, setSettled] = useState(terms);
  const [isRendering, startTransition] = useTransition();
  const nextId = useRef(FIRST_TERM.id + 1);
  // Opening the panel leaves the page where it is, so the first step goes to the
  // current match if that is out of view. Typing or choosing a term in the open
  // panel scrolls as usual.
  const unseen = useRef(false);
  const activeTerm = terms.find((term) => term.id === activeId)!;
  const duplicate = isDuplicate(activeTerm, terms);
  const canAdd = !!activeTerm.query.trim() && !duplicate;

  const commit = useCallback((updated: FindTerm[], selected: number) => {
    setActiveId(selected);
    setTerms(updated);
    setSettled(updated);
  }, []);
  const reset = useCallback(() => commit([FIRST_TERM], FIRST_TERM.id), [commit]);

  const updateTerm = (patch: Partial<Pick<FindTerm, "query" | "color">>) => {
    const updated = terms.map((term) => term.id === activeId ? { ...term, ...patch } : term);
    if (patch.query?.trim()) setTerms(updated);
    else commit(updated, activeId);
  };

  const addTerm = () => {
    if (!canAdd) return;
    const color = findColorNames.find((color) => !terms.some((term) => term.color === color))
      ?? findColorNames[terms.length % findColorNames.length];
    const id = nextId.current++;
    unseen.current = false;
    commit([...terms, { id, query: "", color }], id);
  };

  const selectTerm = (id: number) => {
    if (id === activeId) return;
    if (enabled) unseen.current = false;
    // Discard an unfinished or duplicate draft when returning to another term.
    commit(canAdd ? terms : terms.filter((term) => term.id !== activeId), id);
  };

  /** Drop an empty or duplicate draft. An edit still in the debounce lands by itself. */
  const settle = () => {
    if (canAdd) return;
    const finished = terms.filter((term) => term.id !== activeId);
    if (!finished.length) return reset();
    commit(finished, finished.at(-1)!.id);
  };

  const removeTerm = (id: number) => {
    const remaining = terms.filter((term) => term.id !== id);
    if (!remaining.length) return reset();
    const neighbor = remaining[terms.findIndex((term) => term.id === id)] ?? remaining.at(-1)!;
    commit(remaining, id === activeId ? neighbor.id : activeId);
  };

  // Apply typed changes in a transition. Adding, switching, recoloring and
  // clearing commit immediately, including any edits still in the debounce.
  useEffect(() => {
    if (terms === settled) return;
    const timer = window.setTimeout(() => startTransition(() => setSettled(terms)), debounceMs);
    return () => window.clearTimeout(timer);
  }, [terms, settled, debounceMs]);

  const appliedTerms = useMemo(() => {
    const selected = settled.find((term) => term.id === activeId)!;
    const others = settled.filter((term) => term.id !== activeId);
    return selected.query.trim() && !isDuplicate(selected, settled) ? [selected, ...others] : others;
  }, [activeId, settled]);

  const applied = appliedTerms[0]?.id === activeId ? appliedTerms[0] : undefined;
  const key = applied ? applied.id + ":" + normalize(applied.query) : "";
  const [tally, setTally] = useState({ key: "", count: 0, index: -1 });
  const current = useRef<HTMLElement[]>([]);
  const topOffsetRef = useRef(topOffset);
  const cursor = useRef({ key: "", index: -1 });
  const wasEnabled = useRef(enabled);

  useEffect(() => {
    topOffsetRef.current = topOffset;
  }, [topOffset]);

  const getHits = useCallback((): HTMLElement[][] => {
    const container = containerRef.current;
    if (!container || !applied) return [];
    const selector = `mark[${FIND_HIT_ATTR}="${applied.id}"]`;
    const hits: HTMLElement[][] = [];
    for (const mark of container.querySelectorAll<HTMLElement>(selector)) {
      const previous = hits.at(-1);
      if (previous && mark.hasAttribute(FIND_CONTINUATION_ATTR)) previous.push(mark);
      else hits.push([mark]);
    }
    return hits;
  }, [applied, containerRef]);

  const unmark = useCallback(() => {
    for (const mark of current.current) mark.removeAttribute(FIND_CURRENT_ATTR);
    current.current = [];
  }, []);

  const reveal = useCallback((hit: HTMLElement) => scrollHitIntoView(
    hit, topOffsetRef.current, matchDockRef?.current?.offsetHeight ?? 0, panelRef?.current,
  ), [matchDockRef, panelRef]);

  const moveTo = useCallback((hits: HTMLElement[][], index: number, scroll: boolean) => {
    const fragments = hits[index] ?? [];
    const hit = fragments[0];
    unmark();
    for (const mark of fragments) mark.setAttribute(FIND_CURRENT_ATTR, "");
    current.current = fragments;
    cursor.current = { key, index };
    setTally((old) =>
      old.key === key && old.count === hits.length && old.index === index
        ? old
        : { key, count: hits.length, index },
    );
    if (scroll && hit) reveal(hit);
  }, [key, reveal, unmark]);

  // Count the selected term in the rendered document. Observe expansion,
  // body-only view changes and term changes that reuse existing mark nodes.
  useEffect(() => {
    // Sections fold again while the panel is closed. Keep the position, since
    // the count would drop with the matches inside them.
    if (!enabled) {
      if (wasEnabled.current) unseen.current = true;
      wasEnabled.current = false;
      return unmark();
    }
    wasEnabled.current = true;
    const container = containerRef.current;
    if (!container || !key) {
      moveTo([], -1, false);
      return;
    }
    const sync = () => {
      const hits = getHits();
      const initial = key !== cursor.current.key || cursor.current.index < 0;
      let index = cursor.current.index;
      if (!hits.length) index = -1;
      else if (initial) {
        // Start from the first match in view. One behind the panel would scroll
        // the text back, a little further with each letter typed.
        index = Math.max(0, hits.findIndex(([hit]) => {
          const rect = hit.getBoundingClientRect();
          const { top } = readerViewport(clearTop(rect, topOffsetRef.current, panelRef?.current), 0);
          return rect.top >= top + HIT_MARGIN;
        }));
      } else if (index >= hits.length) index = 0;
      moveTo(hits, index, initial && !unseen.current);
    };
    const observer = new MutationObserver(sync);
    observer.observe(container, {
      childList: true,
      subtree: true,
      characterData: true,
      attributeFilter: [FIND_HIT_ATTR, FIND_CONTINUATION_ATTR],
    });
    sync();
    return () => observer.disconnect();
  }, [containerRef, contentKey, enabled, getHits, key, moveTo, panelRef, unmark]);

  const isPending = !enabled || terms !== settled || isRendering || tally.key !== key;
  const step = (delta: 1 | -1) => {
    if (isPending) return;
    const hits = getHits();
    if (!hits.length) return;
    const current = hits[cursor.current.index]?.[0];
    const first = unseen.current;
    unseen.current = false;
    if (first && delta === 1 && current && reveal(current)) return;
    moveTo(hits, (cursor.current.index + delta + hits.length) % hits.length, true);
  };

  return {
    terms,
    activeTerm,
    appliedTerms,
    duplicate,
    canAdd,
    isPending,
    count: isPending ? 0 : tally.count,
    currentIndex: isPending ? -1 : tally.index,
    addTerm,
    selectTerm,
    removeTerm,
    settle,
    reset,
    setQuery: (query: string) => {
      unseen.current = false;
      updateTerm({ query });
    },
    setColor: (color: FindColor) => updateTerm({ color }),
    next: () => step(1),
    previous: () => step(-1),
  };
}
