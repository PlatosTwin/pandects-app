import { useCallback, useDeferredValue, useEffect, useRef, useState } from "react";
import type { RefObject } from "react";
import { useFindInDocument } from "@/components/reader/use-find-in-document";
import { clearTop } from "@/lib/scroll";
import { useResetDraftOnOwnerChange } from "@/hooks/use-draft-owner";

interface UseReaderFindOptions {
  containerRef: RefObject<HTMLElement | null>;
  /** Bottom of the sticky header, so a hit never lands under it. */
  topOffset: number;
  matchDockRef: RefObject<HTMLElement | null>;
  panelRef: RefObject<HTMLDivElement | null>;
  /** Changes when the rendered document changes; null while it renders. */
  contentKey: string | null;
}

/**
 * The reader's find panel: open state, terms, the search over the rendered
 * text, and focus moves between the Find button and the input. Terms stay
 * highlighted after the panel closes, until the reader removes them. Cmd+F (Ctrl+F
 * elsewhere) opens it; a second press while the input has focus falls
 * through to the browser's own find.
 */
export function useReaderFind({ containerRef, topOffset, matchDockRef, panelRef, contentKey }: UseReaderFindOptions) {
  const [findOpen, setFindOpen] = useState(false);
  // A common word can mark thousands of paragraphs. Show or hide the panel
  // first, then redraw them.
  const textFindOpen = useDeferredValue(findOpen);
  const findInputRef = useRef<HTMLInputElement>(null);
  const findButtonRef = useRef<HTMLButtonElement>(null);

  const find = useFindInDocument({
    containerRef,
    topOffset,
    matchDockRef,
    panelRef,
    contentKey,
    enabled: textFindOpen,
  });

  // Jumps land below the panel where it floats over the text, so the section
  // marker has to be read there too. The panel grows with each term.
  const [panelBottom, setPanelBottom] = useState(0);
  useEffect(() => {
    const panel = panelRef.current;
    if (!findOpen || !panel) return;
    const measure = () => {
      const text = containerRef.current?.getBoundingClientRect();
      if (text) setPanelBottom(clearTop(text, 0, panel));
    };
    const observer = new ResizeObserver(measure);
    observer.observe(panel);
    window.addEventListener("resize", measure);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", measure);
      setPanelBottom(0);
    };
  }, [containerRef, contentKey, findOpen, panelRef, topOffset]);

  const openFind = useCallback(() => {
    setFindOpen(true);
    window.requestAnimationFrame(() => {
      findInputRef.current?.focus();
      findInputRef.current?.select();
    });
  }, []);

  const { reset } = find;
  useResetDraftOnOwnerChange(() => {
    setFindOpen(false);
    reset();
  });

  const closeFind = () => {
    setFindOpen(false);
    find.settle();
    window.requestAnimationFrame(() => findButtonRef.current?.focus());
  };

  const editTerm = (id: number) => {
    find.selectTerm(id);
    openFind();
  };

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (!(event.metaKey || event.ctrlKey) || event.altKey || event.shiftKey) return;
      if (event.key.toLowerCase() !== "f") return;
      if (document.activeElement === findInputRef.current) return;
      event.preventDefault();
      openFind();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [openFind]);

  return {
    findOpen,
    /** `findOpen` as the document shows it, which can lag in a long agreement. */
    textFindOpen,
    /** Where the text starts being visible, with the panel open or closed. */
    textTop: Math.max(topOffset, panelBottom),
    find,
    openFind,
    closeFind,
    editTerm,
    /** Terms still highlighted while the panel is closed. */
    keptTerms: findOpen ? [] : find.terms.filter((term) => term.query.trim()),
    findInputRef,
    findButtonRef,
  };
}
