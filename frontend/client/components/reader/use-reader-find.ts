import { useCallback, useEffect, useRef, useState } from "react";
import type { RefObject } from "react";
import { useFindInDocument } from "@/components/reader/use-find-in-document";
import { useResetDraftOnOwnerChange } from "@/hooks/use-draft-owner";

interface UseReaderFindOptions {
  containerRef: RefObject<HTMLElement | null>;
  /** Bottom of the sticky header, so a hit never lands under it. */
  topOffset: number;
  matchDockRef: RefObject<HTMLElement | null>;
  /** Changes when the rendered document changes; null while it renders. */
  contentKey: string | null;
}

/**
 * The reader's find panel: open state, terms, the search over the rendered
 * text, and focus moves between the Find button and the input. Cmd+F (Ctrl+F
 * elsewhere) opens it; a second press while the input has focus falls
 * through to the browser's own find.
 */
export function useReaderFind({ containerRef, topOffset, matchDockRef, contentKey }: UseReaderFindOptions) {
  const [findOpen, setFindOpen] = useState(false);
  const findPanelRef = useRef<HTMLDivElement>(null);
  const findInputRef = useRef<HTMLInputElement>(null);
  const findButtonRef = useRef<HTMLButtonElement>(null);

  const find = useFindInDocument({
    containerRef,
    topOffset,
    matchDockRef,
    panelRef: findPanelRef,
    contentKey,
  });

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

  const closeFind = useCallback(() => {
    setFindOpen(false);
    reset();
    window.requestAnimationFrame(() => findButtonRef.current?.focus());
  }, [reset]);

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
    find,
    openFind,
    closeFind,
    findPanelRef,
    findInputRef,
    findButtonRef,
  };
}
