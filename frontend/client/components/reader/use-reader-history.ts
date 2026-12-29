import { useCallback, useEffect, useLayoutEffect, useRef, type MouseEvent } from "react";
import { useLocation, useNavigate, useNavigationType } from "react-router-dom";
import { outlineNodeName } from "@/components/reader/ReaderOverlayLayer";
import { excerptIdFromHash } from "@/lib/agreement-links";
import type { ReaderOutlineNode, ReaderOverlay, ReaderXref } from "@/lib/reader-index";
import type { OutlineJumpOptions, ReaderSource } from "./use-reader-jump";

/** History state the smart reader puts on entries it creates or leaves. */
interface ReaderHistoryState {
  /** Private navigation from Account → Excerpts. Never put the quote in a URL. */
  readerExcerpt?: string;
  /** Scroll position to restore when the user comes Back to this entry. */
  readerY?: number;
  readerSource?: ReaderSource;
  /** Set on the entry a cross-reference pushed: the outline id it went to. */
  readerJump?: string;
  /** "Section 5.2(c)": where that cross-reference was. */
  readerBack?: string;
}

/** The section, or subsection, an anchor key sits in, for the Back chip. */
function placeOfAnchor(overlay: ReaderOverlay, key: string): string | null {
  const cut = key.lastIndexOf("/");
  const container = key.slice(0, cut);
  const t = Number(key.slice(cut + 1));
  const node = overlay.outlineByUuid.get(container);
  if (!node) return null;
  let place: ReaderOutlineNode = node;
  for (const child of node.children ?? []) {
    if (child.anchor.s === container && child.anchor.t != null && child.anchor.t <= t) place = child;
  }
  return outlineNodeName(place);
}

/**
 * `location.state` as reader history state: the same object (other keys
 * kept) when the reader's own fields have their types, else null.
 */
export function readHistoryState(state: unknown): ReaderHistoryState | null {
  if (typeof state !== "object" || state === null) return null;
  const { readerY, readerSource, readerJump, readerBack, readerExcerpt } = state as Record<string, unknown>;
  if (readerSource !== undefined) {
    if (!readerSource || typeof readerSource !== "object") return null;
    const { kind, id, top, anchor } = readerSource as Record<string, unknown>;
    if (anchor !== undefined && typeof anchor !== "string") return null;
    if ((kind !== "xref" && kind !== "outline") || typeof id !== "string" || !Number.isFinite(top)) return null;
  }
  if (readerExcerpt !== undefined && typeof readerExcerpt !== "string") return null;
  if (readerY !== undefined && typeof readerY !== "number") return null;
  if (readerJump !== undefined && typeof readerJump !== "string") return null;
  if (readerBack !== undefined && typeof readerBack !== "string") return null;
  return state as ReaderHistoryState;
}

interface UseReaderHistoryOptions {
  overlay: ReaderOverlay | null;
  docReady: boolean;
  focusSectionUuid?: string;
  jumpToOutline: (id: string, options?: OutlineJumpOptions) => boolean;
  restorePosition: (savedY: number, source?: ReaderSource) => HTMLElement | null;
}

/**
 * Cross-references as browser history, and Back/Forward and deep links
 * resolved through the outline.
 */
export function useReaderHistory({ overlay, docReady, focusSectionUuid, jumpToOutline, restorePosition }: UseReaderHistoryOptions) {
  const navigate = useNavigate();
  const location = useLocation();
  const navigationType = useNavigationType();
  const historyState = readHistoryState(location.state);
  const excerptId = excerptIdFromHash(location.hash);
  const outlineHash = excerptId ? "" : location.hash;
  const requestedExcerpt = historyState?.readerExcerpt ?? excerptId;
  const handledLocationKeyRef = useRef<string | null>(null);
  const focusedDestination = useRef<HTMLElement | null>(null);
  const usedBackButton = useRef(false);
  // A queued focus jump must yield to a position restored before the next frame.
  const restoredPositionRef = useRef(false);

  // The reader remounts per agreement. Reset a plain arrival before the
  // document loads, leaving history, targeted links and later jumps alone.
  const entered = useRef(false);
  useLayoutEffect(() => {
    if (entered.current) return;
    entered.current = true;
    if (navigationType === "POP" || location.hash || focusSectionUuid || historyState?.readerExcerpt) return;
    window.scrollTo({ top: 0, left: 0, behavior: "instant" });
    const main = document.getElementById("main-content");
    if (main && !main.contains(document.activeElement)) main.focus({ preventScroll: true });
  }, [navigationType, location.hash, focusSectionUuid, historyState?.readerExcerpt]);

  // A cross-reference jump is a history entry: Back returns to the citing
  // text (the entry left behind keeps its scroll position), and the new
  // entry's hash is the target's outline id, so the URL can be shared.
  const followOutline = useCallback(
    (target: string, source: HTMLElement) => {
      if (!target || !overlay?.outlineById.has(target)) return;
      const sourceKey = source.closest("[data-anchor]")?.getAttribute("data-anchor");
      const { xrefIndex, outlineId } = source.dataset;
      const id = xrefIndex ?? outlineId;
      const readerSource: ReaderSource | undefined = id === undefined ? undefined : {
        kind: xrefIndex === undefined ? "outline" : "xref",
        id,
        top: source.getBoundingClientRect().top,
        anchor: sourceKey ?? undefined,
      };
      const here = { pathname: window.location.pathname, search: window.location.search };
      navigate(
        { ...here, hash: window.location.hash },
        { replace: true, state: { ...historyState, readerY: window.scrollY, readerSource } satisfies ReaderHistoryState },
      );
      navigate(
        { ...here, hash: `#${encodeURIComponent(target)}` },
        {
          state: {
            readerJump: target,
            readerBack:
              (sourceKey && placeOfAnchor(overlay, sourceKey)) ||
              // An entry of the printed table of contents has no text anchor.
              (source.closest("[data-outline-id]") ? "Table of Contents" : undefined),
          } satisfies ReaderHistoryState,
        },
      );
      jumpToOutline(target, {
        onLand(destination) {
          // A folded section may take several frames to open. Respect intervening Tab presses.
          if (document.activeElement !== source || !(destination instanceof HTMLElement)) return;
          const temporary = !destination.hasAttribute("tabindex");
          if (temporary) destination.tabIndex = -1;
          destination.focus({ preventScroll: true });
          if (document.activeElement !== destination) {
            if (temporary) destination.removeAttribute("tabindex");
            return;
          }
          focusedDestination.current = destination;
          destination.addEventListener("blur", () => {
            if (temporary) destination.removeAttribute("tabindex");
            focusedDestination.current = null;
          }, { once: true });
        },
      });
    },
    [historyState, jumpToOutline, navigate, overlay],
  );
  const followXref = useCallback(
    (xref: ReaderXref, source: HTMLElement) => {
      if (xref.target) followOutline(xref.target, source);
    },
    [followOutline],
  );

  // Back/Forward and deep links. Entries this reader pushed are handled where
  // they're pushed; a POP restores the scroll position the entry was left at,
  // or resolves its `#s4.3(b)` hash through the outline. A hash also wins
  // over a focus section on first load, so a URL copied after following a
  // cross-reference opens where it was copied; the focus still sets the
  // redaction window and the match marker.
  useEffect(() => {
    if (!docReady) return;
    if (handledLocationKeyRef.current === location.key) return;
    restoredPositionRef.current = false;
    const savedY = navigationType === "POP" ? historyState?.readerY : undefined;
    if (outlineHash && !overlay && savedY == null) return;
    const isFirst = handledLocationKeyRef.current === null;
    handledLocationKeyRef.current = location.key;
    const restoreFocus = usedBackButton.current || document.activeElement === focusedDestination.current;
    usedBackButton.current = false;
    // An incoming link can be a PUSH or REPLACE, including a sign-in return.
    // Later non-POP entries are handled directly by followOutline.
    if (!isFirst && navigationType !== "POP") return;
    if (savedY != null) {
      restoredPositionRef.current = true;
      const source = restorePosition(savedY, historyState?.readerSource);
      if (restoreFocus) source?.focus({ preventScroll: true });
      focusedDestination.current = null;
      return;
    }
    const hash = outlineHash.slice(1);
    if (!hash) return;
    let id = hash;
    try {
      id = decodeURIComponent(hash);
    } catch {
      // A malformed escape: try the raw hash.
    }
    restoredPositionRef.current = jumpToOutline(id, { instant: isFirst });
  }, [
    docReady,
    historyState,
    jumpToOutline,
    restorePosition,
    outlineHash,
    location.key,
    navigationType,
    overlay,
  ]);

  const goBack = useCallback((event: MouseEvent<HTMLButtonElement>) => {
    usedBackButton.current = document.activeElement === event.currentTarget;
    navigate(-1);
  }, [navigate]);

  return { historyState, requestedExcerpt, restoredPositionRef, followOutline, followXref, goBack };
}
