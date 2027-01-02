import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, type MouseEvent, type RefObject } from "react";
import { useLocation, useNavigate, useNavigationType } from "react-router-dom";
import { outlineNodeName } from "@/components/reader/ReaderOverlayLayer";
import { excerptIdFromHash } from "@/lib/agreement-links";
import type { ReaderOutlineNode, ReaderOverlay, ReaderXref } from "@/lib/reader-index";
import type { JumpFocus } from "./jump-focus";
import { sayMissingSection } from "./missing-section";
import { isReaderPlace, type ReaderPlace, type SavedPosition } from "./reader-place";
import type { ServedPlace } from "./served-place";
import type { JumpOptions } from "./use-reader-jump";

/** Text settles for this long before its position is saved. */
const SAVE_DELAY_MS = 300;
/**
 * Safari refuses a page's history writes after 100 in 30 seconds, and then
 * links stop working. Keep well below that, for the router needs some as well.
 */
const SAVE_GAP_MS = 1000;
const SAVE_WINDOW_MS = 30_000;
const MAX_SAVES = 30;
/** "a5", "s5.2(c)" or "x-exhibit-a". Another hash, such as that of the skip link, names no section. */
const OUTLINE_ID_RE = /^(?:[as]\d|x-)/;

/** History state the smart reader puts on entries it creates or leaves. */
interface ReaderHistoryState extends Partial<SavedPosition> {
  /** Private navigation from Account → Excerpts. Never put the quote in a URL. */
  readerExcerpt?: string;
  /** Set on the entry a jump pushed: the outline id, or text anchor, it went to. */
  readerJump?: string;
  /** "Section 5.2(c)": where that jump started. */
  readerBack?: string;
}

/** The section, or subsection, an anchor key sits in. */
function nodeOfAnchor(overlay: ReaderOverlay, key: string): ReaderOutlineNode | null {
  const cut = key.lastIndexOf("/");
  const container = key.slice(0, cut);
  const t = Number(key.slice(cut + 1));
  const node = overlay.outlineByUuid.get(container);
  if (!node) return null;
  let place: ReaderOutlineNode = node;
  for (const child of node.children ?? []) {
    if (child.anchor.s === container && child.anchor.t != null && child.anchor.t <= t) place = child;
  }
  return place;
}

/**
 * Entries saved before 2026-12-29 name a link by its position in the reader
 * index, which differs between signed-in and signed-out readers. Their
 * paragraph is still right.
 */
function placeFromOldSource(source: unknown): ReaderPlace | undefined {
  if (typeof source !== "object" || source === null) return undefined;
  const { anchor, top } = source as Record<string, unknown>;
  const place = { at: { kind: "paragraph", key: anchor, offset: 0 }, top };
  return isReaderPlace(place) ? place : undefined;
}

/**
 * `location.state` as reader history state: the same object (other keys
 * kept) when the reader's own fields have their types, else null.
 */
export function readHistoryState(state: unknown): ReaderHistoryState | null {
  if (typeof state !== "object" || state === null) return null;
  const { readerY, readerPlace, readerSource, readerJump, readerBack, readerExcerpt } = state as Record<string, unknown>;
  if (readerExcerpt !== undefined && typeof readerExcerpt !== "string") return null;
  if (readerY !== undefined && typeof readerY !== "number") return null;
  if (readerPlace !== undefined && !isReaderPlace(readerPlace)) return null;
  if (readerJump !== undefined && typeof readerJump !== "string") return null;
  if (readerBack !== undefined && typeof readerBack !== "string") return null;
  if (readerPlace || !readerSource) return state as ReaderHistoryState;
  return { ...state, readerPlace: placeFromOldSource(readerSource) };
}

/**
 * The state of an entry, without its position when the reader has followed a
 * link to this address again. The browser then reuses the entry and its state,
 * but the link asks for its own target. A reload, Back and a restored tab
 * report another type of navigation.
 */
function readEntry(state: unknown): ReaderHistoryState | null {
  const saved = readHistoryState(state);
  if (saved?.readerY === undefined || saved.readerDocument === performance.timeOrigin) return saved;
  const [load] = performance.getEntriesByType?.("navigation") as PerformanceNavigationTiming[] ?? [];
  return load?.type === "navigate" ? { ...saved, readerY: undefined, readerPlace: undefined } : saved;
}

/** Enter opens links. F5 and most keys with a modifier are for the browser: Back, Forward, reload. */
function mayLeave({ key, repeat, altKey, ctrlKey, metaKey }: KeyboardEvent) {
  return !repeat && (key === "Enter" || key === "F5" || altKey || ctrlKey || metaKey);
}

/**
 * Save the position on the browser's own entry, so that it lives as long as the
 * entry does. A router navigation would render the document again. React Router
 * reads `usr` as `location.state` on Back, Forward and a reload.
 */
function saveOnEntry(key: string, position: SavedPosition) {
  const entry = window.history.state;
  // After Back, or while another page loads, the browser is on the next entry.
  if ((entry?.key ?? "default") !== key) return;
  try {
    window.history.replaceState({ ...entry, usr: { ...entry?.usr, ...position } }, "");
  } catch {
    // Refused, as Safari does after too many. The next one will do.
  }
}

function outlineIdOf(hash: string): string {
  const id = hash.slice(1);
  try {
    return decodeURIComponent(id);
  } catch {
    // A malformed escape: try the raw hash.
    return id;
  }
}

interface UseReaderHistoryOptions {
  overlay: ReaderOverlay | null;
  docReady: boolean;
  focusSectionUuid?: string;
  /** The link names a section that this agreement does not have. */
  focusMissing: boolean;
  jumpToOutline: (id: string, options?: JumpOptions) => boolean;
  scrollToTextAnchor: (key: string, container: string) => void;
  restorePosition: (savedY: number, place?: ReaderPlace, focus?: JumpFocus) => void;
  currentPosition: (source?: Element) => SavedPosition | null;
  /** Focus is still where the last jump put it. */
  holdsFocus: () => boolean;
  servedPlaceRef: RefObject<ServedPlace | null>;
}

/**
 * Cross-references and definitions as browser history, the reading position of
 * each entry, and Back/Forward and deep links resolved through the outline.
 */
export function useReaderHistory({
  overlay,
  docReady,
  focusSectionUuid,
  focusMissing,
  jumpToOutline,
  scrollToTextAnchor,
  restorePosition,
  currentPosition,
  holdsFocus,
  servedPlaceRef,
}: UseReaderHistoryOptions) {
  const navigate = useNavigate();
  const location = useLocation();
  const navigationType = useNavigationType();
  const historyState = useMemo(() => readEntry(location.state), [location.state]);
  const ignoredPosition = historyState !== null && "readerY" in historyState && historyState.readerY === undefined;
  const excerptId = excerptIdFromHash(location.hash);
  const outlineHash = excerptId ? "" : location.hash;
  const namesOutline = OUTLINE_ID_RE.test(outlineHash.slice(1));
  const requestedExcerpt = historyState?.readerExcerpt ?? excerptId;
  /** The entry last positioned. `stale` once its text has gone, as after a sign-in. */
  const handled = useRef<{ key: string; stale: boolean } | null>(null);
  const lastPosition = useRef<{ key: string; position: SavedPosition } | null>(null);
  const unsaved = useRef(false);
  /** Times of the latest saves. */
  const saves = useRef<number[]>([]);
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

  // The place the reader leaves an entry at, for Back, Forward and a reload.
  // A phone can discard a page in the background, so save as they read.
  useEffect(() => {
    if (!docReady) return;
    let timer: number | undefined;
    const recentSaves = () => saves.current.filter((time) => time > Date.now() - SAVE_WINDOW_MS);
    const save = () => {
      window.clearTimeout(timer);
      timer = undefined;
      unsaved.current = false;
      saves.current = [...recentSaves(), Date.now()];
      const position = currentPosition();
      if (!position) return;
      lastPosition.current = { key: location.key, position };
      saveOnEntry(location.key, position);
    };
    const onScroll = () => {
      unsaved.current = true;
      window.clearTimeout(timer);
      const recent = recentSaves();
      const next = recent.length < MAX_SAVES
        ? (recent.at(-1) ?? -Infinity) + SAVE_GAP_MS
        : recent[0] + SAVE_WINDOW_MS;
      timer = window.setTimeout(save, Math.max(SAVE_DELAY_MS, next - Date.now()));
    };
    const flush = () => { if (timer !== undefined) save(); };
    // Run before the click or key that leaves the page. A held key repeats both.
    const flushInput = () => { if (recentSaves().length < MAX_SAVES) flush(); };
    const onKeyDown = (event: KeyboardEvent) => { if (mayLeave(event)) flushInput(); };
    // A jump scrolls before its own entry gets here.
    // An ignored position is still on the entry, where a reload would find it.
    // The place from the served page is on no entry yet.
    if (unsaved.current || ignoredPosition || servedPlaceRef.current?.byPerson) onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("click", flushInput, true);
    // The pointer may be on its way to the browser's own buttons.
    document.documentElement.addEventListener("mouseleave", flushInput);
    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("pagehide", flush);
    document.addEventListener("visibilitychange", flush);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("click", flushInput, true);
      document.documentElement.removeEventListener("mouseleave", flushInput);
      window.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("pagehide", flush);
      document.removeEventListener("visibilitychange", flush);
    };
  }, [currentPosition, docReady, ignoredPosition, location.key, servedPlaceRef]);

  // A jump from the text is a history entry: Back returns to the word that
  // started it (the entry left behind keeps its position), and the new entry's
  // hash is the target's outline id, so the URL can be shared.
  const pushJump = useCallback(
    (source: HTMLElement, target: string, hash: string) => {
      const sourceKey = source.closest("[data-anchor]")?.getAttribute("data-anchor");
      const from = overlay && sourceKey ? nodeOfAnchor(overlay, sourceKey) : null;
      const here = { pathname: window.location.pathname, search: window.location.search };
      try {
        navigate(
          { ...here, hash: window.location.hash },
          { replace: true, state: { ...historyState, ...currentPosition(source) } satisfies ReaderHistoryState },
        );
        navigate(
          { ...here, hash },
          {
            state: {
              readerJump: target,
              readerBack: from
                ? outlineNodeName(from)
                // An entry of the printed table of contents has no text anchor.
                : source.closest("[data-outline-id]") ? "Table of contents" : undefined,
            } satisfies ReaderHistoryState,
          },
        );
      } catch {
        // The browser refused the write. The jump still runs, without a step for Back.
      }
    },
    [currentPosition, historyState, navigate, overlay],
  );
  const followOutline = useCallback(
    (target: string, source: HTMLElement) => {
      if (!target || !overlay?.outlineById.has(target)) return;
      pushJump(source, target, `#${encodeURIComponent(target)}`);
      jumpToOutline(target);
    },
    [jumpToOutline, overlay, pushJump],
  );
  const followDefinition = useCallback(
    (key: string, container: string, source: HTMLElement) => {
      const node = overlay && nodeOfAnchor(overlay, key);
      pushJump(source, node?.id ?? key, node ? `#${encodeURIComponent(node.id)}` : "");
      scrollToTextAnchor(key, container);
    },
    [overlay, pushJump, scrollToTextAnchor],
  );
  const followXref = useCallback(
    (xref: ReaderXref, source: HTMLElement) => {
      if (xref.target) followOutline(xref.target, source);
    },
    [followOutline],
  );

  const reportMissing = useCallback(() => {
    // The page the link was on can leave the reader far down the text.
    const moved = unsaved.current || lastPosition.current;
    if (navigationType !== "POP" && !moved) window.scrollTo({ top: 0, left: 0, behavior: "instant" });
    sayMissingSection();
  }, [navigationType]);

  const keptServedPlace = useRef(false);

  // Back/Forward, reloads and deep links. Entries this reader pushed are handled
  // where they're pushed; a POP restores the position the entry was left at,
  // or resolves its `#s4.3(b)` hash through the outline. A hash also wins
  // over a focus section on first load, so a URL copied after following a
  // cross-reference opens where it was copied; the focus still sets the
  // redaction window and the match marker.
  useEffect(() => {
    if (!docReady) {
      if (handled.current) handled.current.stale = true;
      return;
    }
    // The person has scrolled the served page, and useKeepPlace holds that place.
    const scrolled = servedPlaceRef.current?.byPerson;
    servedPlaceRef.current = null;
    if (scrolled) {
      handled.current = { key: location.key, stale: false };
      restoredPositionRef.current = true;
      keptServedPlace.current = true;
      return;
    }
    const again = handled.current?.key === location.key;
    if (again && !handled.current?.stale) return;
    restoredPositionRef.current = false;
    keptServedPlace.current = false;
    // After a sign-in or sign-out the same entry gets a new copy of the text.
    const saved = again && lastPosition.current?.key === location.key
      ? lastPosition.current.position
      : navigationType === "POP" ? historyState : null;
    const savedY = saved?.readerY;
    if (outlineHash && !overlay && savedY == null) return;
    const isFirst = again || handled.current === null;
    handled.current = { key: location.key, stale: false };
    const restoreFocus = usedBackButton.current || holdsFocus();
    usedBackButton.current = false;
    // An incoming link can be a PUSH or REPLACE, including a sign-in return.
    // Later non-POP entries are handled directly by pushJump.
    if (!isFirst && navigationType !== "POP") return;
    if (savedY != null) {
      restoredPositionRef.current = true;
      restorePosition(savedY, saved?.readerPlace, restoreFocus ? "move" : "keep");
      return;
    }
    const id = outlineIdOf(outlineHash);
    if (!id) return;
    restoredPositionRef.current = jumpToOutline(id, { instant: isFirst, focus: isFirst ? "idle" : "move" });
    if (!restoredPositionRef.current && namesOutline) reportMissing();
  }, [
    docReady,
    historyState,
    holdsFocus,
    jumpToOutline,
    restorePosition,
    outlineHash,
    location.key,
    namesOutline,
    navigationType,
    overlay,
    reportMissing,
    servedPlaceRef,
  ]);

  // The hash has its own report, and a restored entry reported its section before.
  // The focus stays in the address while the reader follows links in the text, so check it once.
  const checkedFocus = useRef<string | null>(null);
  useEffect(() => {
    const focus = focusSectionUuid ?? "";
    if (!docReady || !focusMissing || checkedFocus.current === focus) return;
    checkedFocus.current = focus;
    if (namesOutline) return;
    if (keptServedPlace.current) sayMissingSection();
    else if (!restoredPositionRef.current) reportMissing();
  }, [docReady, focusMissing, focusSectionUuid, namesOutline, reportMissing]);

  // The reader stays where the person scrolled in the served page, but a link to a missing section still says so.
  useEffect(() => {
    if (!docReady || !overlay || !namesOutline || !keptServedPlace.current) return;
    keptServedPlace.current = false;
    if (!overlay.outlineById.has(outlineIdOf(outlineHash))) sayMissingSection();
  }, [docReady, namesOutline, outlineHash, overlay]);

  const goBack = useCallback((event: MouseEvent<HTMLButtonElement>) => {
    usedBackButton.current = document.activeElement === event.currentTarget;
    navigate(-1);
  }, [navigate]);

  return { historyState, requestedExcerpt, restoredPositionRef, followOutline, followXref, followDefinition, goBack };
}
