import { useCallback, useEffect, useRef, useState } from "react";
import type { RefObject } from "react";
import { anchorKey, type ReaderOverlay } from "@/lib/reader-index";
import { clearTop, prefersReducedMotion, readerViewport, READER_JUMP_GAP } from "@/lib/scroll";
import { excerptRange, pointSelector, type ExcerptLocation } from "./excerpt-location";

/** Containers that are regions, not sections; the scroll-spy ids them by element id. */
export const REGION_CONTAINERS = new Set([
  "frontMatter",
  "tableOfContents",
  "body",
  "sigPages",
  "backMatter",
]);
const FLASH_MS = 1800;
const EXCERPT_HIGHLIGHT = "reader-excerpt";

function spyIdFor(container: string): string {
  return REGION_CONTAINERS.has(container) ? `agreement-region-${container}` : container;
}

/** Selector for a rendered article or section; uuids are escaped. */
export function sectionSelector(uuid: string): string {
  return `[data-section-uuid="${CSS.escape(uuid)}"]`;
}

export interface OutlineJumpOptions {
  instant?: boolean;
  onLand?: (destination: Element) => void;
}

export interface ReaderSource {
  kind: "xref" | "outline";
  id: string;
  top: number;
  anchor?: string;
}

interface UseReaderJumpOptions {
  contentRef: RefObject<HTMLElement | null>;
  measureBottom: () => number;
  matchDockRef: RefObject<HTMLElement | null>;
  /** The open Find panel floats over the text; jumps land below it. */
  findPanelRef: RefObject<HTMLElement | null>;
  overlay: ReaderOverlay | null;
  /** Tells the scroll-spy which id a jump is heading for. */
  notifyJump: (id: string) => void;
  /** Called on every jump (closes the contents sheet). Must be stable. */
  onJump: () => void;
  /** Section the reader opens on; marked as jumping until it lands. */
  initialJumpingUuid: string | null;
}

/**
 * Scrolling the reader to a section, a text anchor, an outline node or a
 * region. Expands collapsed ancestors first, retries while they mount, and
 * reports the section being jumped to (`jumpingUuid`) until the scroll ends.
 */
export function useReaderJump({
  contentRef,
  measureBottom,
  matchDockRef,
  findPanelRef,
  overlay,
  notifyJump,
  onJump,
  initialJumpingUuid,
}: UseReaderJumpOptions) {
  const [jumpingUuid, setJumpingUuid] = useState<string | null>(initialJumpingUuid);
  const [revealRequest, setRevealRequest] = useState<{ uuid: string; seq: number } | null>(
    null,
  );
  const revealSeqRef = useRef(0);
  const jumpTimerRef = useRef<number | null>(null);
  const clearFlash = useRef<(() => void) | null>(null);

  const finishJump = useCallback(() => {
    if (jumpTimerRef.current !== null) window.clearTimeout(jumpTimerRef.current);
    jumpTimerRef.current = null;
    setJumpingUuid(null);
  }, []);

  const restorePosition = useCallback((savedY: number, source?: ReaderSource) => {
    // Back supersedes even a jump still waiting for a folded target to mount.
    const seq = ++revealSeqRef.current;
    finishJump();
    clearFlash.current?.();
    const link = source && contentRef.current?.querySelector<HTMLElement>(
      source.kind === "xref"
        ? `[data-xref-index="${CSS.escape(source.id)}"]`
        : `[data-outline-id="${CSS.escape(source.id)}"]`,
    );
    // Native history can restore the old offset after popstate. Measure the
    // expanded document after that restoration and before the next paint.
    window.requestAnimationFrame(() => {
      if (seq !== revealSeqRef.current || !contentRef.current) return;
      // Find replaces inline references with highlighted text in matching paragraphs.
      const origin = link?.isConnected ? link : source?.anchor
        ? contentRef.current.querySelector(`[data-anchor="${CSS.escape(source.anchor)}"]`)
        : null;
      const rect = origin?.getBoundingClientRect();
      const top = source && rect?.height
        ? Math.max(0, window.scrollY + rect.top - source.top)
        : savedY;
      window.scrollTo({ top });
    });
    return link ?? null;
  }, [contentRef, finishJump]);

  const scrollToElement = useCallback(
    (element: Element, instant: boolean, preferHit = false, range?: Range | null) => {
      const viewport = readerViewport(
        clearTop(element.getBoundingClientRect(), measureBottom(), findPanelRef.current),
        matchDockRef.current?.offsetHeight ?? 0,
      );
      const header = viewport.top + READER_JUMP_GAP;
      let target = range?.getClientRects()[0]?.top ?? element.getBoundingClientRect().top;
      // Keep the heading in view unless the hit would fall below the fold
      // or behind the mobile match controls. Leave a little context above.
      const hit = preferHit && element.querySelector("mark.search-hit, mark[data-search-hit]")?.getBoundingClientRect();
      const usableHeight = Math.max(0, viewport.bottom - header - 8);
      // Include the section caption when the saved words are near its start.
      const section = range && element.closest("[data-section-uuid]");
      if (section) {
        const start = section.getBoundingClientRect().top;
        if (target >= start && target - start <= usableHeight / 3) target = start;
      }
      if (hit && hit.bottom - target > usableHeight) {
        target = Math.max(target, hit.top - usableHeight / 3);
      }
      const top = Math.max(0, window.scrollY + target - header);
      const distance = Math.abs(top - window.scrollY);
      // Smooth-scrolling across a long agreement takes seconds; jump instead.
      const smooth =
        !instant && !prefersReducedMotion() && distance < window.innerHeight * 3;
      window.scrollTo({ top, behavior: smooth ? "smooth" : "auto" });
      if (jumpTimerRef.current !== null) window.clearTimeout(jumpTimerRef.current);
      jumpTimerRef.current = window.setTimeout(finishJump, smooth ? 700 : 150);
    },
    [findPanelRef, finishJump, matchDockRef, measureBottom],
  );

  const flashElement = useCallback((element: Element, range?: Range | null) => {
    clearFlash.current?.();
    let remove: () => void;
    if (range && CSS.highlights && typeof Highlight !== "undefined") {
      CSS.highlights.set(EXCERPT_HIGHLIGHT, new Highlight(range));
      remove = () => CSS.highlights.delete(EXCERPT_HIGHLIGHT);
    } else {
      // Restart the animation when the same target is flashed twice.
      void (element as HTMLElement).offsetWidth;
      element.classList.add("reader-flash");
      remove = () => element.classList.remove("reader-flash");
    }
    const timer = window.setTimeout(() => clearFlash.current?.(), FLASH_MS);
    clearFlash.current = () => {
      window.clearTimeout(timer);
      remove();
      clearFlash.current = null;
    };
  }, []);

  /**
   * Expand the collapsed ancestors of `container` (a section/article uuid or
   * a region), then scroll to the element `selector` finds.
   */
  const scrollToTarget = useCallback(
    (
      selector: string,
      container: string,
      options?: OutlineJumpOptions & { flash?: boolean; preferHit?: boolean; excerpt?: ExcerptLocation; quote?: string },
    ) => {
      // When the exact target never renders (redacted, or outside the
      // body-only view) land on its section or region instead.
      const fallback = REGION_CONTAINERS.has(container)
        ? `#agreement-region-${container}`
        : sectionSelector(container);
      const seq = ++revealSeqRef.current;
      setRevealRequest({ uuid: container, seq });
      setJumpingUuid(container);
      notifyJump(spyIdFor(container));
      onJump();
      const attempt = (retriesLeft: number) => {
        if (seq !== revealSeqRef.current) return;
        const root = contentRef.current;
        const element = root?.querySelector(selector);
        const collapsed = options?.preferHit &&
          element?.querySelector("[data-collapse-toggle]")?.getAttribute("aria-expanded") === "false";
        const range = options?.excerpt && root && element
          ? excerptRange(root, element, options.excerpt, options.quote)
          : null;
        if (!element || collapsed || (options?.quote !== undefined && !range)) {
          // The target may sit inside a collapsed article: the reveal request
          // expands it on the next render, so retry briefly.
          if (retriesLeft > 0) {
            window.setTimeout(() => attempt(retriesLeft - 1), 80);
            return;
          }
          const container = contentRef.current?.querySelector(fallback);
          if (container) {
            scrollToElement(container, options?.instant ?? false);
            options?.onLand?.(container);
          } else finishJump();
          return;
        }
        scrollToElement(element, options?.instant ?? false, options?.preferHit, range);
        options?.onLand?.(element);
        if (options?.flash) flashElement(element, range);
      };
      attempt(6);
    },
    [contentRef, finishJump, flashElement, notifyJump, onJump, scrollToElement],
  );

  const scrollToSection = useCallback(
    (sectionUuid: string, options?: { instant?: boolean; preferHit?: boolean }) =>
      scrollToTarget(sectionSelector(sectionUuid), sectionUuid, options),
    [scrollToTarget],
  );

  const scrollToTextAnchor = useCallback(
    (key: string, container: string, options?: OutlineJumpOptions) =>
      scrollToTarget(`[data-anchor="${CSS.escape(key)}"]`, container, { ...options, flash: true }),
    [scrollToTarget],
  );

  const scrollToExcerpt = useCallback(
    (excerpt: ExcerptLocation, sectionUuid: string | null, quote?: string) =>
      scrollToTarget(pointSelector(excerpt.start), sectionUuid ?? excerpt.region, { excerpt, quote, flash: true }),
    [scrollToTarget],
  );

  /** Jump to an outline node: sections and articles by uuid, subsections by text anchor. */
  const jumpToOutline = useCallback(
    (id: string, options?: OutlineJumpOptions): boolean => {
      const node = overlay?.outlineById.get(id);
      if (!node) return false;
      if (node.anchor.t == null || !overlay?.alignedOutline.has(id)) {
        scrollToTarget(
          REGION_CONTAINERS.has(node.anchor.s)
            ? `#agreement-region-${node.anchor.s}`
            : sectionSelector(node.anchor.s),
          node.anchor.s,
          options,
        );
      }
      else scrollToTextAnchor(anchorKey(node.anchor), node.anchor.s, options);
      return true;
    },
    [overlay, scrollToTarget, scrollToTextAnchor],
  );

  const scrollToAnchor = useCallback(
    (anchorId: string) => {
      const element = document.getElementById(anchorId);
      if (!element) return;
      ++revealSeqRef.current;
      notifyJump(anchorId);
      onJump();
      scrollToElement(element, false);
    },
    [notifyJump, onJump, scrollToElement],
  );

  useEffect(
    () => () => {
      if (jumpTimerRef.current !== null) window.clearTimeout(jumpTimerRef.current);
      clearFlash.current?.();
    },
    [],
  );

  return {
    jumpingUuid,
    setJumpingUuid,
    revealRequest,
    scrollToSection,
    scrollToExcerpt,
    scrollToTextAnchor,
    jumpToOutline,
    restorePosition,
    scrollToAnchor,
  };
}
