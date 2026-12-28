import { useCallback, useEffect, useRef, useState } from "react";
import type { RefObject } from "react";
import { anchorKey, type ReaderOverlay } from "@/lib/reader-index";
import { prefersReducedMotion } from "@/lib/scroll";

/** Containers that are regions, not sections; the scroll-spy ids them by element id. */
export const REGION_CONTAINERS = new Set([
  "frontMatter",
  "tableOfContents",
  "body",
  "sigPages",
  "backMatter",
]);
const FLASH_MS = 1800;

function spyIdFor(container: string): string {
  return REGION_CONTAINERS.has(container) ? `agreement-region-${container}` : container;
}

/** Selector for a rendered article or section; uuids are escaped. */
export function sectionSelector(uuid: string): string {
  return `[data-section-uuid="${CSS.escape(uuid)}"]`;
}

interface UseReaderJumpOptions {
  contentRef: RefObject<HTMLElement | null>;
  /** Bottom of the sticky header; jumps land 16px below it. */
  stickyBottomRef: RefObject<number>;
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
  stickyBottomRef,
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
  const flashTimerRef = useRef<number | null>(null);

  const finishJump = useCallback(() => {
    if (jumpTimerRef.current !== null) window.clearTimeout(jumpTimerRef.current);
    jumpTimerRef.current = null;
    setJumpingUuid(null);
  }, []);

  const scrollToElement = useCallback(
    (element: Element, instant: boolean, preferHit = false) => {
      const header = stickyBottomRef.current;
      let target = element.getBoundingClientRect().top;
      // Keep the heading in view unless the hit would fall below the fold
      // or behind the floating match strip. Then leave a little context above.
      const hit = preferHit && element.querySelector("mark.search-hit")?.getBoundingClientRect();
      const usableHeight = Math.max(0, window.innerHeight - header - 80);
      if (hit && hit.bottom - target > usableHeight) {
        target = Math.max(target, hit.top - usableHeight / 3);
      }
      const top = Math.max(0, window.scrollY + target - header - 16);
      const distance = Math.abs(top - window.scrollY);
      // Smooth-scrolling across a long agreement takes seconds; jump instead.
      const smooth =
        !instant && !prefersReducedMotion() && distance < window.innerHeight * 3;
      window.scrollTo({ top, behavior: smooth ? "smooth" : "auto" });
      if (jumpTimerRef.current !== null) window.clearTimeout(jumpTimerRef.current);
      jumpTimerRef.current = window.setTimeout(finishJump, smooth ? 700 : 150);
    },
    [finishJump, stickyBottomRef],
  );

  const flashElement = useCallback((element: Element) => {
    if (flashTimerRef.current !== null) window.clearTimeout(flashTimerRef.current);
    element.classList.remove("reader-flash");
    // Restart the animation when the same target is flashed twice.
    void (element as HTMLElement).offsetWidth;
    element.classList.add("reader-flash");
    flashTimerRef.current = window.setTimeout(() => element.classList.remove("reader-flash"), FLASH_MS);
  }, []);

  /**
   * Expand the collapsed ancestors of `container` (a section/article uuid or
   * a region), then scroll to the element `selector` finds.
   */
  const scrollToTarget = useCallback(
    (
      selector: string,
      container: string,
      options?: { instant?: boolean; flash?: boolean; preferHit?: boolean },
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
        const element = contentRef.current?.querySelector(selector);
        const collapsed = options?.preferHit &&
          element?.querySelector("[data-collapse-toggle]")?.getAttribute("aria-expanded") === "false";
        if (!element || collapsed) {
          // The target may sit inside a collapsed article: the reveal request
          // expands it on the next render, so retry briefly.
          if (retriesLeft > 0) {
            window.setTimeout(() => attempt(retriesLeft - 1), 80);
            return;
          }
          const container = contentRef.current?.querySelector(fallback);
          if (container) scrollToElement(container, options?.instant ?? false);
          else finishJump();
          return;
        }
        scrollToElement(element, options?.instant ?? false, options?.preferHit);
        if (options?.flash) flashElement(element);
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
    (key: string, container: string, options?: { instant?: boolean }) =>
      scrollToTarget(`[data-anchor="${CSS.escape(key)}"]`, container, { ...options, flash: true }),
    [scrollToTarget],
  );

  /** Jump to an outline node: sections and articles by uuid, subsections by text anchor. */
  const jumpToOutline = useCallback(
    (id: string, options?: { instant?: boolean }): boolean => {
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
      notifyJump(anchorId);
      onJump();
      scrollToElement(element, false);
    },
    [notifyJump, onJump, scrollToElement],
  );

  useEffect(
    () => () => {
      if (jumpTimerRef.current !== null) window.clearTimeout(jumpTimerRef.current);
      if (flashTimerRef.current !== null) window.clearTimeout(flashTimerRef.current);
    },
    [],
  );

  return {
    jumpingUuid,
    setJumpingUuid,
    revealRequest,
    scrollToSection,
    scrollToTextAnchor,
    jumpToOutline,
    scrollToAnchor,
  };
}
