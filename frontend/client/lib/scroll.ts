/** Space above a target after a reader jump. The scroll spy samples just below it. */
export const READER_JUMP_GAP = 28;

/** Visible layout coordinates after pinch zoom, a keyboard and sticky reader controls. */
export function readerViewport(header: number, dock: number) {
  const layoutHeight = window.innerHeight || document.documentElement.clientHeight;
  const visual = window.visualViewport;
  const top = Math.max(header, visual?.offsetTop ?? 0);
  const bottom = Math.min(layoutHeight - dock, visual ? visual.offsetTop + visual.height : layoutHeight);
  return { top, bottom };
}

export function prefersReducedMotion() {
  return (
    typeof window !== "undefined" &&
    window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches === true
  );
}
