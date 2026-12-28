/** Space above a target after a reader jump. The scroll spy samples just below it. */
export const READER_JUMP_GAP = 28;

export function prefersReducedMotion() {
  return (
    typeof window !== "undefined" &&
    window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches === true
  );
}
