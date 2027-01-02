import { lazy, Suspense, useEffect, useRef, useState, type ReactNode } from "react";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import type { DealSource } from "@/lib/deal-sources";

const loadCard = () => import("./SourceCard");
const SourceCard = lazy(loadCard);
const OPEN_MS = 120;
const CLOSE_MS = 180;
/** Closes the card that is open now: only one shows at a time. */
let closeOpenCard: (() => void) | null = null;

interface SourcedValueProps {
  /** Names the card: "Price sources". */
  label: string;
  sources: readonly DealSource[];
  children: ReactNode;
}

/** A deal detail that shows where it came from, on hover, tap or Enter. Plain text without sources. */
export function SourcedValue({ label, sources, children }: SourcedValueProps) {
  const [open, setOpen] = useState<false | "hover" | "press">(false);
  const button = useRef<HTMLButtonElement>(null);
  const timer = useRef(0);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  useEffect(() => {
    if (!open) return;
    closeOpenCard?.();
    const close = () => {
      if (document.activeElement?.closest(".source-card")) button.current?.focus({ preventScroll: true });
      setOpen(false);
    };
    closeOpenCard = close;
    return () => {
      if (closeOpenCard === close) closeOpenCard = null;
    };
  }, [open]);
  if (!sources.length) return children;

  // Moving from the value to its card crosses a gap, so closing waits a moment.
  const hover = (event: React.PointerEvent, inside: boolean) => {
    // A held button means a drag, such as selecting a quote in the open card.
    if (event.pointerType !== "mouse" || (inside && event.buttons)) return;
    window.clearTimeout(timer.current);
    if (inside) void loadCard().catch(() => {});
    timer.current = window.setTimeout(
      () => setOpen((now) => now === "press" ? now : inside && "hover"),
      inside ? OPEN_MS : CLOSE_MS,
    );
  };
  const close = () => {
    window.clearTimeout(timer.current);
    setOpen(false);
  };

  return (
    <>
      <button
        ref={button}
        type="button"
        className="sourced-value"
        aria-haspopup="dialog"
        aria-expanded={!!open}
        onPointerEnter={(event) => hover(event, true)}
        onPointerLeave={(event) => hover(event, false)}
        onClick={() => {
          window.clearTimeout(timer.current);
          setOpen((now) => now === "press" ? false : "press");
        }}
      >
        {children}
        <span className="sr-only select-none">, show sources</span>
      </button>
      {open ? (
        <ErrorBoundary
          scope="deal sources"
          fallback={() => (
            <span role="alert" className="block text-xs text-muted-foreground">
              The sources did not load. Reload the page to try again.
            </span>
          )}
        >
          <Suspense fallback={null}>
            <SourceCard
              label={label}
              sources={sources}
              anchor={button}
              pressed={open === "press"}
              onClose={close}
              // Selecting a quote can leave the card, so a press inside keeps it open.
              onPointerDown={() => setOpen("press")}
              onPointerEnter={(event) => hover(event, true)}
              onPointerLeave={(event) => hover(event, false)}
            />
          </Suspense>
        </ErrorBoundary>
      ) : null}
    </>
  );
}
