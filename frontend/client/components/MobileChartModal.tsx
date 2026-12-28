import { useEffect, useId, useRef, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { X } from "lucide-react";
import { useHydrated } from "@/hooks/use-hydrated";

type MobileChartModalProps = {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description?: string;
  children: ReactNode;
};

export function MobileChartModal({
  open,
  onOpenChange,
  title,
  description,
  children,
}: MobileChartModalProps) {
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);
  // The portal needs document.body, so nothing renders until after hydration.
  const mounted = useHydrated();
  const descriptionId = useId();

  useEffect(() => {
    if (!open || !mounted) return;

    const activeElement = document.activeElement as HTMLElement | null;
    const scrollY = window.scrollY;
    const body = document.body;
    const root = document.getElementById("root");
    const currentModalCount = Number(body.dataset.mobileChartModalCount ?? "0");
    const previousBodyStyle = {
      position: body.style.position,
      top: body.style.top,
      left: body.style.left,
      right: body.style.right,
      width: body.style.width,
      overflow: body.style.overflow,
    };

    body.style.position = "fixed";
    body.style.top = `-${scrollY}px`;
    body.style.left = "0";
    body.style.right = "0";
    body.style.width = "100%";
    body.style.overflow = "hidden";
    body.dataset.mobileChartModalCount = String(currentModalCount + 1);
    if (root) {
      root.setAttribute("aria-hidden", "true");
      root.setAttribute("inert", "");
    }

    const frame = window.requestAnimationFrame(() => {
      closeButtonRef.current?.focus();
    });

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      onOpenChange(false);
    };

    document.addEventListener("keydown", onKeyDown);

    return () => {
      window.cancelAnimationFrame(frame);
      document.removeEventListener("keydown", onKeyDown);
      body.style.position = previousBodyStyle.position;
      body.style.top = previousBodyStyle.top;
      body.style.left = previousBodyStyle.left;
      body.style.right = previousBodyStyle.right;
      body.style.width = previousBodyStyle.width;
      body.style.overflow = previousBodyStyle.overflow;
      const nextModalCount = Math.max(
        0,
        Number(body.dataset.mobileChartModalCount ?? "1") - 1,
      );
      body.dataset.mobileChartModalCount = String(nextModalCount);
      if (nextModalCount === 0 && root) {
        root.removeAttribute("aria-hidden");
        root.removeAttribute("inert");
      }
      window.scrollTo(0, scrollY);
      activeElement?.focus?.();
    };
  }, [mounted, onOpenChange, open]);

  if (!mounted || !open) return null;

  return createPortal(
    <div className="fixed inset-0 z-50">
      <div
        className="absolute inset-0 bg-black/80"
        onClick={() => onOpenChange(false)}
        aria-hidden="true"
      />
      <div
        role="dialog"
        aria-modal="true"
        aria-label={title}
        aria-describedby={description ? descriptionId : undefined}
        className="absolute inset-0 flex flex-col bg-background"
      >
        {description ? (
          <p id={descriptionId} className="sr-only">
            {description}
          </p>
        ) : null}
        <h2
          className="shrink-0 border-b py-4 text-lg font-[580] leading-tight tracking-[-0.035em]"
          style={{
            paddingTop: "calc(max(0.5rem, env(safe-area-inset-top)) + 0.5rem)",
            paddingLeft: "max(1rem, env(safe-area-inset-left))",
            paddingRight: "calc(max(1rem, env(safe-area-inset-right)) + 3.5rem)",
          }}
        >
          {title}
        </h2>
        <button
          ref={closeButtonRef}
          type="button"
          onClick={() => onOpenChange(false)}
          className="absolute z-10 grid size-11 place-items-center rounded-md bg-muted text-foreground transition-colors hover:bg-accent focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
          aria-label={`Close ${title} chart`}
          style={{
            right: "max(1rem, env(safe-area-inset-right))",
            top: "max(0.5rem, env(safe-area-inset-top))",
          }}
        >
          <X className="size-5" aria-hidden="true" />
        </button>
        <div
          className="flex min-h-0 justify-center overflow-y-auto overscroll-contain p-4"
          style={{
            paddingLeft: "max(1rem, env(safe-area-inset-left))",
            paddingRight: "max(1rem, env(safe-area-inset-right))",
            paddingBottom: "max(1rem, env(safe-area-inset-bottom))",
          }}
        >
          <div className="w-full min-w-0 max-w-[980px] [&_[data-chart]]:h-[clamp(240px,64dvh,600px)]">
            {children}
          </div>
        </div>
      </div>
    </div>,
    document.body,
  );
}
