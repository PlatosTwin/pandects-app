import {
  cloneElement,
  Suspense,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ComponentPropsWithRef,
  type ReactElement,
  type ReactNode,
} from "react";
import { ErrorBoundary, ErrorRecoveryButton } from "@/components/ErrorBoundary";
import { Button } from "@/components/ui/button";
import { useHydrated } from "@/hooks/use-hydrated";

type Trigger = ReactElement<ComponentPropsWithRef<"button">>;

export type MenuProps = {
  trigger: Trigger;
  open: boolean;
  onOpenChange: (open: boolean) => void;
};

// A menu can fail in the background. Keep the page usable and offer
// recovery only when the visitor tries to open that particular menu.
function UnavailableMenu({
  trigger, open, onOpenChange, children,
}: MenuProps & { children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (open) dialog.current?.showModal();
  }, [open]);
  return (
    <>
      {cloneElement(trigger, {
        "aria-haspopup": "dialog",
        onClick: () => onOpenChange(true),
      })}
      <dialog
        ref={dialog}
        aria-label="Menu unavailable"
        className="m-auto rounded-lg border bg-popover p-4 text-sm text-popover-foreground shadow-overlay"
        onClose={() => onOpenChange(false)}
      >
        <p>This menu could not load.</p>
        <div className="mt-4 flex gap-2">
          <Button variant="outline" onClick={() => dialog.current?.close()}>Close</Button>
          {children}
        </div>
      </dialog>
    </>
  );
}

// Suspense replaces the trigger node when the popup code arrives. Preserve
// keyboard focus only if it was still on that control at replacement.
function createFocusRef() {
  let hadFocus = false;
  return (node: HTMLButtonElement | null) => {
    if (!node) return;
    if (hadFocus && document.activeElement === document.body) {
      node.focus({ preventScroll: true });
    }
    hadFocus = false;
    return () => { hadFocus = document.activeElement === node; };
  };
}

// Keep real buttons in the initial HTML without pulling the popup libraries
// into the entry bundle. Carry the first activation across a slow import.
export function DeferredMenu({
  trigger,
  popup = "menu",
  children,
}: {
  trigger: Trigger;
  popup?: "menu" | "dialog";
  children: (props: MenuProps) => ReactNode;
}) {
  const hydrated = useHydrated();
  const [open, setOpen] = useState(false);
  const keepFocus = useMemo(() => createFocusRef(), []);
  const control = cloneElement(trigger, { ref: keepFocus });
  const button = cloneElement(control, {
    "aria-haspopup": popup,
    "aria-expanded": false,
    "aria-busy": open || undefined,
    onClick: () => setOpen(true),
    onKeyDown: (event) => {
      if (event.key === "Escape") setOpen(false);
      if (popup === "menu" && event.key === "ArrowDown") {
        event.preventDefault();
        setOpen(true);
      }
    },
    onBlur: () => setOpen(false),
  });

  if (!hydrated) return button;
  const props = { trigger: control, open, onOpenChange: setOpen };
  return (
    <ErrorBoundary
      scope="menu"
      fallback={(recovery) => (
        <UnavailableMenu {...props}>
          <ErrorRecoveryButton {...recovery} />
        </UnavailableMenu>
      )}
    >
      <Suspense fallback={button}>
        {children(props)}
      </Suspense>
    </ErrorBoundary>
  );
}
