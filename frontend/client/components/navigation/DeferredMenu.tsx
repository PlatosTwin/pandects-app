import {
  cloneElement,
  Suspense,
  useMemo,
  useState,
  type ComponentPropsWithRef,
  type ReactElement,
  type ReactNode,
} from "react";
import { useHydrated } from "@/hooks/use-hydrated";

type Trigger = ReactElement<ComponentPropsWithRef<"button">>;

export type MenuProps = {
  trigger: Trigger;
  open: boolean;
  onOpenChange: (open: boolean) => void;
};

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
  return (
    <Suspense fallback={button}>
      {children({ trigger: control, open, onOpenChange: setOpen })}
    </Suspense>
  );
}
