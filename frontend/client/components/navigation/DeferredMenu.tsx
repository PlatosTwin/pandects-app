import {
  cloneElement,
  Suspense,
  useState,
  type ButtonHTMLAttributes,
  type ReactElement,
  type ReactNode,
} from "react";
import { useHydrated } from "@/hooks/use-hydrated";

type Trigger = ReactElement<ButtonHTMLAttributes<HTMLButtonElement>>;

export type MenuProps = {
  trigger: Trigger;
  open: boolean;
  onOpenChange: (open: boolean) => void;
};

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
  const button = cloneElement(trigger, {
    "aria-haspopup": popup,
    "aria-expanded": false,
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
      {children({ trigger, open, onOpenChange: setOpen })}
    </Suspense>
  );
}
