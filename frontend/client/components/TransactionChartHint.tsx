import { useEffect, useState, type ReactElement, type ReactNode } from "react";
import { Portal as TooltipPortal } from "@radix-ui/react-tooltip";

import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";

/** True on a device whose main pointer is a finger. */
function useCoarsePointer(): boolean {
  const [coarse, setCoarse] = useState(false);
  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const media = window.matchMedia("(pointer: coarse)");
    const update = () => setCoarse(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);
  return coarse;
}

export interface TransactionChartHintProps {
  /** The control the hint belongs to. It must be a button. */
  trigger: ReactElement;
  /** Names the hint for a screen reader when it opens as a popover. */
  label: string;
  children: ReactNode;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
}

const CONTENT_CLASS = "w-auto max-w-72 px-3 py-2 text-sm leading-snug";

/**
 * A short explanation attached to a control of the structure chart. With a
 * mouse or the keyboard it opens on hover and on focus. With a finger, where
 * hover does not exist, a tap opens it. It renders outside the drawing's
 * frame, which scrolls and would cut it off.
 */
export function TransactionChartHint({
  trigger,
  label,
  children,
  open,
  onOpenChange,
}: TransactionChartHintProps) {
  const coarse = useCoarsePointer();
  if (coarse) {
    return (
      <Popover open={open} onOpenChange={onOpenChange}>
        <PopoverTrigger asChild>{trigger}</PopoverTrigger>
        <PopoverContent
          aria-label={label}
          side="top"
          collisionPadding={8}
          className={CONTENT_CLASS}
        >
          {children}
        </PopoverContent>
      </Popover>
    );
  }
  return (
    <Tooltip open={open} onOpenChange={onOpenChange} delayDuration={120}>
      <TooltipTrigger asChild>{trigger}</TooltipTrigger>
      <TooltipPortal>
        <TooltipContent
          side="top"
          collisionPadding={8}
          className={CONTENT_CLASS}
        >
          {children}
        </TooltipContent>
      </TooltipPortal>
    </Tooltip>
  );
}
